"""
Conduite autonome RAPIDE : le modèle prédit l'angle ET la vitesse à viser
(entraîné sur les données "ligne de course").

Deux modes :
  - MODE = "lstm" : CNN + LSTM, deux fichiers ONNX exportés depuis Colab
        models/encoder_speed.onnx    : une image -> 100 caractéristiques
        models/lstm_speed_head.onnx  : caractéristiques des 5 dernières images -> [angle, vitesse]
  - MODE = "cnn"  : CNN seul, models/pilotnet_speed.onnx : une image -> [angle, vitesse]
La vitesse prédite est la vitesse de l'expert 0,25 s plus tard : la voiture ralentit AVANT les virages.

Utilisation (simulateur ouvert sur l'écran de menu) :
    .venv\\Scripts\\python.exe drive_speed.py
"""
import os
import csv
import json
import time
import base64
from collections import deque
from io import BytesIO
from datetime import datetime

import numpy as np
from PIL import Image
import onnxruntime as ort
from gym_donkeycar.core.sim_client import SDClient

from utils import preprocess


# ================== PARAMÈTRES ==================
HOST = "127.0.0.1"
PORT = 9091
SCENE = "roboracingleague_1"
MODE = "lstm"               # "lstm" (CNN + LSTM) ou "cnn" (CNN seul) pour comparer
ENCODER_PATH = "models/encoder_speed.onnx"
HEAD_PATH = "models/lstm_speed_head.onnx"
CNN_PATH = "models/pilotnet_speed.onnx"
SEQ_LEN = 5                 # même longueur de séquence qu'à l'entraînement
ORT_THREADS = 2             # threads de calcul du CNN (on laisse le reste du processeur au simulateur)
DRIVE_TIME = 120.0          # durée de la conduite en secondes
SPEED_FACTOR = 1.3          # vitesse visée = SPEED_FACTOR x vitesse prédite (1.05, 1.1... pour aller plus vite)
SPEED_FLOOR = 0.8           # vitesse visée minimale
SPEED_CAP = 3.0             # vitesse visée maximale
THROTTLE_BASE = 0.15        # accélérateur qui maintient à peu près la vitesse
THROTTLE_LIMIT = 0.8        # comme l'expert de la ligne de course
KV = 1.0                    # accélérateur ajouté par unité de vitesse manquante
BRAKE_DEADBAND = 0.15       # on freine seulement si on dépasse la vitesse visée de plus de 0.15
BRAKE_GAIN = 1.0
BRAKE_LIMIT = 1.0
MAX_CTE = 6.0               # au-delà : sortie de piste, on replace la voiture (intervention)
POLL_PERIOD = 0.002         # on vérifie très souvent si une nouvelle image est arrivée
# ================================================


class AutoPilot(SDClient):

    def __init__(self, address, encoder, head, cnn, log_path):
        super().__init__(*address, poll_socket_sleep_time=0.01)
        self.encoder = encoder
        self.head = head
        self.cnn = cnn
        self.memory = deque(maxlen=SEQ_LEN)     # caractéristiques des dernières images
        self.car_loaded = False
        self.last_image = None      # dernière image reçue (encodée, décodée seulement si utilisée)
        self.new_image = False
        self.last_speed = 0.0
        self.last_cte = 0.0
        self.last_hit = "none"
        self.last_pos = (0.0, 0.0)

        # Mesures pour l'évaluation
        self.n_resets = 0
        self.n_decisions = 0
        self.process_times = []     # temps de traitement de chaque image (décodage + prétraitement + CNN)
        self.speeds = []            # vitesse mesurée à chaque décision
        self.steers = []            # angle envoyé à chaque décision (pour mesurer la douceur)
        self.start_pos = None
        self.lap_start = None
        self.left_start = False
        self.lap_times = []
        self.driving = False

        self.log_file = open(log_path, "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["timestamp", "steering", "target_speed", "throttle", "brake", "speed", "cte", "pos_x", "pos_z"])

    # ---------- Réception des messages du simulateur ----------
    def on_msg_recv(self, pkt):
        msg_type = pkt.get("msg_type")
        if msg_type == "need_car_config":
            self.send_config()
        elif msg_type == "car_loaded":
            self.car_loaded = True
            print("Voiture chargée.")
        elif msg_type == "telemetry":
            self.last_image = pkt["image"]      # on garde la chaîne encodée : décodage plus tard
            self.new_image = True
            self.last_speed = float(pkt.get("speed", 0.0))
            self.last_cte = float(pkt.get("cte", 0.0))
            self.last_hit = pkt.get("hit", "none")
            self.last_pos = (float(pkt.get("pos_x", 0.0)), float(pkt.get("pos_z", 0.0)))

    # ---------- Configuration : identique à la collecte ----------
    def send_config(self):
        msg = {"msg_type": "racer_info", "racer_name": "Khaoula",
               "car_name": "NeuroDrive", "bio": "", "country": "Maroc", "guid": "neurodrive"}
        self.send_now(json.dumps(msg))
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "car_config", "body_style" : "car01", "body_r" : "255", '
                      '"body_g" : "0", "body_b" : "255", "car_name" : "NeuroDrive", "font_size" : "100" }')
        time.sleep(0.2)
        # IMPORTANT : même caméra qu'à la collecte (160x120, PNG)
        self.send_now('{ "msg_type" : "cam_config", "fov" : "150", "fish_eye_x" : "0", "fish_eye_y" : "0", '
                      '"img_w" : "160", "img_h" : "120", "img_d" : "3", "img_enc" : "PNG", '
                      '"offset_x" : "0.0", "offset_y" : "0", "offset_z" : "0.0" }')
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "cam_config_b", "enabled": "false"}')
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "lidar_config", "enabled": "false"}')
        time.sleep(0.2)

    # ---------- Le modèle prédit l'angle et la vitesse ----------
    def predict(self, img):
        x = preprocess(img)                                        # (66, 200, 3)
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])       # (1, 3, 66, 200)
        if MODE == "cnn":
            out = self.cnn.run(None, {"image": x})[0][0]
            return float(out[0]), float(out[1])
        f = self.encoder.run(None, {"image": x})[0][0]             # (100,) : seulement la NOUVELLE image
        self.memory.append(f)
        seq = list(self.memory)
        if len(seq) < SEQ_LEN:                                     # au démarrage : on complète avec la 1re image
            seq = [seq[0]] * (SEQ_LEN - len(seq)) + seq
        seq = np.stack(seq)[None].astype(np.float32)               # (1, 5, 100)
        out = self.head.run(None, {"features": seq})[0][0]         # [angle, vitesse]
        return float(out[0]), float(out[1])

    # ---------- Régulateur de vitesse : suit la vitesse PRÉDITE par le modèle ----------
    def speed_control(self, speed_pred):
        target = min(SPEED_CAP, max(SPEED_FLOOR, SPEED_FACTOR * speed_pred))
        error = target - self.last_speed
        throttle = min(THROTTLE_LIMIT, max(0.0, THROTTLE_BASE + KV * error))
        brake = 0.0
        if error < -BRAKE_DEADBAND:
            throttle, brake = 0.0, min(BRAKE_LIMIT, BRAKE_GAIN * (-error))
        return target, throttle, brake

    def send_controls(self, steering, throttle, brake):
        msg = {"msg_type": "control", "steering": str(steering),
               "throttle": str(throttle), "brake": str(brake)}
        self.send(json.dumps(msg))

    def reset_car(self):
        self.send_now('{ "msg_type" : "reset_car" }')
        self.n_resets += 1
        self.memory.clear()             # après un reset, l'ancienne séquence n'a plus de sens
        time.sleep(0.5)
        self.last_cte, self.last_hit = 0.0, "none"
        self.lap_start, self.left_start = time.time(), False   # le tour en cours ne compte pas

    # ---------- Chronomètre ----------
    def update_lap(self):
        x, z = self.last_pos
        now = time.time()
        if self.start_pos is None:
            # La ligne de départ du chrono est fixée au premier moment où la voiture
            # roule bien sur la piste (le point d'apparition peut être hors trajectoire).
            if self.last_speed > 0.5 and abs(self.last_cte) < 0.5:
                self.start_pos, self.lap_start = (x, z), now
                print(f"Ligne de chronométrage fixée en ({x:.1f}, {z:.1f})")
            return
        dist = ((x - self.start_pos[0]) ** 2 + (z - self.start_pos[1]) ** 2) ** 0.5
        if dist > 2.0:
            self.left_start = True
        elif dist < 0.5 and self.left_start:
            lap = now - self.lap_start
            self.lap_times.append(lap)
            print(f"*** Tour {len(self.lap_times)} : {lap:.1f} s ***")
            self.lap_start, self.left_start = now, False

    # ---------- Une étape de conduite ----------
    def update(self):
        if not self.new_image:
            return
        self.new_image = False

        # Sortie de piste : on compte une intervention et on replace la voiture
        if abs(self.last_cte) > MAX_CTE or self.last_hit not in ("none", None):
            print(f"Sortie de piste (cte={self.last_cte:.2f}, hit={self.last_hit}) -> reset")
            self.reset_car()
            return

        t0 = time.perf_counter()
        img = Image.open(BytesIO(base64.b64decode(self.last_image))).convert("RGB")
        steering, speed_pred = self.predict(img)
        steering = min(1.0, max(-1.0, steering))
        self.process_times.append(time.perf_counter() - t0)
        self.n_decisions += 1
        target, throttle, brake = self.speed_control(speed_pred)
        self.send_controls(steering, throttle, brake)
        self.speeds.append(self.last_speed)
        self.steers.append(steering)

        self.update_lap()
        self.log.writerow([f"{time.time():.3f}", f"{steering:.4f}", f"{target:.3f}", f"{throttle:.3f}", f"{brake:.3f}",
                           f"{self.last_speed:.3f}", f"{self.last_cte:.4f}",
                           f"{self.last_pos[0]:.3f}", f"{self.last_pos[1]:.3f}"])

    def close(self):
        self.log_file.close()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Chargement du modèle entraîné, converti au format ONNX (calcul bien plus rapide sur CPU)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = ORT_THREADS
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    load = lambda p: ort.InferenceSession(os.path.join(script_dir, p), opts, providers=["CPUExecutionProvider"])
    encoder = head = cnn = None
    # Échauffement : le tout premier passage dans le réseau est toujours plus lent
    if MODE == "cnn":
        cnn = load(CNN_PATH)
        cnn.run(None, {"image": np.zeros((1, 3, 66, 200), dtype=np.float32)})
        print("Modèle CNN (angle + vitesse) chargé (ONNX Runtime).")
    else:
        encoder, head = load(ENCODER_PATH), load(HEAD_PATH)
        encoder.run(None, {"image": np.zeros((1, 3, 66, 200), dtype=np.float32)})
        head.run(None, {"features": np.zeros((1, SEQ_LEN, 100), dtype=np.float32)})
        print("Modèle CNN + LSTM (angle + vitesse) chargé (ONNX Runtime).")

    os.makedirs(os.path.join(script_dir, "runs"), exist_ok=True)
    log_path = os.path.join(script_dir, "runs", datetime.now().strftime(f"drive_speed_{MODE}_%Y%m%d_%H%M%S.csv"))

    client = AutoPilot(address=(HOST, PORT), encoder=encoder, head=head, cnn=cnn, log_path=log_path)
    time.sleep(1)
    client.send_now('{ "msg_type" : "load_scene", "scene_name" : "%s" }' % SCENE)
    time.sleep(0.2)
    client.send_config()

    t0 = time.time()
    while not client.car_loaded and time.time() - t0 < 15:
        time.sleep(0.1)
    time.sleep(1.0)

    print("Le CNN prend le volant !")
    start = time.time()
    try:
        while time.time() - start < DRIVE_TIME:
            client.update()
            if client.aborted:
                print("Problème de socket, arrêt.")
                break
            time.sleep(POLL_PERIOD)
    except KeyboardInterrupt:
        print("Arrêt demandé (Ctrl+C).")

    client.send_controls(0.0, 0.0, 1.0)
    time.sleep(1.0)
    client.stop()
    client.close()

    # ---------- Bilan ----------
    elapsed = time.time() - start
    autonomy = max(0.0, 1 - client.n_resets * 6 / elapsed) * 100
    print("=" * 50)
    print(f"Durée : {elapsed:.0f} s | sorties de piste : {client.n_resets}")
    print(f"Décisions du CNN par seconde : {client.n_decisions / elapsed:.1f} (le simulateur envoie environ 20 images/s)")
    if client.process_times:
        pt = 1000 * np.array(client.process_times)
        print(f"Traitement par image : moyenne {pt.mean():.1f} ms, 99 % sous {np.percentile(pt, 99):.1f} ms "
              f"(capacité : environ {1000 / pt.mean():.0f} images/s)")
    if client.speeds:
        print(f"Vitesse moyenne : {np.mean(client.speeds):.2f} | max : {np.max(client.speeds):.2f}")
        print(f"Douceur (variation moyenne de l'angle entre 2 images) : {np.mean(np.abs(np.diff(client.steers))):.3f}")
    print(f"Mode : {MODE} | Autonomie (formule NVIDIA, 6 s par intervention) : {autonomy:.1f} %")
    if client.lap_times:
        laps = ", ".join(f"{t:.1f}" for t in client.lap_times)
        print(f"Tours complets : {len(client.lap_times)} | temps (s) : {laps} | "
              f"meilleur : {min(client.lap_times):.1f} s")
    else:
        print("Aucun tour complet.")
    print(f"Journal de conduite : {log_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
