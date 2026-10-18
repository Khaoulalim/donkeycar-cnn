"""
Collecte de données pour le behavioral cloning dans SDSandbox (Donkey Car).

Basé sur test_client.py fourni par le professeur.
Pour chaque image reçue, on enregistre :
  - l'image dans  data/run_<date>/images/
  - une ligne dans data/run_<date>/labels.csv avec l'angle "expert",
    l'angle réellement appliqué, l'accélération, la vitesse, le cte, la position...

La voiture est conduite par un pilote automatique simple basé sur le cte
(écart au centre de la piste), avec des perturbations aléatoires pour
générer des situations de "récupération". Le label 'steering' est toujours
la correction calculée par l'expert, même pendant une perturbation.
"""

import os
import csv
import json
import time
import base64
import random
import logging
from datetime import datetime

import numpy as np
from gym_donkeycar.core.sim_client import SDClient


# ================== PARAMÈTRES À ADAPTER ==================
HOST = "127.0.0.1"          # simulateur sur ton PC ; sinon l'IP de la machine du simulateur
PORT = 9091
SCENE = "roboracingleague_1"
DRIVE_TIME = 300.0          # durée d'une session de collecte en secondes (5 min)
THROTTLE_MAX = 0.15         # accélération en ligne droite
THROTTLE_MIN = 0.08         # accélération quand le braquage est maximal (ralentit dans les virages)
KP = 1.5                    # gain sur le cte : corrections plus douces (si la voiture part dans le décor, essaie -1.5)
KD = 8.0                    # gain dérivé : amortit les zigzags (la variation du cte entre 2 images est petite)
STEER_SMOOTH = 0.6          # lissage du braquage de l'expert (1.0 = aucun lissage)
CTE_JUMP = 0.2              # saut de cte entre 2 images au-delà duquel on l'ignore (artefact du simulateur)
NOISE_PROB = 0.02           # probabilité de perturbation à chaque pas en ligne droite (données de récupération)
NOISE_STEPS = 8             # durée d'une perturbation (en pas de contrôle, 8 = 0,4 s)
NOISE_MIN, NOISE_MAX = 0.2, 0.4   # intensité des perturbations (douces)
MAX_CTE = 4.0               # au-delà, on replace la voiture sur la piste
MAX_RECORD_CTE = 2.5        # au-delà, l'image n'est pas enregistrée (exemple inutilisable)
CONTROL_PERIOD = 0.05       # 20 commandes par seconde
# ==========================================================


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


class DataCollector(SDClient):

    def __init__(self, address, out_dir, poll_socket_sleep_time=0.01):
        super().__init__(*address, poll_socket_sleep_time=poll_socket_sleep_time)

        # Dossiers et fichier CSV
        self.img_dir = os.path.join(out_dir, "images")
        os.makedirs(self.img_dir, exist_ok=True)
        self.csv_file = open(os.path.join(out_dir, "labels.csv"), "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            "image", "steering", "steering_applied", "throttle",
            "speed", "cte", "pos_x", "pos_y", "pos_z", "hit", "timestamp",
        ])

        self.car_loaded = False
        self.recording = False
        self.image_index = 0

        self.last_cte = 0.0
        self.dcte = 0.0            # variation du cte, filtrée
        self.expert_cmd = 0.0      # commande de l'expert, lissée = label enregistré
        self.last_hit = "none"

        self.noise_left = 0
        self.noise_value = 0.0

        # Statistiques de la session
        self.n_resets = 0
        self.n_skipped = 0

    # ---------- Pilote expert ----------
    def update_expert(self, cte):
        """Met à jour la commande de l'expert à chaque nouvelle image."""
        d = cte - self.last_cte
        # Le cte du simulateur fait parfois des sauts brusques (changement de segment
        # de la trajectoire de référence) : on les ignore pour le terme dérivé.
        if abs(d) > CTE_JUMP:
            d = 0.0
        self.dcte = 0.5 * d + 0.5 * self.dcte
        self.last_cte = cte

        raw = clip(-(KP * cte + KD * self.dcte))
        self.expert_cmd = STEER_SMOOTH * raw + (1 - STEER_SMOOTH) * self.expert_cmd

    def expert_throttle(self, steering):
        # Plus on braque, plus on ralentit : aide à passer les virages serrés
        return THROTTLE_MAX - (THROTTLE_MAX - THROTTLE_MIN) * abs(steering)

    # ---------- Réception des messages ----------
    def on_msg_recv(self, json_packet):
        msg_type = json_packet.get("msg_type")

        if msg_type == "need_car_config":
            self.send_config()

        elif msg_type == "car_loaded":
            self.car_loaded = True
            print("Voiture chargée.")

        elif msg_type == "telemetry":
            cte = float(json_packet.get("cte", 0.0))
            self.update_expert(cte)
            self.last_hit = json_packet.get("hit", "none")

            if self.recording:
                self.save_sample(json_packet, cte)

    def save_sample(self, pkt, cte):
        # Voiture trop loin du centre : même l'expert ne rattrape plus, on n'enregistre pas
        if abs(cte) > MAX_RECORD_CTE:
            self.n_skipped += 1
            return

        # Écrit l'image telle qu'envoyée par le simulateur (pas de ré-encodage)
        ext = "jpg"
        fname = f"{self.image_index:06d}.{ext}"
        with open(os.path.join(self.img_dir, fname), "wb") as f:
            f.write(base64.b64decode(pkt["image"]))

        label = self.expert_cmd    # commande lissée de l'expert (même pendant une perturbation)

        self.writer.writerow([
            fname,
            f"{label:.4f}",
            pkt.get("steering_angle", ""),
            pkt.get("throttle", ""),
            pkt.get("speed", ""),
            f"{cte:.4f}",
            pkt.get("pos_x", ""),
            pkt.get("pos_y", ""),
            pkt.get("pos_z", ""),
            pkt.get("hit", ""),
            f"{time.time():.3f}",
        ])
        self.image_index += 1
        if self.image_index % 100 == 0:
            self.csv_file.flush()
            print(f"{self.image_index} images enregistrées | cte={cte:.2f}")

    # ---------- Configuration (identique au fichier du prof) ----------
    def send_config(self):
        racer_name = "Reda"
        car_name = "Choupette 53"

        msg = {"msg_type": "racer_info", "racer_name": racer_name,
               "car_name": car_name, "bio": "", "country": "France", "guid": "essai"}
        self.send_now(json.dumps(msg))
        time.sleep(0.2)

        msg = ('{ "msg_type" : "car_config", "body_style" : "car01", "body_r" : "255", '
               '"body_g" : "0", "body_b" : "255", "car_name" : "%s", "font_size" : "100" }' % car_name)
        self.send_now(msg)
        time.sleep(0.2)

        # Caméra principale : JPG 160x120 (environ 10 fois plus léger que PNG 255x255).
        msg = ('{ "msg_type" : "cam_config", "fov" : "150", "fish_eye_x" : "0", "fish_eye_y" : "0", '
               '"img_w" : "160", "img_h" : "120", "img_d" : "3", "img_enc" : "JPG", '
               '"offset_x" : "0.0", "offset_y" : "0", "offset_z" : "0.0" }')
        self.send_now(msg)
        time.sleep(0.2)

        self.send_now('{ "msg_type" : "cam_config_b", "enabled": "false"}')
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "lidar_config", "enabled": "false"}')
        time.sleep(0.2)

    # ---------- Envoi des commandes ----------
    def send_controls(self, steering, throttle):
        msg = {"msg_type": "control", "steering": str(steering),
               "throttle": str(throttle), "brake": "0.0"}
        self.send(json.dumps(msg))

    def reset_car(self):
        self.send_now('{ "msg_type" : "reset_car" }')
        self.noise_left = 0
        self.n_resets += 1
        time.sleep(0.5)
        # Évite de redéclencher un reset avec l'ancien cte avant la nouvelle télémétrie
        self.last_cte = self.dcte = self.expert_cmd = 0.0
        self.last_hit = "none"

    def update(self):
        # Sortie de piste ou collision -> on replace la voiture
        if abs(self.last_cte) > MAX_CTE or self.last_hit not in ("none", None):
            print(f"Reset (cte={self.last_cte:.2f}, hit={self.last_hit})")
            self.reset_car()
            return

        steering = self.expert_cmd

        # Perturbation aléatoire pour créer des données de récupération
        # Uniquement en ligne droite et voiture bien centrée : une perturbation
        # dans un virage serré ferait sortir la voiture de la piste.
        calm = abs(self.expert_cmd) < 0.3 and abs(self.last_cte) < 0.5
        if self.noise_left == 0 and calm and random.random() < NOISE_PROB:
            self.noise_left = NOISE_STEPS
            # Petit écart aléatoire, à gauche ou à droite, autour de la commande de l'expert
            self.noise_value = self.expert_cmd + random.choice([-1, 1]) * random.uniform(NOISE_MIN, NOISE_MAX)
        # On arrête la perturbation dès qu'un virage arrive (l'expert veut braquer)
        # ou que la voiture s'est assez écartée : la récupération est enregistrée,
        # mais on ne risque plus la sortie de piste.
        if self.noise_left > 0 and (abs(self.expert_cmd) > 0.4 or abs(self.last_cte) > 0.8):
            self.noise_left = 0
        if self.noise_left > 0:
            steering = self.noise_value
            self.noise_left -= 1

        self.send_controls(steering, self.expert_throttle(steering))

    def close(self):
        self.csv_file.flush()
        self.csv_file.close()


def main():
    logging.basicConfig(level=logging.INFO)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "data", datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    client = DataCollector(address=(HOST, PORT), out_dir=out_dir)
    time.sleep(1)

    client.send_now('{ "msg_type" : "load_scene", "scene_name" : "%s" }' % SCENE)
    time.sleep(0.2)
    client.send_config()

    # Attendre que la voiture apparaisse
    t0 = time.time()
    while not client.car_loaded and time.time() - t0 < 15:
        time.sleep(0.1)
    time.sleep(1.0)

    print(f"Début de la collecte -> {out_dir}")
    client.recording = True

    start = time.time()
    try:
        while time.time() - start < DRIVE_TIME:
            client.update()
            if client.aborted:
                print("Problème de socket, arrêt.")
                break
            time.sleep(CONTROL_PERIOD)
    except KeyboardInterrupt:
        print("Arrêt demandé (Ctrl+C).")

    client.recording = False
    client.send_controls(0.0, 0.0)
    time.sleep(1.0)
    client.stop()
    client.close()
    minutes = DRIVE_TIME / 60.0
    print("=" * 50)
    print(f"Terminé : {client.image_index} images dans {out_dir}")
    print(f"Images ignorées (|cte| > {MAX_RECORD_CTE}) : {client.n_skipped}")
    print(f"Resets : {client.n_resets} (soit {client.n_resets / minutes:.1f} par minute)")
    if client.n_resets / minutes <= 0.5:
        print("-> Expert bien réglé : tu peux activer les perturbations et collecter.")
    else:
        print("-> Trop de resets : baisse THROTTLE_MAX ou ajuste KP/KD avant de collecter.")
    print("=" * 50)


if __name__ == "__main__":
    main()
