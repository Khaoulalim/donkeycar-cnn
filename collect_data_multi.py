"""
Collecte de données MULTI-PISTES pour le behavioral cloning dans SDSandbox (Donkey Car).

But : apprendre au modèle à conduire sur N'IMPORTE QUELLE piste (généralisation),
et pas seulement sur roboracingleague_1. L'expert suit le centre de la piste (cte),
qui existe sur toutes les pistes du simulateur.

Utilisation (simulateur ouvert sur l'écran de menu) :
    .venv\\Scripts\\python.exe collect_data_multi.py generated_track
    .venv\\Scripts\\python.exe collect_data_multi.py mountain_track 1.4     (vitesse max optionnelle)
Les données vont dans data_multi/<nom_de_la_piste>/run_<date>/ : le nom du dossier
sert ensuite, dans Colab, à savoir de quelle piste vient chaque image.

Basé sur test_client.py fourni par le professeur.
Pour chaque image reçue, on enregistre :
  - l'image (PNG, sans perte) dans  data_multi/<piste>/run_<date>/images/
  - une ligne dans data_multi/<piste>/run_<date>/labels.csv avec l'angle "expert",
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
import shutil
import sys
import logging
from datetime import datetime

import numpy as np
from gym_donkeycar.core.sim_client import SDClient


# ================== PARAMÈTRES À ADAPTER ==================
HOST = "127.0.0.1"          # simulateur sur ton PC ; sinon l'IP de la machine du simulateur
PORT = 9091
SCENE = sys.argv[1] if len(sys.argv) > 1 else "generated_track"     # piste choisie en ligne de commande
DRIVE_TIME = 300.0          # durée d'une session de collecte (5 min)
SPEED_MAX = float(sys.argv[2]) if len(sys.argv) > 2 else 1.8       # vitesse visée en ligne droite
SPEED_MIN = 0.7             # vitesse visée dans les virages serrés (0.8 : sorties dans le S serré)
SPEED_FIRST_LAP = 1.2       # vitesse max au 1er tour, tant que l'expert ne connaît pas la piste
LOOKAHEAD = 3.0             # distance (unités du simulateur) regardée en avance pour anticiper les virages
STEER_FREE = 0.4            # en dessous de ce braquage, on peut rouler à SPEED_MAX
DECEL = 0.8                 # décélération supposée au freinage (vitesse perdue par seconde)
THROTTLE_BASE = 0.08        # accélération de base pour maintenir la vitesse
THROTTLE_LIMIT = 0.35       # accélération maximale
KV = 0.3                    # gain du régulateur de vitesse
BRAKE_GAIN = 1.0            # force de freinage quand la voiture va trop vite
BRAKE_LIMIT = 1.0           # freinage maximal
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
        self.last_speed = 0.0
        self.last_x = self.last_z = 0.0

        # Carte des virages construite au fil des tours (pour freiner avant les virages)
        self.track_pos, self.track_steer, self.track_time = [], [], []

        # Chronomètre des tours (position de départ = première position reçue)
        self.start_pos = None
        self.lap_start = None
        self.left_start = False
        self.lap_times = []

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

    def expert_speed(self, steering):
        """Régulateur de vitesse : renvoie (accélération, frein).

        La vitesse visée baisse quand on braque ou quand la voiture s'écarte
        du centre. Réduire seulement l'accélération ne suffit pas : la voiture
        garde son élan. On freine donc si elle va nettement trop vite.
        """
        effort = max(abs(steering), min(1.0, abs(self.last_cte)))
        target = self.speed_for(effort)
        ahead = self.upcoming_limit()
        if ahead is None:
            # Piste encore inconnue : prudence
            target = min(SPEED_FIRST_LAP, target)
        else:
            # On ralentit AVANT les virages : vitesse compatible avec la distance de freinage
            target = min(target, ahead)
        error = target - self.last_speed
        throttle = min(THROTTLE_LIMIT, max(0.0, THROTTLE_BASE + KV * error))
        brake = 0.0
        if error < -0.1:
            throttle = 0.0
            brake = min(BRAKE_LIMIT, BRAKE_GAIN * (-error))
        return throttle, brake

    @staticmethod
    def speed_for(effort):
        """Vitesse permise pour un braquage donné : pleine vitesse dans les courbes douces."""
        k = min(1.0, max(0.0, (effort - STEER_FREE) / (1.0 - STEER_FREE)))
        return SPEED_MAX - (SPEED_MAX - SPEED_MIN) * k

    def remember(self):
        """Mémorise la position et le braquage de l'expert : la carte des virages."""
        if self.last_speed > 0.2:
            self.track_pos.append((self.last_x, self.last_z))
            self.track_steer.append(abs(self.expert_cmd))
            self.track_time.append(time.time())

    def upcoming_limit(self):
        """Vitesse maximale permise maintenant, compte tenu des virages à venir (None si piste inconnue).

        Pour chaque point mémorisé devant la voiture (distance d), la vitesse permise
        y est speed_for(braquage). Pour pouvoir freiner à temps, la vitesse actuelle
        ne doit pas dépasser sqrt(v_point² + 2 × DECEL × d).
        """
        now = time.time()
        n = len(self.track_time)
        # On cherche uniquement dans les passages anciens (au moins 8 s), pas dans la portion qu'on vient de rouler
        old = n
        while old > 0 and now - self.track_time[old - 1] < 8.0:
            old -= 1
        if old < 100 or self.lap_times == []:
            return None
        pos = np.asarray(self.track_pos[:old])
        d2 = (pos[:, 0] - self.last_x) ** 2 + (pos[:, 1] - self.last_z) ** 2
        j = int(np.argmin(d2))
        if d2[j] > 1.0:
            return None
        dist, limit = 0.0, SPEED_MAX
        for k in range(j, old - 1):
            step = float(np.hypot(*(pos[k + 1] - pos[k])))
            if step > 0.5:          # saut = reset, la suite n'est plus le même passage
                break
            dist += step
            v_point = self.speed_for(self.track_steer[k + 1])
            limit = min(limit, (v_point ** 2 + 2 * DECEL * dist) ** 0.5)
            if dist >= LOOKAHEAD:
                break
        return limit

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
            self.last_speed = float(json_packet.get("speed", 0.0))
            self.last_x = float(json_packet.get("pos_x", 0.0))
            self.last_z = float(json_packet.get("pos_z", 0.0))
            if self.recording:
                self.update_lap(json_packet)

            if self.recording:
                self.save_sample(json_packet, cte)

    def update_lap(self, pkt):
        """Détecte le passage par la position de départ pour chronométrer les tours."""
        x, z = float(pkt.get("pos_x", 0.0)), float(pkt.get("pos_z", 0.0))
        now = time.time()
        if self.start_pos is None:
            self.start_pos, self.lap_start, self.left_start = (x, z), now, False
            return
        dist = ((x - self.start_pos[0]) ** 2 + (z - self.start_pos[1]) ** 2) ** 0.5
        if dist > 2.0:
            self.left_start = True
        elif dist < 0.5 and self.left_start:
            lap = now - self.lap_start
            self.lap_times.append(lap)
            print(f"*** Tour {len(self.lap_times)} : {lap:.1f} s ***")
            self.lap_start, self.left_start = now, False

    def save_sample(self, pkt, cte):
        # Voiture trop loin du centre : même l'expert ne rattrape plus, on n'enregistre pas
        if abs(cte) > MAX_RECORD_CTE:
            self.n_skipped += 1
            return

        # Écrit l'image telle qu'envoyée par le simulateur (pas de ré-encodage)
        ext = "png"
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
        racer_name = "Khaoula"
        car_name = "NeuroDrive"

        msg = {"msg_type": "racer_info", "racer_name": racer_name,
               "car_name": car_name, "bio": "", "country": "Maroc", "guid": "collecte"}
        self.send_now(json.dumps(msg))
        time.sleep(0.2)

        msg = ('{ "msg_type" : "car_config", "body_style" : "car01", "body_r" : "255", '
               '"body_g" : "0", "body_b" : "255", "car_name" : "%s", "font_size" : "100" }' % car_name)
        self.send_now(msg)
        time.sleep(0.2)

        # Caméra principale : PNG 160x120 (compression sans perte, aucun pixel modifié).
        msg = ('{ "msg_type" : "cam_config", "fov" : "150", "fish_eye_x" : "0", "fish_eye_y" : "0", '
               '"img_w" : "160", "img_h" : "120", "img_d" : "3", "img_enc" : "PNG", '
               '"offset_x" : "0.0", "offset_y" : "0", "offset_z" : "0.0" }')
        self.send_now(msg)
        time.sleep(0.2)

        self.send_now('{ "msg_type" : "cam_config_b", "enabled": "false"}')
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "lidar_config", "enabled": "false"}')
        time.sleep(0.2)

    # ---------- Envoi des commandes ----------
    def send_controls(self, steering, throttle, brake=0.0):
        msg = {"msg_type": "control", "steering": str(steering),
               "throttle": str(throttle), "brake": str(brake)}
        self.send(json.dumps(msg))

    def reset_car(self):
        self.send_now('{ "msg_type" : "reset_car" }')
        self.noise_left = 0
        self.n_resets += 1
        time.sleep(0.5)
        # Évite de redéclencher un reset avec l'ancien cte avant la nouvelle télémétrie
        self.last_cte = self.dcte = self.expert_cmd = 0.0
        self.last_hit = "none"
        # Après un reset, la voiture repart du départ : le tour en cours ne compte pas
        self.lap_start, self.left_start = time.time(), False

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

        self.remember()
        throttle, brake = self.expert_speed(steering)
        self.send_controls(steering, throttle, brake)

    def close(self):
        self.csv_file.flush()
        self.csv_file.close()


def main():
    logging.basicConfig(level=logging.INFO)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "data_multi", SCENE, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    print(f"Piste : {SCENE} | vitesse max : {SPEED_MAX}")
    client = DataCollector(address=(HOST, PORT), out_dir=out_dir)
    time.sleep(1)

    client.send_now('{ "msg_type" : "load_scene", "scene_name" : "%s" }' % SCENE)
    time.sleep(0.2)
    client.send_config()

    # Attendre que la voiture apparaisse
    t0 = time.time()
    while not client.car_loaded and time.time() - t0 < 15:
        time.sleep(0.1)
    if not client.car_loaded:
        print(f"La voiture n'est pas apparue : le nom de piste '{SCENE}' est peut-être faux.")
        print("Vérifie le nom exact dans le menu du simulateur, puis relance.")
        client.stop()
        client.close()
        shutil.rmtree(out_dir, ignore_errors=True)     # on supprime le dossier vide
        return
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
    if client.lap_times:
        laps = ", ".join(f"{t:.1f}" for t in client.lap_times)
        print(f"Tours complets : {len(client.lap_times)} | temps (s) : {laps} | "
              f"meilleur : {min(client.lap_times):.1f} s")
    else:
        print("Aucun tour complet sans reset.")
    if client.n_resets / minutes <= 0.5:
        print("-> Expert bien réglé : tu peux activer les perturbations et collecter.")
    else:
        print("-> Trop de resets : relance avec une vitesse max plus basse, par ex. :")
        print(f"   .venv\\Scripts\\python.exe collect_data_multi.py {SCENE} {max(1.0, SPEED_MAX - 0.3):.1f}")
        print("   (si la voiture part tout de suite dans le décor : KP et KD de signe opposé, voir les paramètres)")
    print("=" * 50)


if __name__ == "__main__":
    main()
