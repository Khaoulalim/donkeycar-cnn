"""
Test du LIDAR du simulateur sur une piste (par défaut mini_monaco).

But : voir ce que le lidar "voit" (plots, barrières, murs) pour construire ensuite
un expert qui évite AUTOMATIQUEMENT n'importe quel obstacle, quel que soit son type
ou sa couleur. Le lidar ne sert qu'à l'expert pendant la collecte : le CNN, lui,
conduira avec la caméra seulement.

La voiture roule doucement au centre de la piste (pilote cte) pendant 90 s.
On enregistre à chaque image :
  - l'image caméra      -> lidar_test/<piste>_<date>/images/NNNNNN.png
  - les points du lidar -> lidar_test/<piste>_<date>/lidar.jsonl  (une ligne JSON par image)

Utilisation (simulateur ouvert sur l'écran de menu) :
    .venv\\Scripts\\python.exe test_lidar.py
    .venv\\Scripts\\python.exe test_lidar.py mini_monaco
"""
import os
import sys
import json
import time
import base64
from datetime import datetime

from gym_donkeycar.core.sim_client import SDClient

HOST, PORT = "127.0.0.1", 9091
SCENE = sys.argv[1] if len(sys.argv) > 1 else "mini_monaco"
DRIVE_TIME = 90.0
SPEED_TARGET = 1.0          # on roule doucement : c'est un test
KP, KD, STEER_SMOOTH, CTE_JUMP = 1.5, 8.0, 0.6, 0.2
CONTROL_PERIOD = 0.05

# Lidar : 3 nappes horizontales, de la plus haute à la plus basse, pour distinguer
# les obstacles bas (plots) des obstacles hauts (barrières, murs, voitures).
LIDAR = {
    "msg_type": "lidar_config",
    "degPerSweepInc": "2",      # un point tous les 2 degrés (180 points par nappe)
    "degAngDown": "0",          # angle de la première nappe
    "degAngDelta": "-4",        # écart d'angle entre deux nappes
    "numSweepsLevels": "3",     # nombre de nappes
    "maxRange": "10",           # portée maximale
    "noise": "0",
    "offset_x": "0", "offset_y": "0.15", "offset_z": "0",   # lidar monté bas, à l'avant
    "rot_x": "0",
}


class LidarTest(SDClient):
    def __init__(self, address, out_dir):
        super().__init__(*address, poll_socket_sleep_time=0.01)
        self.img_dir = os.path.join(out_dir, "images")
        os.makedirs(self.img_dir, exist_ok=True)
        self.log = open(os.path.join(out_dir, "lidar.jsonl"), "w")
        self.car_loaded = False
        self.recording = False
        self.n = 0
        self.n_with_lidar = 0
        self.first_lidar_printed = False
        self.last_cte = self.dcte = self.cmd = 0.0
        self.speed = 0.0

    def on_msg_recv(self, pkt):
        t = pkt.get("msg_type")
        if t == "need_car_config":
            self.send_config()
        elif t == "car_loaded":
            self.car_loaded = True
            print("Voiture chargée.")
        elif t == "telemetry":
            cte = float(pkt.get("cte", 0.0))
            d = cte - self.last_cte
            if abs(d) > CTE_JUMP:
                d = 0.0
            self.dcte = 0.5 * d + 0.5 * self.dcte
            self.last_cte = cte
            raw = max(-1.0, min(1.0, -(KP * cte + KD * self.dcte)))
            self.cmd = STEER_SMOOTH * raw + (1 - STEER_SMOOTH) * self.cmd
            self.speed = float(pkt.get("speed", 0.0))
            if self.recording:
                self.save(pkt, cte)

    def save(self, pkt, cte):
        fname = f"{self.n:06d}.png"
        with open(os.path.join(self.img_dir, fname), "wb") as f:
            f.write(base64.b64decode(pkt["image"]))
        lidar = pkt.get("lidar")
        if lidar:
            self.n_with_lidar += 1
            if not self.first_lidar_printed:
                self.first_lidar_printed = True
                print(f"Lidar reçu : {len(lidar)} points. Exemple : {lidar[:3]}")
        self.log.write(json.dumps({
            "image": fname, "t": round(time.time(), 3), "cte": round(cte, 4),
            "speed": round(self.speed, 3), "steering": round(self.cmd, 4),
            "pos_x": pkt.get("pos_x"), "pos_z": pkt.get("pos_z"),
            "hit": pkt.get("hit"), "lidar": lidar,
        }) + "\n")
        self.n += 1
        if self.n % 200 == 0:
            self.log.flush()
            print(f"{self.n} images | lidar présent dans {self.n_with_lidar}")

    def send_config(self):
        self.send_now(json.dumps({"msg_type": "racer_info", "racer_name": "Khaoula", "car_name": "NeuroDrive",
                                  "bio": "", "country": "Maroc", "guid": "lidartest"}))
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "car_config", "body_style" : "car01", "body_r" : "255", '
                      '"body_g" : "0", "body_b" : "255", "car_name" : "NeuroDrive", "font_size" : "100" }')
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "cam_config", "fov" : "150", "fish_eye_x" : "0", "fish_eye_y" : "0", '
                      '"img_w" : "160", "img_h" : "120", "img_d" : "3", "img_enc" : "PNG", '
                      '"offset_x" : "0.0", "offset_y" : "0", "offset_z" : "0.0" }')
        time.sleep(0.2)
        self.send_now('{ "msg_type" : "cam_config_b", "enabled": "false"}')
        time.sleep(0.2)
        self.send_now(json.dumps(LIDAR))
        time.sleep(0.2)

    def control(self):
        err = SPEED_TARGET - self.speed
        throttle = max(0.0, min(0.35, 0.08 + 0.3 * err))
        brake = 0.5 if err < -0.2 else 0.0
        self.send(json.dumps({"msg_type": "control", "steering": str(self.cmd),
                              "throttle": str(0.0 if brake else throttle), "brake": str(brake)}))


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "lidar_test", datetime.now().strftime(f"{SCENE}_%Y%m%d_%H%M%S"))
    c = LidarTest((HOST, PORT), out_dir)
    time.sleep(1)
    c.send_now('{ "msg_type" : "load_scene", "scene_name" : "%s" }' % SCENE)
    time.sleep(0.2)
    c.send_config()
    t0 = time.time()
    while not c.car_loaded and time.time() - t0 < 15:
        time.sleep(0.1)
    if not c.car_loaded:
        print(f"La voiture n'est pas apparue : vérifie le nom de la piste '{SCENE}'.")
        c.stop()
        return
    time.sleep(1.0)
    print(f"Test du lidar sur {SCENE} pendant {DRIVE_TIME:.0f} s -> {out_dir}")
    c.recording = True
    start = time.time()
    try:
        while time.time() - start < DRIVE_TIME:
            c.control()
            if c.aborted:
                break
            time.sleep(CONTROL_PERIOD)
    except KeyboardInterrupt:
        print("Arrêt demandé.")
    c.recording = False
    c.send(json.dumps({"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"}))
    time.sleep(1.0)
    c.stop()
    c.log.close()
    print("=" * 50)
    print(f"{c.n} images enregistrées, lidar présent dans {c.n_with_lidar}")
    if c.n_with_lidar == 0:
        print("AUCUNE donnée lidar reçue : envoie-moi ce message, on changera la configuration.")
    print(f"Envoie-moi le fichier : {os.path.join(out_dir, 'lidar.jsonl')}")
    print("=" * 50)


if __name__ == "__main__":
    main()
