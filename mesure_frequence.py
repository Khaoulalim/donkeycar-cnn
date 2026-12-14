"""
Mesure de la fréquence : combien d'images par seconde le simulateur envoie,
et combien de temps notre traitement (décodage + prétraitement + CNN) prend par image.

Pour traiter 50 images/s, il faut :
  1. que le simulateur ENVOIE 50 images/s ;
  2. que notre traitement prenne MOINS de 20 ms par image (1 s / 50).

Utilisation (simulateur ouvert sur l'écran de menu) :
    .venv\\Scripts\\python.exe mesure_frequence.py
"""
import os
import json
import time
import base64
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from gym_donkeycar.core.sim_client import SDClient

from utils import preprocess, PilotNet

HOST, PORT = "127.0.0.1", 9091
SCENE = "roboracingleague_1"
MODEL_PATH = "models/pilotnet_best.pt"
DUREE = 15.0        # secondes de mesure (voiture à l'arrêt)


class Mesure(SDClient):
    def __init__(self, address):
        super().__init__(*address, poll_socket_sleep_time=0.001)
        self.car_loaded = False
        self.recu = []              # instants de réception des images
        self.last_image = None
        self.new_image = False
        self.mesure = False

    def on_msg_recv(self, pkt):
        t = pkt.get("msg_type")
        if t == "need_car_config":
            self.send_config()
        elif t == "car_loaded":
            self.car_loaded = True
        elif t == "telemetry":
            if self.mesure:
                self.recu.append(time.perf_counter())
            self.last_image = pkt["image"]
            self.new_image = True

    def send_config(self):
        self.send_now(json.dumps({"msg_type": "racer_info", "racer_name": "Khaoula",
                                  "car_name": "NeuroDrive", "bio": "", "country": "Maroc", "guid": "mesure"}))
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
        self.send_now('{ "msg_type" : "lidar_config", "enabled": "false"}')
        time.sleep(0.2)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt = torch.load(os.path.join(script_dir, MODEL_PATH), map_location="cpu")
    model = PilotNet()
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    with torch.inference_mode():
        model(torch.zeros(1, 3, 66, 200))

    c = Mesure((HOST, PORT))
    time.sleep(1)
    c.send_now('{ "msg_type" : "load_scene", "scene_name" : "%s" }' % SCENE)
    time.sleep(0.2)
    c.send_config()
    t0 = time.time()
    while not c.car_loaded and time.time() - t0 < 15:
        time.sleep(0.1)
    time.sleep(2.0)

    print(f"Mesure pendant {DUREE:.0f} s (voiture à l'arrêt)...")
    t_dec, t_pre, t_cnn, t_tot = [], [], [], []
    c.mesure = True
    debut = time.perf_counter()
    while time.perf_counter() - debut < DUREE:
        if not c.new_image:
            time.sleep(0.001)
            continue
        c.new_image = False
        a = time.perf_counter()
        img = Image.open(BytesIO(base64.b64decode(c.last_image))).convert("RGB")
        b = time.perf_counter()
        x = torch.from_numpy(preprocess(img)).permute(2, 0, 1).unsqueeze(0)
        d = time.perf_counter()
        with torch.inference_mode():
            model(x)
        e = time.perf_counter()
        t_dec.append(b - a); t_pre.append(d - b); t_cnn.append(e - d); t_tot.append(e - a)
    c.mesure = False
    c.stop()

    ecarts = np.diff(c.recu)
    print("=" * 55)
    print(f"Images envoyées par le simulateur : {len(c.recu) / DUREE:.1f} par seconde")
    if len(ecarts):
        print(f"  écart entre deux images : médiane {1000 * np.median(ecarts):.1f} ms, "
              f"max {1000 * ecarts.max():.1f} ms")
    ms = lambda v: f"{1000 * np.mean(v):.1f} ms (max {1000 * np.max(v):.1f})"
    print("Temps de traitement par image :")
    print(f"  décodage PNG   : {ms(t_dec)}")
    print(f"  prétraitement  : {ms(t_pre)}")
    print(f"  CNN            : {ms(t_cnn)}")
    print(f"  TOTAL          : {ms(t_tot)}")
    print(f"=> notre traitement pourrait suivre jusqu'à {1 / np.mean(t_tot):.0f} images/s")
    print("=" * 55)


if __name__ == "__main__":
    main()
