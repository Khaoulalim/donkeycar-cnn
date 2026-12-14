"""
Mesure du temps de calcul du CNN selon le réglage, sans le simulateur.
Objectif : passer sous 20 ms par image (= 50 images/s).

Utilisation :
    .venv\\Scripts\\python.exe bench_cnn.py
"""
import os
import time
import warnings
import torch

warnings.filterwarnings("ignore")      # avertissements de dépréciation sans importance ici

from utils import PilotNet

MODEL_PATH = "models/pilotnet_best.pt"
N = 200


def chrono(f, x):
    for _ in range(20):          # échauffement
        f(x)
    t = time.perf_counter()
    for _ in range(N):
        f(x)
    return 1000 * (time.perf_counter() - t) / N


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt = torch.load(os.path.join(script_dir, MODEL_PATH), map_location="cpu")
    model = PilotNet()
    model.load_state_dict(ckpt["model"])
    model.eval()
    x = torch.zeros(1, 3, 66, 200)

    # Version "figée" : fusion BatchNorm + convolution, graphe optimisé
    print("Préparation de la version figée...", flush=True)
    try:
        with torch.inference_mode():
            fige = torch.jit.optimize_for_inference(torch.jit.trace(model, x))
            fige(x)
    except Exception as e:
        print(f"  version figée indisponible ({type(e).__name__}) : on mesure seulement la version normale")
        fige = None

    print(f"Processeurs logiques : {os.cpu_count()}")
    print(f"{'threads':>8} | {'normal (ms)':>12} | {'figé (ms)':>10}", flush=True)
    for n in sorted({1, 2, 4, max(1, (os.cpu_count() or 2) // 2)}):
        torch.set_num_threads(n)
        with torch.inference_mode():
            t1 = chrono(model, x)
            t2 = chrono(fige, x) if fige is not None else float("nan")
        print(f"{n:>8} | {t1:>12.1f} | {t2:>10.1f}", flush=True)


if __name__ == "__main__":
    main()
