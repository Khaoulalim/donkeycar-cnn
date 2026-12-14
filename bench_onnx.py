"""
Accélération du CNN avec ONNX Runtime (moteur de calcul optimisé pour le CPU).

1. Exporte le modèle PyTorch vers models/pilotnet.onnx
2. Vérifie que les prédictions sont identiques à PyTorch
3. Mesure le temps de calcul selon le nombre de threads

Installation (une seule fois) :
    .venv\\Scripts\\python.exe -m pip install onnx onnxruntime
Utilisation :
    .venv\\Scripts\\python.exe bench_onnx.py
"""
import os
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

from utils import PilotNet

MODEL_PATH = "models/pilotnet_best.pt"
ONNX_PATH = "models/pilotnet.onnx"
N = 200


def main():
    import onnxruntime as ort

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt = torch.load(os.path.join(script_dir, MODEL_PATH), map_location="cpu")
    model = PilotNet()
    model.load_state_dict(ckpt["model"])
    model.eval()

    # 1. Export vers ONNX
    onnx_path = os.path.join(script_dir, ONNX_PATH)
    x = torch.zeros(1, 3, 66, 200)
    torch.onnx.export(model, x, onnx_path, input_names=["image"], output_names=["angle"],
                      opset_version=17, dynamo=False)
    print(f"Modèle exporté : {ONNX_PATH}")

    # 2. Vérification : mêmes prédictions que PyTorch sur des images aléatoires
    xs = torch.rand(20, 1, 3, 66, 200) * 2 - 1
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        ecart = max(abs(model(xi).item() - sess.run(None, {"image": xi.numpy()})[0].item()) for xi in xs)
    print(f"Écart max avec PyTorch : {ecart:.2e} (doit être très petit, < 1e-4)")

    # 3. Temps de calcul
    xn = x.numpy()
    print(f"{'threads':>8} | {'ONNX Runtime (ms)':>18}", flush=True)
    for n in (1, 2, 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        for _ in range(20):
            s.run(None, {"image": xn})
        t = time.perf_counter()
        for _ in range(N):
            s.run(None, {"image": xn})
        print(f"{n:>8} | {1000 * (time.perf_counter() - t) / N:>18.1f}", flush=True)


if __name__ == "__main__":
    main()
