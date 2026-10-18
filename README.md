# Conduite autonome par CNN dans le simulateur Donkey Car

Projet de deep learning (EMINES) : apprendre à une voiture à suivre une piste à partir de la seule image de sa caméra, avec un réseau de neurones convolutif (CNN), dans le simulateur **SDSandbox / Donkey Car** (piste `roboracingleague_1`).

## Principe

L'approche est le **behavioral cloning** (apprentissage par imitation) :

1. **Collecte de données** : un pilote expert conduit la voiture dans le simulateur. Il utilise une information disponible uniquement dans le simulateur, l'écart au centre de la piste (`cte`), et calcule l'angle de braquage avec un contrôleur PD lissé. Des perturbations aléatoires en ligne droite produisent des situations de récupération.
2. **Entraînement** : un CNN apprend à prédire l'angle de braquage à partir de l'image caméra seule (régression).
3. **Conduite autonome** : le CNN remplace l'expert dans la boucle de contrôle.

## Structure

```
.
├── collect_data.py        # collecte des images et des labels
├── test_client copie.py   # client de test fourni (point de départ)
├── requirements.txt
└── data/                  # généré par collect_data.py (non versionné)
    └── run_YYYYMMDD_HHMMSS/
        ├── images/        # images caméra 160x120 (JPG)
        └── labels.csv     # image, steering, steering_applied, throttle, speed, cte, pos_x, pos_y, pos_z, hit, timestamp
```

## Installation

Python 3.13 recommandé.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Télécharger le simulateur Donkey Car depuis les [releases de gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar/releases).

## Collecte des données

1. Lancer le simulateur et rester sur l'écran de menu.
2. Lancer :
   ```powershell
   .venv\Scripts\python.exe collect_data.py
   ```
3. Chaque lancement crée une session de 5 minutes dans `data/` (environ 6 000 images).

Les réglages (gains `KP`/`KD`, accélération, perturbations) sont en haut de `collect_data.py`. Un bilan (images, resets) s'affiche à la fin de chaque session.

## Données

4 sessions de 5 minutes, environ 24 000 images. Les données ne sont pas incluses dans le dépôt (taille).

## Prochaines étapes

- [ ] Script d'entraînement du CNN (PilotNet, PyTorch)
- [ ] Conduite autonome avec le modèle entraîné
- [ ] Évaluation et analyse (Grad-CAM, généralisation à d'autres pistes)
