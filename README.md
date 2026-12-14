# NeuroDrive : conduite autonome par CNN + LSTM dans le simulateur Donkey Car

Projet de deep learning (EMINES, option Data Sciences Industrielles) : une voiture apprend à conduire
**à partir de la seule image de sa caméra**, dans le simulateur **SDSandbox / Donkey Car**
(piste principale `roboracingleague_1`).

Méthode : **apprentissage par imitation** (*behavioral cloning*). Un expert automatique conduit,
on enregistre les images et ses commandes, puis un réseau de neurones apprend à reproduire
ces commandes à partir des images.

## Résultats

| Étape | Modèle | Meilleur tour | Sorties de piste |
|---|---|---|---|
| 1 | PilotNet (CNN), expert au centre de la piste | 44–48 s | 0 |
| 2 | CNN + LSTM (5 dernières images), même données | 44,1 s | 0 sur 12 tours |
| 3 | CNN + LSTM, **angle + vitesse**, données « ligne de course » | 23,4 s | 0 |
| 4 | Étape 3 avec une vitesse visée multipliée par 1,3 | **18,9 s** | 0 sur 6 tours |

- **LSTM** : sur les données de l'étape 2, la conduite est plus douce en ligne droite (variation moyenne
  de l'angle entre deux images : 0,07 contre 0,10 pour le CNN seul). Sur les données ligne de course,
  il réduit l'erreur de validation de 44 % sur l'angle et de 67 % sur la vitesse.
- **Temps réel** : le simulateur envoie 20 images/s. Grâce à **ONNX Runtime**, le CNN prend 3 à 7 ms
  par image sur CPU, contre 24 à 35 ms avec PyTorch. Le traitement complet (décodage, prétraitement,
  CNN + LSTM) prend environ 14 ms, soit une capacité d'environ 70 images/s.

## Démarche

1. **Collecte** (`collect_data.py`) : un expert suit le centre de la piste grâce à l'écart au centre
   (`cte`, fourni par le simulateur), avec un contrôleur PD lissé et un régulateur de vitesse qui freine
   avant les virages. Des perturbations aléatoires en ligne droite créent des situations de récupération.
   Images en **PNG** (sans perte), 160×120.
2. **Prétraitement** : on coupe le ciel (40 lignes en haut) et le capot (20 en bas), on redimensionne
   en 200×66 et on normalise dans [-1, 1]. Augmentation : symétrie horizontale (angle inversé) et luminosité.
3. **Entraînement** (notebooks, Google Colab) : PilotNet (NVIDIA, 252 691 paramètres, BatchNorm, ELU,
   Dropout), séparation train/validation **par session** pour éviter les fuites.
4. **LSTM** : l'encodeur convolutif de PilotNet (figé) transforme chaque image en 100 caractéristiques,
   et un LSTM (64 neurones) lit les 5 dernières images.
5. **Sortie vitesse** : le modèle prédit aussi la vitesse de l'expert 0,25 s plus tard,
   ce qui lui permet de ralentir **avant** les virages.
6. **Déploiement** : export **ONNX** et conduite en temps réel (`drive*.py`).

## Structure

```
.
├── collect_data.py          # collecte sur roboracingleague_1 (expert cte)
├── collect_data_multi.py    # collecte sur n'importe quelle piste -> data_multi/<piste>/
├── utils.py                 # prétraitement + architecture PilotNet
├── drive.py                 # conduite : PilotNet seul        (models/pilotnet.onnx)
├── drive_lstm.py            # conduite : CNN + LSTM            (models/encoder.onnx + lstm_head.onnx)
├── drive_speed.py           # conduite : CNN + LSTM angle + vitesse (models/*_speed*.onnx)
├── mesure_frequence.py      # images/s envoyées par le simulateur, temps de traitement
├── bench_cnn.py             # temps de calcul du CNN avec PyTorch
├── bench_onnx.py            # export ONNX + comparaison de vitesse
├── test_lidar.py            # essai du lidar du simulateur
├── exploration.ipynb        # données, prétraitement, entraînement de PilotNet
├── exploration_LSTM.ipynb   # PilotNet puis CNN + LSTM, export ONNX
├── models/                  # modèles exportés en ONNX
├── test_client copie.py     # client de test fourni (point de départ)
└── requirements.txt
```

Les données (environ 25 000 images par jeu) et les poids PyTorch (`.pt`) ne sont pas versionnés.

## Installation

Python 3.13, sous Windows :

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Simulateur : télécharger SDSandbox depuis les
[releases de gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar/releases).

## Utilisation

Lancer le simulateur et rester sur l'écran de menu, puis :

```powershell
# Collecte (5 min par session)
.venv\Scripts\python.exe collect_data.py
.venv\Scripts\python.exe collect_data_multi.py mini_monaco        # autre piste
.venv\Scripts\python.exe collect_data_multi.py mountain_track 1.4 # avec une vitesse max plus basse

# Conduite autonome (bilan affiché à la fin : tours, sorties, vitesse, douceur, temps de calcul)
.venv\Scripts\python.exe drive.py
.venv\Scripts\python.exe drive_lstm.py
.venv\Scripts\python.exe drive_speed.py
```

Réglages principaux en haut de chaque script :
- `drive.py` et `drive_lstm.py` : `SPEED_MAX = 1.6`, `SPEED_MIN = 0.8` (réglages des résultats ci-dessus) ;
- `drive_speed.py` : `MODE = "lstm"` ou `"cnn"`, `SPEED_FACTOR` (1.0 → 23,4 s, 1.2 → 20,1 s, 1.3 → 18,9 s),
  `MAX_CTE = 6.0` (sur la ligne de course, le `cte` dépasse 4 sans que la voiture sorte de la piste).

Chaque conduite enregistre un journal dans `runs/`.

## Limites et suite

- Les modèles des étapes 3 et 4 ont appris **une** piste : ils ne généralisent pas aux autres.
  En cours : collecte sur plusieurs pistes (`collect_data_multi.py`), forte augmentation
  (couleurs, ombres, décalages) et évaluation sur une piste jamais vue.
- Le `cte` du simulateur n'est pas une vraie distance au bord de la piste dans les virages.

## Références

- M. Bojarski et al., *End to End Learning for Self-Driving Cars*, arXiv:1604.07316, 2016 (PilotNet).
- S. Hochreiter, J. Schmidhuber, *Long Short-Term Memory*, Neural Computation, 1997.
- S. Ross, G. Gordon, D. Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS 2011 (DAgger).
- F. Codevilla et al., *Exploring the Limitations of Behavior Cloning for Autonomous Driving*, ICCV 2019.
- T. Kramer, [gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar) et SDSandbox.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime).

Données « ligne de course » des étapes 3 et 4 : collectées par une coéquipière du projet de groupe NeuroDrive.
