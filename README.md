# Citrus harvest forecasting – Les Domaines Agricoles

Kaggle competition (December 2025 – January 2026): forecast the harvest tonnage of each orchard plot for **Les Domaines Agricoles**.

## The problem
For each harvest of each plot, predict the tonnage picked (kg). The data covers **5 seasons (2020/21 to 2024/25), 5 regions and about 290 plots**:

| Source | Content |
|---|---|
| Harvests | date and tonnage per plot and variety |
| Plot register | surface, planting date, rootstock |
| Irrigation | 270,000+ daily water records |
| Fertilisation | 58,000 N, P, K inputs |
| Climate and rainfall | daily temperature, humidity, ET0 and monthly rainfall per farm |

## Approach
1. **Cleaning and merging** the six sources: common join keys, French date parsing, correction of impossible values (negative nitrogen, outliers), mapping of weather stations to sites.
2. **No look-ahead**: irrigation and fertilisation are summed only **up to the harvest date**, and every statistic learned from yields (encodings, optimal irrigation, previous yields) is computed on the training data only.
3. **Agronomy-based features**
   - tree-age sigmoid curve (young trees produce little, production stabilises at maturity), age squared
   - previous-season yield of the orchard and an **alternate-bearing index**
   - water per hectare, **water stress** (ET0 − irrigation), **water balance** (irrigation + rain − ET0), gap to the optimal irrigation
   - climate over the 3 and 6 months before harvest
4. **Target**: yield per hectare, converted back to tonnage with the active surface of the plot (plot sizes vary a lot).
5. **Models**: Random Forest, XGBoost and CatBoost (MAE loss), compared on a **time-based validation** (last season held out); the best one is retrained on all seasons.

## Results
Time-based validation: trained on the 2020/21 to 2022/23 seasons, evaluated on the **2023/24 season (391 harvests)**, mean absolute error on tonnage:

| Model | MAE (kg per harvest) |
|---|---|
| **XGBoost** | **33,700** |
| Random Forest | 33,824 |
| CatBoost | 35,679 |

XGBoost gives the lowest error and is retrained on all seasons to produce the final submission.

## Repository
```
citrus_yield_forecasting.ipynb   full pipeline: cleaning → features → validation → submission
requirements.txt
data/                            competition files go here (not included)
```

## How to run
```bash
pip install -r requirements.txt
# copy the competition files into data/:
# train.csv, test.csv, Irrigation*.csv (all parts), "Apports N.P.K.csv", Parcellaire.csv, BD_Climat_Domaines.xlsx
jupyter notebook citrus_yield_forecasting.ipynb
```

The competition data belongs to the organisers and is not redistributed here.

## Tools
Python, pandas, NumPy, scikit-learn, XGBoost, CatBoost, Jupyter

---
Khaoula LIMAM – Industrial Management engineering student (Industrial Data Science), EMINES – UM6P
