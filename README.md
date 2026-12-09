# Ad Click (CTR) Prediction: leakage-free modelling and ad-spend decisions

Predict the probability that an ad impression is clicked, then turn the model into decisions on **targeting, bidding, frequency capping and inventory planning**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-tuned-2a78d6) ![XGBoost](https://img.shields.io/badge/XGBoost-✓-eb6834) ![CatBoost](https://img.shields.io/badge/CatBoost-✓-eda100) ![Optuna](https://img.shields.io/badge/Optuna-TPE-1baf7a)

![Case study walk-through](assets/walkthrough.gif)

[Watch the 40-second walk-through (MP4)](assets/walkthrough.mp4): problem, key findings, charts and recommendations.

## TL;DR
- **463K impressions, 6.8% CTR (14:1 imbalance)**, train = 2–7 Jul, test = the following weekend.
- Showed that the "obvious" user-CTR features **leak the label**: a random split scores **AUC 0.95**, the same model on future days scores **0.50**. Every click-history feature here is built strictly from earlier days.
- Time-based validation that mirrors production (fit 2–5 Jul, hold out 6–7 Jul).
- **Final model: blend of XGBoost, LightGBM and CatBoost. Hold-out AUC 0.633, top-decile lift 1.83×.** The top 30% of impressions by score capture ~46% of clicks.
- **Biggest driver is ad fatigue:** CTR drops from 8.6% on a user's first impression to 3.3% after 20+.
- SMOTE **hurt** ranking (AUC 0.606 vs 0.625), so we train on the natural distribution.

## Problem
An ad platform pays for impressions and earns on clicks. A calibrated click probability per impression lets it bid on value, cut wasted inventory and plan click volume per product. The case study also answers seven business questions (weekend effect, best and worst products, value of personalisation, SMOTE, drivers, inventory forecasting and high-propensity profiles).

## Approach
| Step | What was done |
|---|---|
| Data quality | Temporal train/test split, structural missingness (demographics missing together = user not profiled), 59% of test users seen in train |
| EDA | Wilson confidence intervals on every CTR cut; found a site-wide **CTR level shift on 5 July** (−17%) |
| Validation | inner (2–4 → 5 Jul) for tuning and thresholds · outer (2–5 → 6–7 Jul) for every reported metric · final refit on 2–7 Jul |
| Leakage proof | Corrupted hold-out labels and verified the history features don't change |
| Features (82) | Base fields · causal behaviour (frequency, recency per product/campaign/category) · past-day click history · session and traffic context. A 44-feature **real-time tier** uses only backward-looking signals |
| Imbalance | Natural vs class weights vs undersampling vs SMOTE, compared on AUC, PR-AUC and calibration |
| Models | Logistic Regression, Random Forest, XGBoost, LightGBM (Optuna, 30 trials), CatBoost, 3-GBM blend |
| Explainability | SHAP by feature and by feature family, plus model-free checks of each driver |

## Results (hold-out 6–7 Jul, 148,992 impressions)
| Model | ROC-AUC | PR-AUC | Top-decile lift |
|---|---|---|---|
| XGBoost | 0.6345 | 0.0958 | 1.84 |
| **Blend (3 GBMs), selected** | **0.6332** | **0.0957** | **1.83** |
| LightGBM | 0.6330 | 0.0957 | 1.81 |
| CatBoost | 0.6237 | 0.0931 | 1.78 |
| Random Forest | 0.6183 | 0.0922 | 1.77 |
| LightGBM, real-time tier | 0.6149 | 0.0870 | 1.64 |
| Logistic Regression | 0.6155 | 0.0871 | 1.63 |

A random model's PR-AUC is 0.062 (the base rate). AUCs in the 0.6s are typical for anonymised CTR logs with six days of history. The value is in the ranking and calibration, as the decile chart shows.

![Evaluation](assets/evaluation.png)

**What adds predictive power (ablation):** raw fields 0.547 → + behaviour 0.604 → + click history 0.612 → + user×product history 0.615 → + session context **0.633**.

![Feature attribution](assets/feature_attribution.png)

## Business recommendations
1. **Rank and bid on predicted probability.** Cut the bottom decile first, since it clicks at a third of the average rate.
2. **Frequency caps and pacing per user per campaign.** Fatigue is the largest effect in the data.
3. **Give product J more volume.** It has the highest CTR (9.3%) but gets only 2% of impressions. Review campaign 360936, which is the weakest for every product.
4. **No weekend bid modifier yet.** Sunday looks better only because of the 5 July shift. Against same-regime days, p = 0.54.
5. **Plan inventory with short-window product CTR.** Its error is 7.1%, against 15.2% for the full-history average.
6. **Deploy two tiers:** the real-time LightGBM in the ad-request path, and the full blend for batch scoring. Retrain daily and alert on CTR drift.

## Repository structure
```
├── notebooks/ad_click_prediction.ipynb   # end-to-end analysis (runs top to bottom)
├── data/README.md                        # where to put train.csv / test.csv
├── assets/                               # charts used in this README
├── requirements.txt
└── LICENSE                               # MIT, code only; data not included
```

## How to run
```bash
pip install -r requirements.txt
# put train.csv and test.csv in data/
jupyter notebook notebooks/ad_click_prediction.ipynb     # ~45–60 min on 2 cores
FAST=1 jupyter nbconvert --execute --to notebook notebooks/ad_click_prediction.ipynb   # quick smoke test
```
The output is `ad_click_test_predictions.csv`, with a click probability for each of the 128,858 test sessions. The seed is fixed at 42.

## Limitations
These are six days of observational logs, so the model can't learn weekly seasonality and click history is thin. Drivers are associations, so frequency caps and bid rules should be A/B tested. Session-context features look at a user's next impressions, so they belong in batch scoring only. That's why the real-time tier exists.

## Tech stack
Python · pandas · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · imbalanced-learn · SciPy · Matplotlib

---
**Yugandhar Dhande** · [LinkedIn](https://www.linkedin.com/in/yugandhar-dhande/) · [GitHub](https://github.com/yugandhard007)
