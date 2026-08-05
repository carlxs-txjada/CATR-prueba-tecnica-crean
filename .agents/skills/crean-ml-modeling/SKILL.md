---
name: crean-ml-modeling
description: Standards for training propensity classification models and 12-month investment volume regression models for the CREAN Investment App.
---

# CREAN Machine Learning Modeling & Opportunity Sizing Skill

This skill defines the methodology for modeling adoption propensity and estimating investment volume for the new CREAN App.

## 1. Propensity Model (Adoption Probability)
- **Target Proxy**: Adopted `invesbot` (digital investment tool) or active investor with high digital engagement score.
- **Algorithms**: XGBoost / LightGBM Classifier / Random Forest / Logistic Regression benchmark.
- **Validation**: Stratified K-Fold CV (5 folds).
- **Metrics**: AUC-ROC, PR-AUC, Precision@K, Recall@K, Cumulative Gain / Lift Chart.

## 2. Investment Potential Model (12-Month Volume Estimation)
- **Target**: Total investable capacity or projected investment volume in 12 months based on `liquidez_disponible` + `capacidad_ahorro_anual` + `inversiones_reubicables`.
- **Algorithms**: XGBoost Regressor / LightGBM Regressor / Ridge Regression.
- **Metrics**: MAE, RMSE, R², WAPE (Weighted Absolute Percentage Error).

## 3. Business Opportunity Sizing & Segmentation
- **Decile Analysis**: Group customers by propensity deciles.
- **Priority Quadrants**: Matrix of (High Propensity vs High Investment Capacity).
- **Targeting Strategy**: Tier 1 (High Adoption + High Capital), Tier 2 (High Adoption + Medium Capital), Tier 3 (Nurture/Education).
