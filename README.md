# 🚗 Predicting Vehicle CO₂ Emissions with Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cs-fatimaali/co2-emissions-prediction/blob/main/notebooks/co2_emissions_prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3.7+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0.1+-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end regression project that predicts a vehicle's **CO₂ emissions (g/km)** from its technical specifications: engine size, cylinders, fuel type and fuel consumption.

> **Headline result:** a tuned Random Forest predicts CO₂ emissions on unseen vehicles with a **test RMSE of 2.51 g/km** (95% bootstrap CI: 2.36–2.74), about **1% of the average vehicle's emissions** (~251 g/km).

<p align="center">
  <img src="assets/bubble_plot.png" width="650" alt="Engine size vs fuel consumption, coloured by CO2 emissions">
</p>

---

## Why this matters

Physical emissions testing is costly and slow. A model that estimates CO₂ emissions from specifications alone could help:

- **Manufacturers** evaluate design choices early and prioritise efficient models for full certification testing
- **Regulators and consumers** understand a vehicle's environmental impact from its specs

## Dataset

[**CO2 Emission by Vehicles**](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles) (Podder, 2020, Kaggle), compiled from the [Government of Canada open data portal](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64).

| | |
|---|---|
| Rows | 7,385 vehicles |
| Features | Make, Model, Vehicle Class, Engine Size, Cylinders, Transmission, Fuel Type, Fuel Consumption (city / highway / combined, L/100 km and mpg) |
| Target | CO₂ Emissions (g/km), continuous, 96 to 522 |
| Missing values | None |

A copy is included in [`data/`](data/CO2_Emissions_Canada.csv), so the notebook runs without a Kaggle account.

## Approach

The project follows the end-to-end ML workflow from Géron's *Hands-On Machine Learning* (3rd ed.), adapted to this dataset.

1. **Stratified train/test split (80/20) on Fuel Type.** Compared with a purely random split, this cut the sampling error for the rare diesel class from 11.4% to under 0.1%. The single "natural gas" vehicle was dropped because a class needs at least two rows to be stratified.
2. **Exploratory analysis.** Correlations, scatter matrices and engineered ratio features (engine size per cylinder, city/highway ratio). Fuel consumption is by far the strongest predictor (r ≈ 0.92).
3. **Preprocessing pipeline** (`ColumnTransformer`):
   - log transform + scaling for the right-skewed fuel consumption features
   - one-hot encoding for Fuel Type (`handle_unknown="ignore"`)
   - standard scaling for the remaining numeric features
   - high-cardinality text columns (Make, Model) deliberately excluded
4. **Outlier analysis.** Isolation Forest flagged ~17% of rows, but they looked like genuine high-performance and heavy-duty vehicles, so they were kept.
5. **Model comparison** with 10-fold cross-validation, then **hyperparameter tuning** with `GridSearchCV` and `RandomizedSearchCV`.
6. **Final evaluation** on the held-out test set, with a bootstrap confidence interval, and the model saved with `joblib`.

## Results

| Model | Training RMSE | 10-fold CV RMSE (mean ± std) |
|---|---|---|
| Linear Regression | 4.69 | 4.70 ± 0.35 |
| Decision Tree | 1.19 | 3.04 ± 0.34 |
| Random Forest (default) | 1.45 | 2.74 ± 0.49 |
| **Random Forest (tuned)** | | **Test RMSE: 2.51** (95% CI 2.36–2.74) |

The tuned model uses `n_estimators=166` and `max_features=9`, found with randomized search.

**Most important features (Random Forest):**

| Feature | Importance |
|---|---|
| Fuel Consumption Comb (L/100 km), log | 0.75 |
| Fuel Consumption Comb (mpg) | 0.17 |
| Fuel Type: Ethanol (E85) | 0.05 |
| All other features | < 0.02 each |

<p align="center">
  <img src="assets/scatter_matrix.png" width="700" alt="Scatter matrix of key features">
</p>

## Repository structure

```
co2-emissions-prediction/
├── data/
│   └── CO2_Emissions_Canada.csv          # dataset (Government of Canada open data)
├── notebooks/
│   └── co2_emissions_prediction.ipynb    # full end-to-end workflow
├── assets/                               # figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

Running the notebook saves the trained model (`my_co2_emissions_model.pkl`) and figures (`images/`). Both are git-ignored.

## How to run

**Google Colab:** click the **Open in Colab** badge above and choose *Runtime → Run all*. The data loads automatically from this repository.

**Locally**

```bash
git clone https://github.com/cs-fatimaali/co2-emissions-prediction.git
cd co2-emissions-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
jupyter notebook co2_emissions_prediction.ipynb
```

The grid and randomized search cells take a few minutes on a normal laptop.

## Limitations

- **The task is close to a physical formula.** CO₂ emitted per km is roughly proportional to fuel burned per km, with a different constant for each fuel type. That is why fuel consumption dominates the feature importances and the error is so low. The model is most useful when fuel-consumption ratings are already known. Predicting emissions *before* those ratings exist would mean dropping the fuel-consumption features, which is a harder and more realistic problem.
- **Duplicate rows.** The dataset contains 1,103 exact duplicate rows (likely the same vehicle listed in more than one model year). These can end up in both the training and test sets, which may make the test score slightly optimistic.
- **Canada only.** Ratings follow Canadian testing standards and the Canadian vehicle market.

## Future work

- Train a model **without fuel-consumption features** to test how well emissions can be predicted from design specifications alone
- Remove duplicates, or split by vehicle model, so that no model appears in both training and test
- Use Vehicle Class and Transmission as features, and try gradient boosting (e.g. XGBoost, LightGBM)

## References

- Podder, D. (2020). *CO2 Emission by Vehicles* [Data set]. Kaggle. https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles
- Government of Canada. *Fuel Consumption Ratings.* Open Government Portal. Contains information licensed under the [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly.
