# Food Health Score Prediction (USDA Foods)

Predicting how healthy a food product is from its nutrition facts, using classic machine-learning regression models.

> Ozuqaviy tarkibiga qarab oziq-ovqat mahsulotining sog'lomlik darajasini (health_score) bashorat qiluvchi ML loyiha.

## Problem

Most people can read a nutrition label, but it is hard to turn calories, fat, sugar, fiber and vitamins into one simple answer: *is this food healthy?* This project trains models that predict a food's `health_score` directly from its nutrient values.

## Dataset

- **Source:** USDA FoodData Central (comprehensive foods export), `comprehensive_foods_usda (1).csv`
- **Size:** 40,000 food products, 24 columns
- **Target:** `health_score` (20 to 75 in this dataset, in steps of 5)
- **Main features:** serving size, calories, carbs, fat, saturated fat, protein, fiber, sugar, sodium, cholesterol, calcium, iron, vitamin C, food category, food type, data type

## Pipeline

1. **Cleaning** - dropped ID and free-text columns (`fdc_id`, `food_name`, `brand_*`, `ingredients`); filled missing numbers with the mean and missing categories with the mode.
2. **Encoding and scaling** - one-hot encoding for `data_type`, label encoding for the other categorical columns, Min-Max scaling (reusable `DataPreprocessing` class).
3. **EDA** - target distribution, correlation heatmap, outlier boxplots, category counts (plots are in the notebook, a short text report is in `data_analysis/`).
4. **Modeling** - 80/20 train/test split, 7 regression models compared.
5. **Feature engineering** - calorie density, protein/fat/carb ratios, sugar-to-fiber ratio, total micronutrients, saturated-fat ratio, all calculated from the Min-Max scaled columns, so they are relative indicators and not real units. The same 7 models were then trained again with these extra features. Correlation filtering, RFE and log transforms were also explored in the notebook, but they are not used in the final models.

## Results

Baseline models, on the 20% test set:

| Model | R² | MSE | MAE |
|---|---|---|---|
| **Random Forest** | **0.997** | **0.30** | 0.10 |
| Decision Tree | 0.996 | 0.44 | **0.06** |
| KNN (k=5) | 0.667 | 32.55 | 3.48 |
| Ridge | 0.328 | 65.77 | 5.68 |
| Lasso | 0.041 | 93.84 | 7.70 |
| Linear Regression | -0.154 | 112.90 | 5.44 |
| SVR (RBF) | -0.905 | 186.43 | 11.42 |

R² before and after feature engineering:

| Model | Baseline | With new features |
|---|---|---|
| Random Forest | 0.997 | 0.997 |
| Decision Tree | 0.996 | 0.994 |
| KNN (k=5) | 0.667 | 0.677 |
| Ridge | 0.328 | 0.354 |
| Lasso | 0.041 | 0.041 |
| Linear Regression | -0.154 | -2.513 |
| SVR (RBF) | -0.905 | -0.671 |

![R² comparison](project_results/r2_comparison.png)

Full results: `Based algorihms results/` (baseline, CSV and Excel) and `project_results/` (baseline vs. new features, CSV and charts).

**Key takeaways**

- Tree-based models capture the relationship almost perfectly, while linear models fail. This suggests `health_score` is a non-linear, rule-like function of the nutrients (thresholds such as "sugar above X lowers the score").
- The new features helped KNN, Ridge and SVR a little, but did not improve the best models.
- The most important features for Random Forest are sugar, fiber, sodium, saturated fat and protein.
- SVR stopped at the 10,000-iteration limit before converging, which likely explains its poor score.

## Next steps

- Remove duplicate rows before the split: about 5,000 rows are identical once names, brands and ingredients are dropped, so some test rows also appear in training and the scores may be too optimistic.
- Calculate the ratio features from the original values, before scaling.
- Fit the scaler on the training set only (scaling is currently done before the split).
- Use cross-validation and tune Random Forest / try Gradient Boosting (XGBoost, LightGBM).
- Explain individual predictions with SHAP.
- Wrap the best model in a small web app or API: enter nutrition facts, get a health score.

## Project structure

```
exem_project.ipynb              # full notebook: preprocessing, EDA, models, feature engineering
comprehensive_foods_usda (1).csv
data_preprocessed/preprocessed/ # R² summary table (preprocessed.csv)
data_analysis/                  # short EDA text report
Based algorihms results/        # baseline results (CSV, Excel)
project_results/                # baseline vs. new features (CSV, charts)
```

## How to run

```bash
pip install "pandas<3" numpy scikit-learn matplotlib seaborn plotly openpyxl jupyter
jupyter notebook exem_project.ipynb
```

The notebook needs pandas 2.x: its missing-value step does not work in pandas 3.

When you run it, the notebook:

- saves the baseline results to a new folder, `based_algorithms_results/` (the saved copy in this repo is in `Based algorihms results/`);
- overwrites `data_preprocessed/preprocessed/preprocessed.csv` with the cleaned dataset. To get the R² summary back, run `git restore data_preprocessed`.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Jupyter

## Author

**Khamidjon Ashuraliev** - [GitHub](https://github.com/hamidjonashuraliev) · [Telegram](https://t.me/John_dev_2070)
