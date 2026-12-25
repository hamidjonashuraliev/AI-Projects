# Food Health Score Prediction (USDA Foods)

Predicting how healthy a food product is from its nutrition facts, using classic machine-learning regression models.

> Ozuqaviy tarkibiga qarab oziq-ovqat mahsulotining sog'lomlik darajasini (health_score) bashorat qiluvchi ML loyiha.

## Problem

Most people can read a nutrition label, but it is hard to turn calories, fat, sugar, fiber and vitamins into one simple answer: *is this food healthy?* This project trains models that predict a food's `health_score` directly from its nutrient values.

## Dataset

- **Source:** USDA FoodData Central (comprehensive foods export), `comprehensive_foods_usda (1).csv`
- **Size:** 40,000 food products, 24 columns (34,971 rows after removing duplicates)
- **Target:** `health_score` (20 to 75 in this dataset, in steps of 5)
- **Main features:** serving size, calories, carbs, fat, saturated fat, protein, fiber, sugar, sodium, cholesterol, calcium, iron, vitamin C, food category, food type, data type

## Pipeline

1. **Cleaning** - dropped ID and free-text columns (`fdc_id`, `food_name`, `brand_*`, `ingredients`) and removed 5,029 duplicate rows, so identical rows cannot be in both train and test.
2. **Split** - 80/20 train/test split, done before any statistics are calculated.
3. **Imputing, encoding and scaling** - missing numbers filled with the mean and missing categories with the mode, one-hot encoding for `data_type`, label encoding for the other categorical columns, Min-Max scaling. Means, modes and min/max values are learned from the training rows only (reusable `DataPreprocessing` class).
4. **EDA** - target distribution, correlation heatmap, outlier boxplots, category counts (plots are in the notebook, a short text report is in `data_analysis/`).
5. **Modeling** - 7 regression models compared.
6. **Feature engineering** - calorie density, protein/fat/carb ratios, sugar-to-fiber ratio, total micronutrients, saturated-fat ratio, calculated from the original (unscaled) values. The same 7 models were then trained again with these extra features. Correlation filtering, RFE and log transforms were also explored in the notebook, but they are not used in the final models.

## Results

Baseline models, on the 20% test set:

| Model | R² | MSE | MAE |
|---|---|---|---|
| **Random Forest** | **0.996** | **0.40** | 0.11 |
| Decision Tree | 0.996 | 0.45 | **0.06** |
| KNN (k=5) | 0.656 | 34.19 | 3.83 |
| Lasso | 0.125 | 87.09 | 7.42 |
| Ridge | -0.042 | 103.65 | 5.63 |
| Linear Regression | -0.236 | 122.96 | 5.53 |
| SVR (RBF) | -0.757 | 174.83 | 11.12 |

R² before and after feature engineering:

| Model | Baseline | With new features |
|---|---|---|
| Random Forest | 0.996 | 0.996 |
| Decision Tree | 0.996 | 0.995 |
| KNN (k=5) | 0.656 | 0.655 |
| Lasso | 0.125 | 0.125 |
| Ridge | -0.042 | -0.175 |
| Linear Regression | -0.236 | -3.053 |
| SVR (RBF) | -0.757 | -0.408 |

![R² comparison](project_results/r2_comparison.png)

Full results: `Based algorihms results/` (baseline, CSV and Excel) and `project_results/` (baseline vs. new features, CSV and charts).

**Key takeaways**

- Tree-based models capture the relationship almost perfectly, while linear models fail. This suggests `health_score` is a non-linear, rule-like function of the nutrients (thresholds such as "sugar above X lowers the score").
- The new features did not improve the best models. Only SVR gained from them, and it is still worse than predicting the average.
- The most important features for Random Forest are sugar, fiber, sodium, saturated fat and protein.
- SVR stopped at the 10,000-iteration limit before converging, which likely explains its poor score.

## Next steps

- Use cross-validation and tune Random Forest / try Gradient Boosting (XGBoost, LightGBM).
- Explain individual predictions with SHAP.
- Wrap the best model in a small web app or API: enter nutrition facts, get a health score.

## Project structure

```
exem_project.ipynb              # full notebook: preprocessing, EDA, models, feature engineering
comprehensive_foods_usda (1).csv
data_preprocessed/preprocessed/ # cleaned, scaled dataset
data_analysis/                  # short EDA text report
Based algorihms results/        # baseline results (CSV, Excel)
project_results/                # baseline vs. new features (CSV, charts)
```

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn plotly openpyxl jupyter
jupyter notebook exem_project.ipynb
```

The notebook works with pandas 2 and 3. Running it regenerates the cleaned dataset, the result tables and the charts in this repo.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Jupyter

## Author

**Khamidjon Ashuraliev** - [GitHub](https://github.com/hamidjonashuraliev) · [Telegram](https://t.me/John_dev_2070)
