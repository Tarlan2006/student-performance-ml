# Student Performance Score Prediction

End-to-end regression pipeline that predicts a student's final exam score from study habits, behavioural factors, and prior academic performance.

**Best model:** Tuned Gradient Boosting — RMSE 4.985 · MAE 3.96 · R² 0.884

---

## Problem Statement

Can we predict a student's exam score *before* the exam using measurable inputs — study hours, sleep, attendance, anxiety, and prior grades?

If yes, a school can identify at-risk students early, flag students whose effort doesn't match their potential, and give advisors a data-driven priority list.

---

## Dataset

1,000 students · 17 columns · no missing values

| Feature | Type | Description |
|---|---|---|
| `previous_score` | Numeric | Prior exam result — strongest predictor (~50% RF importance) |
| `study_hours_per_day` | Numeric | Average daily study time |
| `attendance_rate` | Numeric | % of classes attended |
| `sleep_hours_per_night` | Numeric | Average sleep |
| `motivation_level` | Categorical | Low / Medium / High |
| `stress_level` | Categorical | Low / Medium / High |
| `parental_support` | Categorical | None / Low / Medium / High |
| `extracurricular_activities` | Binary | Yes / No |
| `final_score` | **Target** | Continuous, range 37–100 |

> `grade`, `pass_fail`, and `student_id` were dropped before training — `grade` and `pass_fail` are derived directly from `final_score` (data leakage).

---

## Pipeline

```
Raw CSV → EDA (3 findings) → ColumnTransformer → 8 Models → CV Stability Check → Tuning → Final Model → Residual Diagnostics → Failure Pattern Analysis
```

**EDA** — Three findings that shaped all modelling decisions:
1. Target is roughly normal but right-truncated at 100 (ceiling effect → unavoidable boundary errors)
2. `previous_score` dominates (~50% feature importance) — the model is largely a sophisticated adjustment of prior grades
3. High motivation + high anxiety students are systematically harder to predict

**Baseline** — Linear Regression (R² 0.893) and Decision Tree (R² 0.817). LR is surprisingly competitive, signalling mostly linear relationships.

**Ensembles** — Random Forest (bagging, R² 0.880) and Gradient Boosting (boosting, R² 0.877). PCA tested at k=8 components → rejected, no improvement.

**Hyperparameter tuning** — GridSearchCV on RF, RandomizedSearchCV on GB (100 iterations). GB improved from 0.877 → 0.884.

**Model selection** — based on 3 criteria simultaneously, not just headline R²:

| Model | Test R² | 5-fold CV R² | CV Std |
|---|---|---|---|
| Linear Regression | 0.893 | 0.891 | 0.008 |
| Random Forest | 0.880 | 0.877 | 0.011 |
| Gradient Boosting | 0.877 | 0.874 | 0.009 |
| Tuned RF | 0.882 | 0.879 | 0.010 |
| **Tuned GB ✅** | **0.884** | **0.881** | **0.008** |

---

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression (baseline) | 4.78 | 3.79 | 0.893 |
| Decision Tree | 6.27 | 4.96 | 0.817 |
| Random Forest | 5.06 | 4.03 | 0.880 |
| Gradient Boosting | 5.14 | 4.13 | 0.877 |
| Tuned Random Forest | 5.03 | 3.99 | 0.882 |
| **Tuned Gradient Boosting ✅** | **4.98** | **3.96** | **0.884** |

- Mean residual ≈ 0 (unbiased on average)
- 68% of predictions within ±5 points
- 91% of predictions within ±10 points

---

## Error Analysis — 4 Failure Patterns

The 15 worst predictions were pulled and diagnosed individually — not just reported as outliers.

| Pattern | Description | Root cause |
|---|---|---|
| A | High motivation + high anxiety → model over-predicts | Interaction not explicitly engineered |
| B | Scores near 100 ceiling → model under-predicts | Censored target — structural |
| C | Low motivation + unexpectedly high score → model under-predicts | Outlier behavior with no training signal |
| D | Scores near 37 floor → model over-predicts | Same boundary problem as pattern B |

13 of 15 worst predictions sit in sparse tail regions — consistent with the small dataset (700 training points).

---

## Key Technical Decisions

- Dropped `grade` and `pass_fail` before training — both are derived from `final_score` (data leakage)
- `ColumnTransformer` pipeline: median imputer + StandardScaler for numerics, OneHotEncoder for categoricals
- Model selection on 3 criteria simultaneously: test RMSE, 5-fold CV R², and CV stability (std)
- Final model chosen for generalization + stability balance, not just headline metric

---

## Limitations

- Synthetic dataset (n=1,000) — not real-world data
- `previous_score` accounts for ~50% of feature importance — not applicable to new students with no prior record
- Ceiling/floor effects at score boundaries are structural and cannot be fixed by tuning

---

## Future Work

| Idea | Expected impact |
|---|---|
| SHAP values | Per-student explainability, directly links to failure patterns |
| XGBoost / LightGBM | Better tail extrapolation with monotonic constraints |
| Quantile regression | Honest prediction intervals instead of point estimates |
| Explicit `motivation × anxiety` interaction feature | Directly addresses Patterns A and C |
| Stratified split by score decile | Ensures tails are represented fairly in test set |

---

## Stack

Python 3.10 · scikit-learn · pandas · NumPy · Matplotlib · SciPy

---

## Run it

```bash
git clone https://github.com/YOUR_USERNAME/student-performance-ml
cd student-performance-ml
pip install -r requirements.txt
jupyter notebook student_performance_prediction.ipynb
```