# Student Performance Prediction

**Eight regression models that predict a student's exam score. The simplest one, linear regression, came out best.**

Course project, Astana IT University · 1,000 students, synthetic data

## Results

The test set is 300 students. Cross-validation uses 5 folds. RMSE and MAE are in exam points.

| Model | RMSE | MAE | Test R² | CV R² |
|---|---|---|---|---|
| **Linear Regression** | **4.78** | **3.79** | **0.893** | **0.879 ± 0.010** |
| Linear Regression + PCA (8) | 4.84 | 3.84 | 0.891 | not run |
| Tuned Gradient Boosting | 4.98 | 3.96 | 0.884 | 0.865 ± 0.014 |
| Tuned Random Forest | 5.03 | 3.99 | 0.882 | 0.860 ± 0.016 |
| Random Forest | 5.06 | 4.03 | 0.880 | 0.858 ± 0.017 |
| Gradient Boosting + PCA (8) | 5.11 | 4.08 | 0.878 | not run |
| Gradient Boosting | 5.14 | 4.13 | 0.877 | 0.859 ± 0.012 |
| Decision Tree | 6.27 | 4.96 | 0.817 | 0.785 ± 0.031 |

Linear regression has the lowest error on the test set, the highest cross-validation score and the smallest spread between folds. It is also the easiest to explain, so it is the model I would use.

## What I changed my mind about

The course version chose tuned gradient boosting, on the assumption that a linear model would fail on very low and very high scores. I later tested that assumption, and it was wrong:

| Students in the test set | Linear Regression, RMSE | Tuned Gradient Boosting, RMSE |
|---|---|---|
| Below 50 points (24) | **6.17** | 7.53 |
| Above 95 points (16) | **5.64** | 6.64 |

The groups are small, but linear regression is better in both. `python check_extremes.py` repeats this check.

**Lesson:** tuning improved gradient boosting from R² 0.877 to 0.884 and still did not reach the baseline. Relationships in this data are mostly linear, so a more complex model had little to add.

## Approach

1. **Leakage check.** `grade` and `pass_fail` are calculated from the final score, so they were removed before training.
2. **Data analysis.** The previous score has a correlation of 0.84 with the final score. Scores are capped at 100.
3. **Preparation.** 16 features after one-hot encoding, 70/30 split, fixed random seed. Scaling is used only for PCA.
4. **Models.** Linear regression and a decision tree as baselines, then random forest, gradient boosting and two PCA variants.
5. **Tuning.** Grid search for random forest (36 combinations) and random search for gradient boosting (40 combinations).
6. **Error analysis.** Residual plots and a review of the 15 worst predictions.

## Where predictions fail

The notebook reviews the 15 largest errors of tuned gradient boosting. They fall into four groups:

| Pattern | What happens |
|---|---|
| High motivation, very low anxiety | The real score is higher than predicted |
| Real score of 100 | The prediction is too low because the scale is capped |
| Low motivation, high anxiety | The real score is lower than predicted |
| Very low scores | The prediction is pulled towards the average |

## Limitations

- The data is synthetic, so the results do not describe real students.
- The model depends heavily on previous scores and does not suit new students without a record.
- Cross-validation of the tuned models used parameters found on part of the same data, so their scores may be slightly optimistic. They still did not beat linear regression.

## Run it

```bash
git clone https://github.com/Tarlan2006/student-performance-ml
cd student-performance-ml
pip install -r requirements.txt
jupyter notebook student_performance_prediction.ipynb
```

Python, scikit-learn, pandas, NumPy, Matplotlib, SciPy
