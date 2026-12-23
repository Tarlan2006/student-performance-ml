"""Compare linear regression and tuned gradient boosting on low and high scores.

Uses the same data split and parameters as the notebook.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = pd.read_csv("student_performance_interactions.csv")
data = pd.get_dummies(
    data.drop(columns=["student_id", "grade", "pass_fail"]),
    columns=["parent_education_level", "study_environment"],
    drop_first=True,
)
X, y = data.drop(columns="final_score"), data["final_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Tuned Gradient Boosting": GradientBoostingRegressor(
        n_estimators=269, max_depth=4, learning_rate=0.014612485008283152,
        subsample=0.7139996989640846, min_samples_split=4, random_state=42,
    ),
}
groups = {
    "all": y_test == y_test,
    "below 50": y_test < 50,
    "above 95": y_test > 95,
}

rows = []
for name, model in models.items():
    error = y_test - model.fit(X_train, y_train).predict(X_test)
    for group, mask in groups.items():
        rows.append({
            "model": name, "group": group, "students": int(mask.sum()),
            "RMSE": round(float(np.sqrt((error[mask] ** 2).mean())), 2),
        })
print(pd.DataFrame(rows).to_string(index=False))
