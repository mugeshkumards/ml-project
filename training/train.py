import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

mlflow.set_tracking_uri((BASE_DIR / "mlruns").as_uri())

data = fetch_california_housing(as_frame=True)
df = data.frame
df.to_csv(DATA_DIR / "housing.csv", index=False)

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

models = {
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

best_model = None
best_rmse = float("inf")

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        mlflow.log_params(model.get_params() if hasattr(model, "get_params") else {})
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
        mlflow.set_tag("model_type", name)
        mlflow.sklearn.log_model(model, "model")

        print(f"{name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

joblib.dump(best_model, MODEL_DIR / "model.pkl")

model_info = {
    "model_name": type(best_model).__name__,
    "rmse": best_rmse,
    "feature_names": feature_names,
    "trained_at": datetime.now().isoformat(),
}
joblib.dump(model_info, MODEL_DIR / "model_info.pkl")

print(f"\nBest model: {type(best_model).__name__} with RMSE={best_rmse:.4f}")
print(f"Model saved to {MODEL_DIR}")
print(f"MLflow runs logged. View with: mlflow ui")
