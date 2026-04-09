"""
=============================================================================
  TASK 3: Car Price Prediction with Machine Learning & Deep Learning
  CodeAlpha Data Science Internship — Month 1
=============================================================================
  Models:
    1. Ridge Regression       (linear model w/ regularization)
    2. Random Forest Regressor
    3. XGBoost Regressor
    4. Deep Learning MLP      (Keras / TensorFlow)

  Techniques:
    - 3-Fold Cross-Validation on all traditional models
    - GridSearchCV with tuned parameter grids
    - Automated preprocessing pipeline
    - Side-by-side model comparison with plots
=============================================================================
"""

# ── 1. IMPORTS ──────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# reproducibility
np.random.seed(42)
tf.random.set_seed(42)


# ── 2. LOAD & EXPLORE DATA ─────────────────────────────────────────────────
# *** Replace with YOUR dataset path ***
DATA_PATH = "car_data.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape : {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nBasic statistics:\n{df.describe()}")


# ── 3. DATA PREPROCESSING ──────────────────────────────────────────────────

# --- 3a. Auto-detect the target column ---
TARGET_CANDIDATES = ["price", "selling_price", "sold_price", "msrp"]

target_col = None
for col in df.columns:
    if col.strip().lower().replace(" ", "_") in TARGET_CANDIDATES:
        target_col = col
        break

if target_col is None:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    target_col = numeric_cols[-1]
    print(f"\n⚠  Auto-target not found. Using '{target_col}'")
else:
    print(f"\n✅ Target column: '{target_col}'")

# --- 3b. Drop ID-like columns (unique per row) ---
drop_cols = [
    col for col in df.columns
    if col != target_col
    and (df[col].nunique() == len(df) or col.lower() in ["car_id", "id"])
]
if drop_cols:
    print(f"Dropping ID columns: {drop_cols}")
    df.drop(columns=drop_cols, inplace=True)

# --- 3c. Fill missing values ---
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ["float64", "int64"]:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)

# --- 3d. Label-encode categorical features ---
label_encoders = {}
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

print(f"Encoded columns: {cat_cols}")

# --- 3e. Split features / target ---
X = df.drop(columns=[target_col])
y = df[target_col]
print(f"\nFeatures: {X.shape}  |  Target: {y.shape}")


# ── 4. TRAIN-TEST SPLIT & SCALING ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")


# ── 5. EVALUATION HELPER ───────────────────────────────────────────────────
def evaluate(name, y_true, y_pred):
    """Calculate and print MAE, RMSE, R² for one model."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n── {name} ──")
    print(f"  MAE  : {mae:,.2f}")
    print(f"  RMSE : {rmse:,.2f}")
    print(f"  R²   : {r2:.4f}")
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2}


# ═══════════════════════════════════════════════════════════════════════════
#   TRADITIONAL MODELS  (all use GridSearchCV with cv=3)
# ═══════════════════════════════════════════════════════════════════════════

# ── 6. MODEL 1 — RIDGE REGRESSION ──────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL 1: RIDGE REGRESSION")
print("=" * 60)

ridge_grid = GridSearchCV(
    Ridge(),
    param_grid={
        "alpha": [0.01, 0.1, 1, 10, 100],      # regularization strength
        "solver": ["auto", "svd", "cholesky"]
    },
    cv=3, scoring="r2", n_jobs=-1
)
ridge_grid.fit(X_train_scaled, y_train)

print(f"Best params: {ridge_grid.best_params_}")
print(f"Best CV R² : {ridge_grid.best_score_:.4f}")

ridge_pred    = ridge_grid.best_estimator_.predict(X_test_scaled)
ridge_results = evaluate("Ridge Regression", y_test, ridge_pred)


# ── 7. MODEL 2 — RANDOM FOREST ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL 2: RANDOM FOREST")
print("=" * 60)

rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid={
        "n_estimators":     [100, 200, 300],    # number of trees
        "max_depth":        [10, 20, None],     # max tree depth
        "min_samples_split": [2, 5],            # min samples to split
        "min_samples_leaf":  [1, 2]             # min samples per leaf
    },
    cv=3, scoring="r2", n_jobs=-1
)
rf_grid.fit(X_train, y_train)              # tree models don't need scaling

print(f"Best params: {rf_grid.best_params_}")
print(f"Best CV R² : {rf_grid.best_score_:.4f}")

rf_pred    = rf_grid.best_estimator_.predict(X_test)
rf_results = evaluate("Random Forest", y_test, rf_pred)


# ── 8. MODEL 3 — XGBOOST ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL 3: XGBOOST")
print("=" * 60)

xgb_grid = GridSearchCV(
    XGBRegressor(random_state=42, verbosity=0),
    param_grid={
        "n_estimators":    [100, 200, 300],     # boosting rounds
        "max_depth":       [3, 5, 7],           # tree depth
        "learning_rate":   [0.01, 0.1, 0.2],    # shrinkage
        "subsample":       [0.8, 1.0],          # row sampling
        "colsample_bytree": [0.8, 1.0]          # column sampling
    },
    cv=3, scoring="r2", n_jobs=-1
)
xgb_grid.fit(X_train, y_train)

print(f"Best params: {xgb_grid.best_params_}")
print(f"Best CV R² : {xgb_grid.best_score_:.4f}")

xgb_pred    = xgb_grid.best_estimator_.predict(X_test)
xgb_results = evaluate("XGBoost", y_test, xgb_pred)


# ═══════════════════════════════════════════════════════════════════════════
#   DEEP LEARNING MODEL
# ═══════════════════════════════════════════════════════════════════════════

# ── 9. MODEL 4 — KERAS MLP ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL 4: DEEP LEARNING MLP")
print("=" * 60)

n_features = X_train_scaled.shape[1]

model = Sequential([
    Dense(128, activation="relu", input_shape=(n_features,)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(1)                                # single output = predicted price
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)
model.summary()

early_stop = EarlyStopping(
    monitor="val_loss", patience=20, restore_best_weights=True
)

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

dl_pred    = model.predict(X_test_scaled).flatten()
dl_results = evaluate("Deep Learning MLP", y_test, dl_pred)


# ── 10. COMPARISON TABLE ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

results_df = (
    pd.DataFrame([ridge_results, rf_results, xgb_results, dl_results])
    .sort_values("R2", ascending=False)
    .reset_index(drop=True)
)
print(results_df.to_string(index=False))
print(f"\n🏆 Best model: {results_df.iloc[0]['Model']}  "
      f"(R² = {results_df.iloc[0]['R2']:.4f})")


# ── 11. PLOTS ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Car Price Prediction — Model Comparison",
             fontsize=16, fontweight="bold")

COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

# 11a. R² bar chart
ax = axes[0, 0]
ax.barh(results_df["Model"], results_df["R2"], color=COLORS)
ax.set_xlabel("R² Score")
ax.set_title("R² by Model")
ax.set_xlim(0, 1)

# 11b-e. Actual vs Predicted scatter for each model
preds_dict = {
    "Ridge Regression": ridge_pred,
    "Random Forest":    rf_pred,
    "XGBoost":          xgb_pred,
    "Deep Learning MLP": dl_pred
}

for idx, (name, preds) in enumerate(preds_dict.items()):
    row, col = divmod(idx + 1, 3)
    ax = axes[row, col]
    ax.scatter(y_test, preds, alpha=0.5, s=20, color=COLORS[idx])
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "r--", lw=1)        # perfect-prediction line
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title(f"{name}\nR² = {r2_score(y_test, preds):.4f}")

# 11f. DL training curve
ax = axes[1, 2]
ax.plot(history.history["loss"], label="Train Loss")
ax.plot(history.history["val_loss"], label="Val Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_title("DL Training Curve")
ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Plot saved: model_comparison.png")


# ── 12. FEATURE IMPORTANCE ─────────────────────────────────────────────────
importances = rf_grid.best_estimator_.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feat_imp.head(15).plot(kind="barh", color="#55A868")
plt.xlabel("Importance")
plt.title("Top 15 Features (Random Forest)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Plot saved: feature_importance.png")

print("\n🎉 All done!")
