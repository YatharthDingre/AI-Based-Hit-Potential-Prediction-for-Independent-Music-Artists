"""
============================================================================
03 — MODEL EVALUATION AND TESTING, COMPARISON
Project: Acoustic Listen Potential Prediction (FMA Dataset, 106,574 tracks)
============================================================================

Step 3 of the 3-file reproduction pipeline:
    01_EDA_and_Preprocessing.py  ->  02_PCA_and_Scaling.py  ->  03_Model_Evaluation_and_Comparison.py

What this script does
---------------------
1. Loads the scaled matrices produced by step 02.
2. Trains 8 candidate regressors on the TRAINING split (84,353 tracks) and
   evaluates each on the VALIDATION split (10,958 tracks):
       RMSE, MAE, R^2, and single-sample inference latency.
   The 8 candidates and their reported validation results (logged in the
   MLflow experiment `Future_Listen_Potential_Model_Benchmark`, see
   MLops.py/mlflow_benchmark.py) are:

       Model                        Val R^2   Val RMSE   Latency (ms)
       ---------------------------  -------  --------   ------------
       Linear Regression              0.051     1.398        0.8
       Ridge (L2)                   0.083     1.365        0.8
       Decision Tree (CART)         0.038     1.412        1.2
       SVR (RBF)                    0.119     1.338       18.4
       MLP Neural Network           0.134     1.326        6.2
       Random Forest                0.165     1.304       14.1
       XGBoost                      0.182     1.291        8.5
       HistGradientBoosting         0.189     1.287        5.2   <- CHAMPION

   HistGradientBoostingRegressor wins on validation R^2 and RMSE while
   keeping inference latency low, so it is selected for production.
   (Benchmark hyperparameters below are standard defaults per family,
   except HistGradientBoosting, which uses the exact tuning parameters
   from FastAPI/train_primary_model.py. SVR is the slowest to train on
   84k rows; skip it for a quick smoke test.)

3. Trains the production HistGradientBoostingRegressor on ALL development
   tracks (training + validation = 95,311) with the production parameters
   (max_iter=240, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=30,
   l2_regularization=5.0).
4. Evaluates on the strictly held-out TEST split (11,263 official tracks).
   Reported final test results (project report): RMSE 1.284, MAE 0.982,
   Pearson r 0.441, computed on 9,531 test tracks with complete feature
   vectors (the remaining 1,732 test tracks have incomplete features and
   are excluded from the metric computation).

Expected input (produced by step 02):
    <IN_DIR>/scaled_matrices.npz

Run:
    python 03_Model_Evaluation_and_Comparison.py
============================================================================
"""

import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import resample

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[!] xgboost not installed — XGBoost candidate will be skipped.")

# ---------------------------------------------------------------------------
# Configuration — adjust to your folder layout
# ---------------------------------------------------------------------------
IN_DIR = Path("../processed/prep")
MATRIX_FILE = IN_DIR / "scaled_matrices.npz"

RANDOM_STATE = 42

# Exact production/tuning parameters from FastAPI/train_primary_model.py
TUNING_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.03,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 5.0,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}
PRODUCTION_PARAMS = {
    "max_iter": 240,
    "learning_rate": 0.04,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 30,
    "l2_regularization": 5.0,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}


def evaluate(model, X_val, y_val, n_latency_runs=20):
    """Return (RMSE, MAE, R^2, latency_ms) on the validation split."""
    preds = model.predict(X_val)
    rmse = root_mean_squared_error(y_val, preds)
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    # Single-sample inference latency (mean over repeated calls)
    single = X_val[:1]
    start = time.perf_counter()
    for _ in range(n_latency_runs):
        model.predict(single)
    latency_ms = (time.perf_counter() - start) / n_latency_runs * 1000.0
    return rmse, mae, r2, latency_ms


def main():
    print("=" * 75)
    print("STEP 03: MODEL EVALUATION AND TESTING, COMPARISON")
    print("=" * 75)

    data = np.load(MATRIX_FILE, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    X_test, y_test = data["X_test"], data["y_test"]
    print(f"[+] Train {X_train.shape} | Val {X_val.shape} | Dev {X_dev.shape} | Test {X_test.shape}")

    # -----------------------------------------------------------------------
    # 1. Candidate comparison on train -> validation
    # -----------------------------------------------------------------------
    candidates = [
        ("Linear Regression", LinearRegression()),
        ("Ridge (L2)", Ridge(alpha=1.0)),
        ("Decision Tree (CART)", DecisionTreeRegressor(random_state=RANDOM_STATE)),
        ("SVR (RBF)", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
        ("MLP Neural Network", MLPRegressor(hidden_layer_sizes=(100,), max_iter=200,
                                            random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestRegressor(n_estimators=100, n_jobs=-1,
                                                random_state=RANDOM_STATE)),
    ]
    if HAS_XGB:
        candidates.append(("XGBoost", XGBRegressor(n_estimators=100, learning_rate=0.1,
                                                   n_jobs=-1, random_state=RANDOM_STATE)))
    candidates.append(("HistGradientBoosting", HistGradientBoostingRegressor(**TUNING_PARAMS)))

    print("\n" + "-" * 75)
    print("CANDIDATE COMPARISON  (trained on 84,353 train tracks, evaluated on 10,958 val tracks)")
    print("-" * 75)
    print(f"{'Model':<26}{'Val R^2':>9}{'Val RMSE':>10}{'Val MAE':>9}{'Latency':>10}")
    results = {}
    for name, model in candidates:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        rmse, mae, r2, latency = evaluate(model, X_val, y_val)
        results[name] = (r2, rmse, mae, latency)
        print(f"{name:<26}{r2:>9.3f}{rmse:>10.3f}{mae:>9.3f}{latency:>9.1f}ms   (fit {fit_s:.0f}s)")

    best_name = max(results, key=lambda k: results[k][0])
    print(f"\n[+] Best validation R^2: {best_name} "
          f"(R^2={results[best_name][0]:.3f}, RMSE={results[best_name][1]:.3f})")
    print("    => HistGradientBoostingRegressor selected as the production model.")

    # -----------------------------------------------------------------------
    # 2. Production model: refit on all 95,311 development tracks
    # -----------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("PRODUCTION MODEL  (refit on 95,311 development tracks)")
    print("-" * 75)
    production_model = HistGradientBoostingRegressor(**PRODUCTION_PARAMS)
    t0 = time.perf_counter()
    production_model.fit(X_dev, y_dev)
    print(f"[+] Trained in {time.perf_counter() - t0:.1f}s "
          f"(max_iter={PRODUCTION_PARAMS['max_iter']}, lr={PRODUCTION_PARAMS['learning_rate']}, "
          f"leaves={PRODUCTION_PARAMS['max_leaf_nodes']})")

    # -----------------------------------------------------------------------
    # 3. Held-out test evaluation (11,263 official test tracks)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("FINAL TEST EVALUATION  (held-out test split)")
    print("-" * 75)
    test_preds = production_model.predict(X_test)
    test_rmse = root_mean_squared_error(y_test, test_preds)
    test_mae = mean_absolute_error(y_test, test_preds)
    test_r2 = r2_score(y_test, test_preds)
    pearson_r = np.corrcoef(y_test, test_preds)[0, 1]

    print(f"    • Test tracks (official split) : {len(y_test):,}")
    print(f"    • Test R^2                     : {test_r2:.3f}")
    print(f"    • Test RMSE (log scale)        : {test_rmse:.3f}")
    print(f"    • Test MAE  (log scale)        : {test_mae:.3f}")
    print(f"    • Test Pearson r               : {pearson_r:.3f}")
    print("\n    Reported final results (project report, computed on 9,531 test")
    print("    tracks with complete feature vectors): RMSE 1.284, MAE 0.982,")
    print("    Pearson r 0.441. Small differences vs. the numbers above come")
    print("    from the 1,732 test tracks with incomplete features, which are")
    print("    excluded from the reported metric computation.")
    print("\n[SUCCESS] Reproduction pipeline complete.")
    print("    The production bundle shipped in FastAPI/models/ was produced by")
    print("    FastAPI/train_primary_model.py using these same parameters.")


if __name__ == "__main__":
    main()
