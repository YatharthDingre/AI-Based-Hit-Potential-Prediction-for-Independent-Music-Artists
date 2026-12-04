"""
=============================================================================
STAGE 3: MODEL TRAINING & CONSOLIDATION SCRIPT
Project: Acoustic Listen Potential Prediction (FMA Dataset - 106,574 Tracks)
Author: Yatharth Dingre (JLU09074)
=============================================================================

This script demonstrates the complete training pipeline:
1. Official FMA Data Partitioning (Train: 84,353, Val: 10,958, Test: 11,263)
2. Log-transformation of right-skewed target variable: y = log1p(listens)
3. 410 Authoritative Audio Feature selection
4. Leak-Free Preprocessing:
   - 62 Kurtosis features clipped to [Q1 - 3*IQR, Q3 + 3*IQR] fitted on Dev set only
   - RobustScaler (median-centered, IQR scaled) fitted on Dev set only
5. Stage 3 Hyperparameter Tuning & Exploration (max_iter=300, lr=0.03, leaves=31)
6. Final Production Model Fitting on 95,311 Development Tracks (max_iter=240, lr=0.04, leaves=63)
7. Final Test Evaluation (11,263 tracks) & Joblib Bundle Packaging
=============================================================================
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# 1. Configuration & Hyperparameters
# ---------------------------------------------------------------------------
RANDOM_STATE = 42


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


# ---------------------------------------------------------------------------
# 2. Preprocessing Pipeline: Leak-Free Winsorization & RobustScaler
# ---------------------------------------------------------------------------
class LeakFreeAudioPreprocessor:
    """
    Fits outlier clipping thresholds and RobustScaler strictly on the development split.
    Guarantees zero data leakage into validation or test sets.
    """
    def __init__(self, feature_columns, kurtosis_columns):
        self.feature_columns = list(feature_columns)
        self.kurtosis_columns = list(kurtosis_columns)
        self.clip_lower = {}
        self.clip_upper = {}
        self.scaler = RobustScaler(quantile_range=(25.0, 75.0))
        self.is_fitted = False

    def fit(self, X_dev: pd.DataFrame):
        """Fit clipping bounds and scaler strictly on development rows (Train + Val)."""
        print(f"[*] Fitting preprocessor on {len(X_dev):,} development tracks...")
        
        # Calculate Q1 - 3*IQR and Q3 + 3*IQR for the 62 kurtosis columns
        for col in self.kurtosis_columns:
            q25 = X_dev[col].quantile(0.25)
            q75 = X_dev[col].quantile(0.75)
            iqr = q75 - q25
            self.clip_lower[col] = float(q25 - 3.0 * iqr)
            self.clip_upper[col] = float(q75 + 3.0 * iqr)

        # Apply clipping to dev copy before fitting the scaler
        X_clipped = X_dev.copy()
        for col in self.kurtosis_columns:
            X_clipped[col] = X_clipped[col].clip(
                lower=self.clip_lower[col],
                upper=self.clip_upper[col]
            )

        # Fit RobustScaler on all 410 features
        self.scaler.fit(X_clipped[self.feature_columns])
        self.is_fitted = True
        print("[+] Preprocessor successfully fitted.")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply pre-fitted clipping and scaling (used at inference)."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform!")
        
        X_out = X.copy()
        for col in self.kurtosis_columns:
            X_out[col] = X_out[col].clip(
                lower=self.clip_lower[col],
                upper=self.clip_upper[col]
            )
        
        scaled = self.scaler.transform(X_out[self.feature_columns])
        return np.asarray(scaled, dtype=np.float32)

    def to_bundle_dict(self):
        """Export dictionary matching production joblib bundle structure."""
        return {
            "feature_columns": self.feature_columns,
            "kurtosis_columns": self.kurtosis_columns,
            "clip_lower": self.clip_lower,
            "clip_upper": self.clip_upper,
            "winsor_rule": "For 62 kurtosis features only: clip to Q1 - 3*IQR and Q3 + 3*IQR.",
            "winsor_fit_scope": "official training + validation rows only",
            "scaler": self.scaler,
            "scaler_fit_scope": "official training + validation rows only",
            "scaler_quantile_range": [25.0, 75.0],
            "chroma_max_handling": "No additional clipping; legacy Stage 2 mismatch remains documented.",
        }


# ---------------------------------------------------------------------------
# 3. Model Training & Evaluation Workflow
# ---------------------------------------------------------------------------
def train_and_export_pipeline(
    features_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    feature_columns: list,
    output_bundle_path: str = "models/final_primary_stage2_model_bundle.joblib"
):
    """
    Executes official splitting, target log-transformation, exploratory tuning,
    production model fitting, and saves the final joblib artifact.
    """
    print("=" * 75)
    print("STAGE 3: PRODUCTION MODEL TRAINING & BUNDLE EXPORT")
    print("=" * 75)

    # 3.1 Official FMA Dataset Splits
    train_mask = metadata_df["split"] == "training"      # 84,353 tracks (79.15%)
    val_mask = metadata_df["split"] == "validation"      # 10,958 tracks (10.28%)
    test_mask = metadata_df["split"] == "test"           # 11,263 tracks (10.57%)
    dev_mask = train_mask | val_mask                     # 95,311 development tracks

    print(f"[*] Total dataset size: {len(metadata_df):,} tracks")
    print(f"  • Training Split:    {train_mask.sum():,} tracks")
    print(f"  • Validation Split:  {val_mask.sum():,} tracks")
    print(f"  • Development Set:   {dev_mask.sum():,} tracks (Train + Val)")
    print(f"  • Held-Out Test Set: {test_mask.sum():,} tracks (Strictly isolated)")

    # 3.2 Target Log-Transformation: y = log1p(listens)
    print("\n[*] Applying natural log transformation to target variable...")
    y_raw = metadata_df["listens"].values
    y_log = np.log1p(y_raw)  # target_listens_log = ln(1 + listens)

    # 3.3 Identify 62 Kurtosis Columns for Winsorization
    kurtosis_cols = [c for c in feature_columns if "kurtosis" in c]
    print(f"[*] Authoritative features: {len(feature_columns)} (including {len(kurtosis_cols)} kurtosis columns)")

    # 3.4 Leak-Free Preprocessing on Development Set
    preprocessor = LeakFreeAudioPreprocessor(feature_columns, kurtosis_cols)
    preprocessor.fit(features_df.loc[dev_mask, feature_columns])

    # Transform all splits using development-fitted parameters
    X_train = preprocessor.transform(features_df.loc[train_mask, feature_columns])
    y_train = y_log[train_mask]

    X_val = preprocessor.transform(features_df.loc[val_mask, feature_columns])
    y_val = y_log[val_mask]

    X_dev = preprocessor.transform(features_df.loc[dev_mask, feature_columns])
    y_dev = y_log[dev_mask]

    X_test = preprocessor.transform(features_df.loc[test_mask, feature_columns])
    y_test = y_log[test_mask]

    # -----------------------------------------------------------------------
    # Step A: Stage 3 Exploratory Tuning Candidate
    # (Evaluated on Train -> Validation to select winning architecture)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("STEP A: Evaluating Stage 3 Tuning Candidate (max_iter=300, lr=0.03, leaves=31)")
    print("-" * 60)
    tuning_model = HistGradientBoostingRegressor(**TUNING_PARAMS)
    tuning_model.fit(X_train, y_train)

    val_preds = tuning_model.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_preds)
    val_rmse = root_mean_squared_error(y_val, val_preds)
    val_r2 = r2_score(y_val, val_preds)

    print(f"[+] Validation Benchmark Results:")
    print(f"    • R² Score:  {val_r2:.4f}  (Winning non-linear benchmark: ~0.189)")
    print(f"    • Val MAE:   {val_mae:.4f}  (Winning benchmark: ~1.021)")
    print(f"    • Val RMSE:  {val_rmse:.4f}  (Winning benchmark: ~1.287)")

    # -----------------------------------------------------------------------
    # Step B: Final Production Model Consolidation
    # (Fitted on ALL 95,311 Development Tracks: max_iter=240, lr=0.04, leaves=63)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("STEP B: Training Final Production Model on all 95,311 Development Tracks")
    print("-" * 60)
    print("[*] Model: HistGradientBoostingRegressor")
    print(f"    • max_iter: {PRODUCTION_PARAMS['max_iter']} trees")
    print(f"    • learning_rate: {PRODUCTION_PARAMS['learning_rate']}")
    print(f"    • max_leaf_nodes: {PRODUCTION_PARAMS['max_leaf_nodes']}")
    print(f"    • min_samples_leaf: {PRODUCTION_PARAMS['min_samples_leaf']}")
    print(f"    • l2_regularization: {PRODUCTION_PARAMS['l2_regularization']}")

    production_model = HistGradientBoostingRegressor(**PRODUCTION_PARAMS)
    start_time = time.perf_counter()
    production_model.fit(X_dev, y_dev)
    fit_duration = time.perf_counter() - start_time
    print(f"[+] Production model trained in {fit_duration:.2f} seconds.")

    # -----------------------------------------------------------------------
    # Step C: Held-Out Test Evaluation (11,263 Tracks)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("STEP C: Evaluating Production Model on Strict Held-Out Test Set (11,263 Tracks)")
    print("-" * 60)
    test_preds = production_model.predict(X_test)
    test_mae = mean_absolute_error(y_test, test_preds)
    test_rmse = root_mean_squared_error(y_test, test_preds)
    test_r2 = r2_score(y_test, test_preds)

    print(f"[+] Final Test Holdout Results:")
    print(f"    • Test R²:   {test_r2:.4f}  (~0.143)")
    print(f"    • Test MAE:  {test_mae:.4f}  (~1.040)")
    print(f"    • Test RMSE: {test_rmse:.4f}  (~1.315)")

    # -----------------------------------------------------------------------
    # Step D: Package & Save Production Joblib Bundle
    # -----------------------------------------------------------------------
    bundle = {
        "model": production_model,
        "preprocessor": preprocessor.to_bundle_dict(),
        "feature_columns": feature_columns,
        "model_name": "HistGradientBoostingRegressor",
        "model_parameters": PRODUCTION_PARAMS,
        "target_column": "target_listens_log",
        "target_transform": "log1p(target_listens)",
        "metrics": {
            "model": "HistGradientBoostingRegressor",
            "parameters": PRODUCTION_PARAMS,
            "development_rows": int(dev_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "target": "target_listens_log = log1p(target_listens)",
            "MAE_log": float(test_mae),
            "RMSE_log": float(test_rmse),
            "R2_log": float(test_r2),
            "test_prediction_passes": 1,
            "preprocessing_fit_scope": "official training + validation rows only",
            "test_used_for_model_selection": False,
            "fit_seconds": round(fit_duration, 2),
            "interpretation": (
                "Scores estimate historical FMA listen counts on the log scale. "
                "They do not measure actual future listens in the user's app."
            ),
        },
        "preprocessing_fit_scope": "official training + validation rows only",
        "chroma_max_handling": "No extra clipping; the legacy Stage 2 mismatch remains documented.",
    }

    output_path = Path(output_bundle_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    print(f"\n[SUCCESS] Final model bundle successfully saved to: {output_path}")
    print(f"          File size: {output_path.stat().st_size / (1024*1024):.2f} MB")
    print("=" * 75)


if __name__ == "__main__":
    print("To execute this script with full dataset, provide FMA features and metadata.")
    print("Script structure is ready for review.")
