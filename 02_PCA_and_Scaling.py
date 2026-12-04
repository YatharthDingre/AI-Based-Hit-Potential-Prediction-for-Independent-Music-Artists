"""
============================================================================
02 — PCA (EXPLORATION) AND SCALING
Project: Acoustic Listen Potential Prediction (FMA Dataset, 106,574 tracks)
============================================================================

Step 2 of the 3-file reproduction pipeline:
    01_EDA_and_Preprocessing.py  ->  02_PCA_and_Scaling.py  ->  03_Model_Evaluation_and_Comparison.py

What this script does
---------------------
PART A — PCA exploration (NOT used in the production model):
    PCA is included here as an optional, clearly labelled dimensionality-
    reduction exploration for reproducibility. The project records do not
    establish PCA as part of the final selected pipeline. The production
    pipeline does NOT use PCA: the final model is a tree ensemble
    (HistGradientBoostingRegressor), which is insensitive to feature scale
    and does not need orthogonal components. The dimensionality decision
    actually taken was column pruning (518 -> 410, step 01).

PART B — Scaling (production path, identical to FastAPI/train_primary_model.py):
    1. Winsorization of the 62 kurtosis features:
       clip to [Q1 - 3*IQR, Q3 + 3*IQR], bounds fitted on the development
       split only (training + validation = 95,311 tracks).
    2. RobustScaler(quantile_range=(25, 75)) fitted on the development
       split only (median-centred, IQR-scaled).
    3. Both transforms are applied to train / validation / test using the
       development-fitted parameters — zero leakage into the held-out test
       set (11,263 tracks).

Expected input (produced by step 01):
    <IN_DIR>/primary_stage2_final_matrices.npz

Expected output:
    <OUT_DIR>/scaled_matrices.npz   (X_train, X_val, X_test, X_dev, y_*, feature_columns)

Run:
    python 02_PCA_and_Scaling.py
============================================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

# ---------------------------------------------------------------------------
# Configuration — adjust to your folder layout
# ---------------------------------------------------------------------------
IN_DIR = Path("../processed/prep")
OUT_DIR = Path("../processed/prep")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = IN_DIR / "primary_stage2_final_matrices.npz"
OUT_FILE = OUT_DIR / "scaled_matrices.npz"

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Production preprocessor — copied verbatim from FastAPI/train_primary_model.py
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


# ---------------------------------------------------------------------------
# PART A — PCA exploration (not part of the production pipeline)
# ---------------------------------------------------------------------------
def pca_exploration(X_dev: np.ndarray) -> None:
    print("\n" + "=" * 75)
    print("PART A: PCA EXPLORATION  (exploratory only — NOT used in production)")
    print("=" * 75)
    print("The production model is a tree ensemble and does not use PCA.")
    print("This optional section lets a reproducer inspect variance structure")
    print("of the 410 features; it is not a reported experiment or final step.")

    # Fit on a development subsample for speed; full-data PCA is equivalent
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_dev), size=min(20_000, len(X_dev)), replace=False)

    pca = PCA(n_components=50, random_state=RANDOM_STATE)
    pca.fit(X_dev[idx])

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    for k in (5, 10, 20, 50):
        print(f"    • top {k:>2} components explain {cum_var[k - 1] * 100:5.1f}% of variance")

    print("\n    Interpret these explained-variance values as optional diagnostics;")
    print("    they are not results reported in the final project. The actual")
    print("    production strategy is 518 -> 410 column pruning plus RobustScaler.")


# ---------------------------------------------------------------------------
# PART B — Scaling (production path)
# ---------------------------------------------------------------------------
def main():
    print("=" * 75)
    print("STEP 02: PCA (EXPLORATION) AND SCALING")
    print("=" * 75)

    data = np.load(MATRIX_FILE, allow_pickle=True)
    X = data["X"]
    feature_columns = list(data["feature_columns"])
    splits = data["splits"]
    listens = data["listens"]
    print(f"[+] Loaded modelling matrix: {X.shape[0]:,} rows x {X.shape[1]} features")

    features_df = pd.DataFrame(X, columns=feature_columns)
    y_log = np.log1p(listens)  # modelling target: ln(1 + listens)

    train_mask = splits == "training"      # 84,353 tracks
    val_mask = splits == "validation"      # 10,958 tracks
    test_mask = splits == "test"           # 11,263 tracks
    dev_mask = train_mask | val_mask       # 95,311 development tracks

    kurtosis_cols = [c for c in feature_columns if "kurtosis" in c]
    print(f"[*] Authoritative features: {len(feature_columns)} "
          f"(including {len(kurtosis_cols)} kurtosis columns)")

    # ---- PART A: PCA exploration on the development split -----------------
    pca_exploration(X[dev_mask])

    # ---- PART B: leak-free winsorization + RobustScaler -------------------
    print("\n" + "=" * 75)
    print("PART B: SCALING (production path)")
    print("=" * 75)
    preprocessor = LeakFreeAudioPreprocessor(feature_columns, kurtosis_cols)
    preprocessor.fit(features_df.loc[dev_mask])

    X_train = preprocessor.transform(features_df.loc[train_mask])
    X_val = preprocessor.transform(features_df.loc[val_mask])
    X_dev = preprocessor.transform(features_df.loc[dev_mask])
    X_test = preprocessor.transform(features_df.loc[test_mask])

    print(f"    • X_train: {X_train.shape}   X_val: {X_val.shape}")
    print(f"    • X_dev:   {X_dev.shape}   X_test: {X_test.shape}")
    print("    • Scaler and clip bounds were fitted on the development split only.")

    np.savez_compressed(
        OUT_FILE,
        X_train=X_train, X_val=X_val, X_dev=X_dev, X_test=X_test,
        y_train=y_log[train_mask], y_val=y_log[val_mask],
        y_dev=y_log[dev_mask], y_test=y_log[test_mask],
        feature_columns=np.array(feature_columns),
    )
    print(f"[SUCCESS] Saved {OUT_FILE} ({OUT_FILE.stat().st_size / (1024 * 1024):.1f} MB)")

    print("\nNext step: python 03_Model_Evaluation_and_Comparison.py")


if __name__ == "__main__":
    main()
