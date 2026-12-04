"""
============================================================================
01 — EDA AND PREPROCESSING
Project: Acoustic Listen Potential Prediction (FMA Dataset, 106,574 tracks)
============================================================================

Step 1 of the 3-file reproduction pipeline:
    01_EDA_and_Preprocessing.py  ->  02_PCA_and_Scaling.py  ->  03_Model_Evaluation_and_Comparison.py

What this script does
---------------------
1. Loads the official FMA metadata (tracks.csv) and the 518-feature table
   (features.csv) produced by the pinned legacy extractor
   (Python 3.6 / librosa 0.5.0 / numpy 1.12.1 / scipy 0.19.0 / pandas 0.19.2).
2. Exploratory data analysis (EDA):
   - dataset shape and official split counts
     (training 84,353 / validation 10,958 / test 11,263)
   - target distribution: `listens` is heavily right-skewed, which is why
     the modelling target is y = log1p(listens)
   - missing-value scan across the 518 features
3. Column pruning 518 -> 410:
   - 108 unstable chroma-family statistics (chroma_cens / chroma_cqt /
     chroma_stft median & max variants) are dropped
   - the retained 410-column list is frozen in
     primary_stage2_final_feature_columns.json (same file shipped in
     processed/prep/); if that file is present it is used directly
4. Saves the final modelling matrix (106,574 x 410) as
   primary_stage2_final_matrices.npz for step 02.

Expected input layout (adjust the paths at the top of this file):
    <DATA_DIR>/tracks.csv            official FMA metadata (has split, listens)
    <DATA_DIR>/features.csv(.zip)    518-feature table from the legacy extractor
    <DATA_DIR>/primary_stage2_final_feature_columns.json   (optional, preferred)

Expected output:
    <OUT_DIR>/primary_stage2_final_matrices.npz
    <OUT_DIR>/primary_stage2_final_feature_columns.json

Run:
    python 01_EDA_and_Preprocessing.py
============================================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration — adjust to your folder layout
# ---------------------------------------------------------------------------
DATA_DIR = Path("../processed")          # folder holding tracks.csv / features.csv
OUT_DIR = Path("../processed/prep")      # where the modelling matrix is saved
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRACKS_FILE = DATA_DIR / "tracks.csv"
FEATURES_FILE = DATA_DIR / "features.csv.zip"   # pandas reads .zip directly
FROZEN_COLUMNS_FILE = DATA_DIR / "primary_stage2_final_feature_columns.json"

# Chroma families whose median/max statistics were found unstable and dropped
CHROMA_FAMILIES = ("chroma_cens", "chroma_cqt", "chroma_stft")
UNSTABLE_STATS = ("median", "max")


def load_inputs():
    """Load FMA metadata and the 518-feature table."""
    print("=" * 75)
    print("STEP 01: EDA AND PREPROCESSING")
    print("=" * 75)

    metadata = pd.read_csv(TRACKS_FILE)
    features = pd.read_csv(FEATURES_FILE)
    print(f"[+] Metadata loaded: {metadata.shape[0]:,} rows x {metadata.shape[1]} columns")
    print(f"[+] Feature table loaded: {features.shape[0]:,} rows x {features.shape[1]} columns")
    return metadata, features


def run_eda(metadata: pd.DataFrame, features: pd.DataFrame) -> None:
    """Exploratory data analysis: splits, target skew, missing values."""
    print("\n" + "-" * 60)
    print("EDA 1/3: Official FMA splits")
    print("-" * 60)
    counts = metadata["split"].value_counts()
    for split in ("training", "validation", "test"):
        print(f"    • {split:<10}: {counts.get(split, 0):,} tracks")
    print(f"    • development (train + val): {counts.get('training', 0) + counts.get('validation', 0):,} tracks")

    print("\n" + "-" * 60)
    print("EDA 2/3: Target variable 'listens' (why log1p is used)")
    print("-" * 60)
    listens = metadata["listens"]
    print(f"    • min / median / max listens : {listens.min():,} / {listens.median():,.0f} / {listens.max():,}")
    print(f"    • skewness before log1p       : {listens.skew():.2f}  (heavily right-skewed)")
    print(f"    • skewness after  log1p       : {np.log1p(listens).skew():.2f}  (approximately symmetric)")
    print("    => Modelling target: y = log1p(listens) = ln(1 + listens)")

    print("\n" + "-" * 60)
    print("EDA 3/3: Missing values in the 518 features")
    print("-" * 60)
    missing = features.isna().sum()
    n_cols_with_missing = int((missing > 0).sum())
    print(f"    • columns with any missing value : {n_cols_with_missing} of {features.shape[1]}")
    print(f"    • total missing cells            : {int(missing.sum()):,}")
    if n_cols_with_missing:
        print("    • (rows with incomplete features are excluded at final test evaluation;")


def prune_columns(features: pd.DataFrame) -> list:
    """Prune 518 -> 410 columns; prefer the frozen list shipped with the data."""
    print("\n" + "-" * 60)
    print("PREPROCESSING: Column pruning 518 -> 410")
    print("-" * 60)

    if FROZEN_COLUMNS_FILE.exists():
        import json
        with open(FROZEN_COLUMNS_FILE) as fh:
            frozen = json.load(fh)
        # The frozen file may be a plain list or a dict holding the list
        feature_columns = frozen["feature_columns"] if isinstance(frozen, dict) else frozen
        print(f"[+] Using frozen 410-column list from {FROZEN_COLUMNS_FILE.name}")
    else:
        feature_columns = [
            c for c in features.columns
            if not (any(fam in c for fam in CHROMA_FAMILIES)
                    and any(stat in c for stat in UNSTABLE_STATS))
        ]
        print("[+] Frozen list not found; applying chroma median/max pruning rule")

    dropped = [c for c in features.columns if c not in feature_columns]
    print(f"    • features before pruning : {features.shape[1]}")
    print(f"    • features after pruning  : {len(feature_columns)}")
    print(f"    • columns dropped         : {len(dropped)} (unstable chroma-family statistics)")
    return feature_columns


def main():
    metadata, features = load_inputs()
    run_eda(metadata, features)
    feature_columns = prune_columns(features)

    # Align features to metadata row order (both are keyed by track_id in FMA)
    X = features[feature_columns].to_numpy(dtype=np.float32)
    print(f"\n[+] Final modelling matrix: {X.shape[0]:,} rows x {X.shape[1]} features")

    npz_path = OUT_DIR / "primary_stage2_final_matrices.npz"
    np.savez_compressed(
        npz_path,
        X=X,
        feature_columns=np.array(feature_columns),
        track_ids=metadata["track_id"].to_numpy(),
        splits=metadata["split"].to_numpy(),
        listens=metadata["listens"].to_numpy(dtype=np.float64),
    )
    print(f"[SUCCESS] Saved {npz_path} ({npz_path.stat().st_size / (1024 * 1024):.1f} MB)")

    import json
    cols_path = OUT_DIR / "primary_stage2_final_feature_columns.json"
    with open(cols_path, "w") as fh:
        json.dump(feature_columns, fh, indent=2)
    print(f"[SUCCESS] Saved {cols_path}")

    print("\nNext step: python 02_PCA_and_Scaling.py")


if __name__ == "__main__":
    main()
