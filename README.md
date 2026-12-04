# AIAD Final Submission — Codes

**Project:** Listen-Potential prediction from FMA audio features. This folder contains the deployed application, the training/evaluation code, and a three-file research reproduction workflow. Read the limitations below before claiming a clean-room rerun: the scripts are syntax-checked but have not yet been run end-to-end against the Drive dataset.

## Code layout

- `01_EDA_and_Preprocessing.py` — EDA, target inspection, 518→410 feature selection, and matrix creation.
- `02_PCA_and_Scaling.py` — optional PCA diagnostic (PCA is **not** part of the selected production model), then development-only kurtosis clipping and `RobustScaler(25,75)` transformation.
- `03_Model_Evaluation_and_Comparison.py` — candidate regressors, validation comparison, HistGradientBoosting fit on development data, and held-out test evaluation.
- `FastAPI/train_primary_model.py` — final production-model training and joblib-bundle export. This is the production trainer corresponding to the model shipped in `FastAPI/models/`; it is separate from the three research/reproduction steps above.
- `FastAPI/` — deployed inference engine (port 8000): frozen 410-feature HistGradientBoosting bundle, pinned Python 3.6 FMA extractor, SHAP explanations, and experimental chunk analysis. The chunk-window values inherit whole-track listens as labels (weak supervision), so they are relative proxies, not independently measured per-segment predictions. See `FastAPI/README.md`.
- `Django/` — catalogue web app (port 8001): upload → analyze → persist, REST endpoints, templates and static assets.
- `Airflow/` — reference DAG and Docker Compose; schedule disabled by design. Compose contains stock local-development defaults, not project credentials.
- `DemoEvi/` — Evidently drift-report generation script.
- `MLops.py/` — MLflow benchmark logger and DVC tutorial demo.

## Reproduction pipeline and data

Dataset provenance, licensing, archive checksums, and the raw/processed folder map are in `DATASET_README.md` in the parent **Final Submission** folder. The inputs described there are:

- `raw/fma_metadata/tracks.csv` — metadata, official split and listen-count target.
- `processed/features.csv.zip` — precomputed 518-feature table.
- `processed/primary_stage2_final_feature_columns.json` — frozen 410-column list.
- `processed/primary_stage2_final_matrices.npz` — prepared matrix artifact for the selected modelling features.
- `processed/final_dataset_preparation_manifest.json` — split/preprocessing provenance.

The three scripts form the intended sequence:

```text
01_EDA_and_Preprocessing.py
        ↓ primary_stage2_final_matrices.npz + feature-column list
02_PCA_and_Scaling.py
        ↓ scaled_matrices.npz
03_Model_Evaluation_and_Comparison.py
        ↓ validation comparison + held-out test metrics
```

Before running, place the scripts in a code directory alongside (or configure their `DATA_DIR`, `IN_DIR`, and `OUT_DIR` values to point to) the extracted dataset folders. Install Python 3.10+ with `numpy`, `pandas`, and `scikit-learn`; install `xgboost` to include the XGBoost candidate. Run in order:

```bash
python 01_EDA_and_Preprocessing.py
python 02_PCA_and_Scaling.py
python 03_Model_Evaluation_and_Comparison.py
```

**Reproducibility status:** the scripts are present and syntax-checked, but have not been validated end-to-end against the uploaded Drive data. In particular, confirm the metadata/feature row-key alignment and adjust the input paths to the extracted `raw/` and `processed/` layout before treating their output as an exact reproduction. `02` uses PCA only as an optional diagnostic; it does not reproduce a reported PCA experiment. The production pipeline documented in the project is feature pruning (518→410), winsorization of 62 kurtosis features, and RobustScaler fitted on training+validation only. Do not present candidate metrics from generic estimator defaults as exact replicas of the MLflow results.

### Final production model training

`FastAPI/train_primary_model.py` is the final production-model training/export script. It expects aligned feature and metadata DataFrames to be supplied to `train_and_export_pipeline(...)`; its `__main__` block is intentionally a usage note, not a dataset loader. The trained bundle is exported to `models/final_primary_stage2_model_bundle.joblib`. The deployed inference API loads the frozen bundle; it does not train on startup.

## Application setup and run

Use the environment/dependency files located in each application folder. The audio extractor is isolated in a legacy Python 3.6 environment (librosa 0.5.0 and associated pins); the API and chunk worker have separate environments. See `FastAPI/README.md` for the exact health contract and environment caveats.

```bash
# From FastAPI/
python -m uvicorn main:app --host 0.0.0.0 --port 8000

# From Django/ (separate terminal)
python manage.py migrate
python manage.py runserver 0.0.0.0:8001
```

Check API readiness at `http://127.0.0.1:8000/health`; use the Django interface at `http://127.0.0.1:8001`.

## Faculty submission checklist (based on the supplied rubric image)

| Rubric item | Status / evidence |
|---|---|
| GitHub repository link | **Pending** — user plans to upload after this step. |
| Modular, readable, documented code | **Present in structure and READMEs**; end-to-end reproducibility still requires validation. |
| Clear README run instructions | **Present** — this file documents the three scripts and application startup. |
| No hard-coded paths or credentials | **Credentials:** no project secrets found in Airflow compose. **Paths:** scripts use configurable relative `Path` settings; verify no local absolute paths are added when preparing GitHub. |
| Final dataset(s) used for modelling | **Present in Drive** under `Final Submission/processed/` (see `DATASET_README.md`). |
| Raw and processed datasets clearly separated | **Present in Drive** as `raw/` and `processed/`. |
| Sources and preprocessing documented | **Present** in `DATASET_README.md` (FMA/ISMIR citations, feature pruning, split counts, scaler and leakage scope). |

## Reported experiment facts and cautions

- Official FMA split: 84,353 train / 10,958 validation / 11,263 test; 95,311 development tracks (train+validation).
- Target: `log1p(listens)`; 518 input statistics pruned to 410 frozen features; 62 kurtosis columns clipped using development-only bounds; `RobustScaler(25,75)` fitted on development data only.
- Selected model: HistGradientBoostingRegressor. The benchmark table is logged in `MLops.py/mlflow_benchmark.py`; reported test figures in the project record are RMSE 1.284, MAE 0.982, Pearson r 0.441 on 9,531 complete-feature test records. The three-file scripts must be run and compared before claiming exact numerical reproduction.
- The model estimates historical FMA listen counts on a log scale; it does not measure actual future engagement.

## Dataset links

- **Raw dataset:** [Open raw dataset folder](https://drive.google.com/drive/folders/1zPFRPNAcDasc8DlxBCGPeqYVZXrDbRDv?usp=sharing)
- **Processed dataset:** [Open processed dataset folder](https://drive.google.com/drive/folders/1CF0vpNWjma2wfTccbNfLJLtUlktH5l9d?usp=sharing))
