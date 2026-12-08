# Explainable Audio-Based Machine Learning for Estimating Music Listen Counts

**Course:** AI Application Development  
**Author:** Yatharth Dingre · JLU09074  
**Project focus:** Estimating historical Free Music Archive (FMA) listen counts from audio features

> This project estimates historical listen-count patterns from audio. It does **not** predict future listens, musical quality, or commercial success.

## Project overview

Independent artists often have limited information about how their music may be received. This project investigates a narrower, measurable question: **Can audio features provide a useful estimate of a track’s historical listen count?**

An audio upload is transformed into acoustic features and passed to a regression model trained on `ln(1 + listens)`. The application returns an estimated count and catalogue tier, with SHAP-based feature explanations. These are descriptive model explanations, not advice about how to make music.

## Contents

- [Problem and scope](#problem-and-scope)
- [Dataset](#dataset)
- [Preprocessing and features](#preprocessing-and-features)
- [Model development](#model-development)
- [Evaluation](#evaluation)
- [Application architecture](#application-architecture)
- [Repository structure](#repository-structure)
- [Data access](#data-access)
- [Reproduction status and setup](#reproduction-status-and-setup)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [References](#references)

## Problem and scope

The project uses audio characteristics to estimate a historical FMA listen-count target. It is intended as an educational prototype and broad screening aid—not as an assessment of artistic merit, a guarantee of future performance, or a decision tool for contracts, licensing, or royalties.

**Target:** `ln(1 + listens)`  
**User-facing interpretation:** an estimated historical listen-count level, presented with a catalogue tier and explanatory feature drivers.

## Dataset

The project uses the **Free Music Archive (FMA)** collection, a public music dataset. The working project data contains **106,574 tracks** and an official split of **84,353 training**, **10,958 validation**, and **11,263 test** tracks.

| Dataset detail | Project value |
|---|---:|
| Tracks | 106,574 |
| Extracted audio measurements | 518 |
| Retained model features | 410 |
| Training split | 84,353 |
| Validation split | 10,958 |
| Official test split | 11,263 |
| Held-out test rows with complete features | 9,531 |

The final held-out metrics are reported on the **9,531 complete-feature test tracks**. The remaining **1,732** official test tracks were omitted from that evaluation because their required features were missing. This is a subset of the official test split, not the entire 11,263-track test set.

## Preprocessing and features

The audio-processing workflow extracts 518 measurements and retains 410 features in the model’s saved feature order. Examples include:

- **Timbre:** MFCC summaries
- **Spectral shape and brightness:** spectral centroid, bandwidth, rolloff
- **Harmony:** chroma and tonnetz
- **Rhythm and energy:** tempo, RMS energy, zero-crossing rate

Extreme values were clipped in 62 kurtosis features, and the retained features were scaled using `RobustScaler`. The clipping limits and scaler were fitted using training and validation data; the held-out test data was kept separate for final evaluation.

## Model development

Eight candidate models were compared using validation RMSE on the `ln(1 + listens)` scale. **HistGradientBoosting** was selected, with a validation RMSE of **1.287** and validation R² of **0.189**.

The production bundle keeps the model, scaler, clipping bounds, and feature order together. SHAP explanations are used to describe which feature patterns contribute to a score; they should not be interpreted causally or as instructions to artists.

## Evaluation

The selected model was evaluated once on the held-out complete-feature subset of **9,531 tracks**.

| Measure | Held-out result | Scale / interpretation |
|---|---:|---|
| Pearson correlation | 0.441 | Correlation between predicted and actual log counts |
| RMSE | 1.284 | `ln(1 + listens)` scale |
| MAE | 0.982 | `ln(1 + listens)` scale |
| `exp(MAE)` | ≈ 2.7× | Average multiplicative-error interpretation; not a bound |

Baseline Pearson correlations reported for comparison were **0.312** for linear regression and **0.398** for random forest. These results indicate a real but modest audio-only signal; they do not establish future-listen forecasting ability.

## Application architecture

The demonstrated application separates the web portal from the inference service:

```text
Audio upload
    ↓
Django portal (port 8001)
    ↓
FastAPI inference service (port 8000)
    ↓
Audio feature extraction → preprocessing → frozen model bundle
    ↓
Estimated historical listen count + tier + SHAP explanation
```

Supporting tools documented in the project include MLflow for experiment tracking, DVC for data versioning, Airflow as a reference pipeline, and an Evidently-style drift check. Drift monitoring is implemented and wired with sample data; **no measured production drift is claimed**. Airflow is a reference implementation, not an always-on scheduled job.

## Repository structure

```text
README.md
01_EDA_and_Preprocessing.py
02_PCA_and_Scaling.py
03_Model_Evaluation_and_Comparison.py
04_Final codes/
├── FastAPI/
├── Django/
├── Airflow/
├── DemoEvi/
└── MLops.py/
```

The raw and processed datasets are kept outside GitHub and linked from Google Drive, rather than committed to the code repository.

## Data access

- **Raw dataset folder:** [Open on Google Drive](https://drive.google.com/drive/folders/1zPFRPNAcDasc8DlxBCGPeqYVZXrDbRDv?usp=sharing)
- **Processed dataset folder:** [Open on Google Drive](https://drive.google.com/drive/folders/1CF0vpNWjma2wfTccbNfLJLtUlktH5l9d?usp=sharing)

If a reviewer cannot access either folder, verify the sharing settings in Drive. Do not assume the links are publicly accessible until tested from a reviewer’s account.

## Reproduction status and setup

The repository includes three scripts intended to document the analysis, preprocessing, and model-comparison workflow. They have been **syntax-checked**, but the complete three-script workflow has **not been validated end-to-end**. Therefore, this README does not claim exact reproduction from a clean environment.

The deployed inference code uses a frozen model bundle and a separately isolated legacy audio-feature extraction environment. See the README files inside `04_Final codes/` for component-specific setup and commands. Confirm the paths and dependencies against the current repository before relying on a command sequence.

## Limitations and responsible use

- FMA listens describe historical platform activity, not intrinsic musical quality or future outcomes.
- Rock and electronic tracks are overrepresented in the working catalogue; results may not generalize equally across genres.
- Track age and exposure time affect accumulated listens.
- Audio-only features do not include promotion, audience size, release timing, or platform exposure.
- Test metrics cover 9,531 tracks with complete features, not every row in the official test split.
- The validation R² of 0.189 reflects modest predictive signal.
- SHAP explanations describe model associations, not causal effects.
- Do not use the estimate for licensing, royalties, contracts, or other high-stakes decisions.
- The former temporal chunk-analysis experiment is not part of the final system or evaluation.

## References

- Defferrard, M., et al. (2017). *FMA: A Dataset for Music Analysis.* International Society for Music Information Retrieval Conference (ISMIR).
- McFee, B., et al. (2015). *librosa: Audio and Music Signal Analysis in Python.* Proceedings of the 14th Python in Science Conference.
- scikit-learn documentation: https://scikit-learn.org/
- SHAP documentation: https://shap.readthedocs.io/
- MLflow documentation: https://mlflow.org/docs/latest/
- DVC documentation: https://dvc.org/doc
- Evidently documentation: https://docs.evidentlyai.com/
- Apache Airflow documentation: https://airflow.apache.org/docs/
- FastAPI documentation: https://fastapi.tiangolo.com/
- Django documentation: https://docs.djangoproject.com/

## Acknowledgement

AI tools were used for assistance with code scaffolding and drafting. The specific tools used should be named here to match the project’s formal academic acknowledgement. Project experiments, metrics, and design decisions should be described accurately and not attributed to AI tools.
