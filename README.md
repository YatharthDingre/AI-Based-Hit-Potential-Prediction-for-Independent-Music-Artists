# AIAD Final Submission — Listen-Potential Prediction

This repository contains the project code for predicting historical FMA listen counts from audio features, plus a three-script reproduction workflow. The raw and processed datasets are hosted on Google Drive; they are not stored in this GitHub repository.

## Dataset links

- **Raw dataset:** [Open the raw dataset folder](https://drive.google.com/drive/folders/1zPFRPNAcDasc8DlxBCGPeqYVZXrDbRDv?usp=sharing)
- **Processed dataset:** [Open the processed dataset folder](https://drive.google.com/drive/folders/1CF0vpNWjma2wfTccbNfLJLtUlktH5l9d?usp=sharing)

The Drive dataset documentation describes the FMA source, folder layout, split counts, preprocessing, and provenance. Check that both Drive links open for your intended reviewer.

## Repository layout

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
