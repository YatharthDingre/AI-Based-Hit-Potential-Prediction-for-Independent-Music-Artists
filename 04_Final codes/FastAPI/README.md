# FastAPI Engine — routes & contract

**Routes:** `GET /health` · `POST /predict` · `POST /analyze-audio` (MP3/WAV ≤ 100 MB, 15-min extraction timeout; upload is file-based, the engine extracts features itself).

`/health` returns the full readiness contract:
`{"status":"ready","model_loaded":true,"extractor_available":true,"model":"HistGradientBoostingRegressor","model_features":410,"raw_extractor_features":518,"shap_explanations_available":true,"chunk_runtime_ready":true,"chunk_model_features":518,"combined_analysis_available":true,"chunk_runtime_detail":null}`

Any start-up validation failure — model env (Python 3.13, scikit-learn 1.6.1, joblib 1.6.0), 410 unique feature columns, scaler scope/clip settings, legacy pins (Python 3.6.0 / librosa 0.5.0 / FFmpeg 3.4.13), x86_64-under-Rosetta check — returns 503 with the named reason; nothing serves silently.

**Prediction path:** uploaded file → isolated Python 3.6 extractor (`audio_worker/FMA_Legacy_Feature_Extractor.py`) → 518 features → 410 kept in frozen order (`models/final_primary_stage2_feature_columns.json`) → HistGradientBoostingRegressor on ln(1 + listens) (`models/final_primary_stage2_model_bundle.joblib`) → TreeSHAP driver notes vs 6 fixed catalogue backgrounds (`artifacts/shap/`) — descriptive, never advice.

**Chunk layer (`chunk_worker/`, experimental, included as demonstrated):** separate Python 3.12 venv (`.venv-chunk`, `requirements-chunk.txt`) slices the track into consecutive 30-second windows, extracts 518 features per window through the same legacy extractor, scores each with `models/chunk_model_518_fma_medium_f9a9566e.pkl` and returns per-window estimates + peak window.
**Caveat, stated openly:** windows inherit the parent track's total listens as training labels (weak supervision), so window values are a relative proxy, not an independently validated per-segment measurement.

**Dependencies:** `requirements.txt` (3.13 app env) · `requirements-chunk.txt` (worker) · pinned legacy env — commands in the Codes root README.
