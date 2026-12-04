"""FastAPI inference service for the frozen Primary Stage 2 HGB model.

The modern API process loads the saved model bundle and preprocessing once.
For each upload it calls the separate, pinned Python 3.6 FMA extractor as a
subprocess; the legacy audio dependencies are never imported into this process.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import RobustScaler

from inference_utils import forward_worker_timings, timed_stage

from shap_explanations import EXPLANATION_UNAVAILABLE_MESSAGE, SHAPExplanationService


# ---------------------------------------------------------------------------
# Project paths and runtime settings. Environment variables can override paths.
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
AUDIO_WORKER_DIR = BASE_DIR / "audio_worker"
SHAP_ASSET_DIR = BASE_DIR / "artifacts" / "shap"

MODEL_BUNDLE_PATH = Path(
    os.environ.get(
        "PRIMARY_MODEL_BUNDLE",
        str(MODEL_DIR / "final_primary_stage2_model_bundle.joblib"),
    )
).expanduser()
FEATURE_COLUMNS_PATH = Path(
    os.environ.get(
        "PRIMARY_FEATURE_COLUMNS",
        str(MODEL_DIR / "final_primary_stage2_feature_columns.json"),
    )
).expanduser()
EXTRACTOR_PATH = Path(
    os.environ.get(
        "FMA_LEGACY_EXTRACTOR",
        str(AUDIO_WORKER_DIR / "FMA_Legacy_Feature_Extractor.py"),
    )
).expanduser()
LEGACY_PYTHON = Path(
    os.environ.get(
        "FMA_LEGACY_PYTHON",
        str(Path.home() / ".local/envs/fma-legacy/bin/python"),
    )
).expanduser()
FFMPEG_BIN_DIR = Path(
    os.environ.get(
        "FMA_FFMPEG_BIN",
        str(Path.home() / ".local/opt/fma-ffmpeg-3.4.13/bin"),
    )
).expanduser()
FFMPEG_PATH = FFMPEG_BIN_DIR / "ffmpeg"
CHUNK_MODEL_PATH = Path(
    os.environ.get(
        "CHUNK_MODEL_BUNDLE",
        str(MODEL_DIR / "chunk_model_518_fma_medium_f9a9566e.pkl"),
    )
).expanduser()
CHUNK_WORKER_PATH = Path(
    os.environ.get(
        "FMA_CHUNK_WORKER",
        str(BASE_DIR / "chunk_worker" / "chunk_inference_worker.py"),
    )
).expanduser()
CHUNK_PYTHON = Path(
    os.environ.get(
        "FMA_CHUNK_PYTHON",
        str(BASE_DIR / ".venv-chunk" / "bin" / "python"),
    )
).expanduser()
CHUNK_CHECK_TIMEOUT_SECONDS = 120
CHUNK_INFERENCE_TIMEOUT_SECONDS = 15 * 60
CHUNK_FFMPEG_CONFIG = os.environ.get("FMA_CHUNK_FFMPEG_BIN", "").strip()

EXPECTED_MODEL_PYTHON = ((3, 12), (3, 13))
EXPECTED_SKLEARN_VERSION = sklearn.__version__
EXPECTED_JOBLIB_VERSION = joblib.__version__
EXPECTED_LEGACY_VERSIONS = {
    "python": "3.6.0",
    "numpy": "1.12.1",
    "scipy": "0.19.0",
    "pandas": "0.19.2",
    "librosa": "0.5.0",
    "audioread": "2.1.4",
    "resampy": "0.1.5",
}
EXPECTED_RAW_FEATURES = 518
EXPECTED_MODEL_FEATURES = 410
EXPECTED_KURTOSIS_FEATURES = 62
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
EXTRACTION_TIMEOUT_SECONDS = 15 * 60
READ_CHUNK_BYTES = 1024 * 1024
SUPPORTED_SUFFIXES = {".mp3", ".wav"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("primary_music_api")
INFERENCE_LOCK = threading.Lock()


class FeatureExtractionTimeout(Exception):
    """Raised when the legacy extractor exceeds its configured time limit."""


class FeatureExtractionFailure(Exception):
    """Raised when the legacy extractor exits unsuccessfully or writes no CSV."""


class ChunkInferenceTimeout(Exception):
    """Raised when the separate chunk worker exceeds its time limit."""


class ChunkInferenceFailure(Exception):
    """Raised when the separate chunk worker cannot complete inference."""


class InvalidChunkAudio(Exception):
    """Raised when the chunk worker cannot decode or process the uploaded audio."""


def _legacy_environment() -> Dict[str, str]:
    """Build an environment that puts the pinned local FFmpeg first on PATH."""
    env = os.environ.copy()
    old_path = env.get("PATH", "")
    env["PATH"] = str(FFMPEG_BIN_DIR) + os.pathsep + old_path
    return env


def _verify_legacy_runtime() -> None:
    """Fail readiness if the isolated extractor or its pinned decoder is missing."""
    if not EXTRACTOR_PATH.is_file():
        raise FileNotFoundError("Legacy extractor not found: {}".format(EXTRACTOR_PATH))
    if not LEGACY_PYTHON.is_file():
        raise FileNotFoundError("Legacy Python executable not found: {}".format(LEGACY_PYTHON))
    if not FFMPEG_PATH.is_file() or not os.access(str(FFMPEG_PATH), os.X_OK):
        raise FileNotFoundError("Pinned FFmpeg executable not found or not executable: {}".format(FFMPEG_PATH))

    env = _legacy_environment()
    ffmpeg_result = subprocess.run(
        [str(FFMPEG_PATH), "-version"],
        capture_output=True,
        text=True,
        timeout=10,
        env=env,
        check=False,
    )
    ffmpeg_text = ffmpeg_result.stdout + ffmpeg_result.stderr
    first_line = ffmpeg_text.splitlines()[0] if ffmpeg_text.splitlines() else ""
    config_line = next(
        (line for line in ffmpeg_text.splitlines() if line.startswith("configuration:")),
        "",
    )
    if ffmpeg_result.returncode != 0 or "3.4.13" not in first_line:
        raise RuntimeError("Expected the pinned FFmpeg 3.4.13 build; found: {}".format(first_line))
    if "--disable-network" not in config_line or "--disable-everything" not in config_line:
        raise RuntimeError("FFmpeg is not the expected minimal, network-disabled build")

    # The extractor also performs this check for every extraction. Checking at
    # startup lets /health report an unavailable legacy runtime before an upload.
    probe_code = (
        "import sys, platform, numpy, scipy, pandas, librosa, resampy, pkg_resources;"
        "print('|'.join([sys.version.split()[0], platform.machine(), numpy.__version__,"
        "scipy.__version__, pandas.__version__, librosa.__version__,"
        "pkg_resources.get_distribution('audioread').version, resampy.__version__]))"
    )
    probe = subprocess.run(
        [str(LEGACY_PYTHON), "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        check=False,
    )
    if probe.returncode != 0:
        raise RuntimeError(
            "Could not import the pinned legacy extraction packages: {}".format(
                (probe.stderr or probe.stdout)[-3000:]
            )
        )
    values = probe.stdout.strip().splitlines()[-1].split("|")
    if len(values) != 8:
        raise RuntimeError("Legacy runtime version probe returned an unexpected result")
    actual = dict(zip(EXPECTED_LEGACY_VERSIONS.keys(), [values[0], *values[2:]]))
    if values[1] != "x86_64":
        raise RuntimeError(
            "Expected the legacy Python environment to run as x86_64 under Rosetta; found {}".format(values[1])
        )
    mismatches = [
        "{}={} (expected {})".format(name, actual.get(name), expected)
        for name, expected in EXPECTED_LEGACY_VERSIONS.items()
        if actual.get(name) != expected
    ]
    if mismatches:
        raise RuntimeError("Legacy package version mismatch: " + "; ".join(mismatches))


def _load_pipeline() -> Dict[str, Any]:
    """Load and validate the frozen model bundle and authoritative feature order."""
    if sys.version_info[:2] not in EXPECTED_MODEL_PYTHON:
        raise RuntimeError(
            "Use Python 3.12.x or 3.13.x for the model runtime; current version is {}".format(
                sys.version.split()[0]
            )
        )
    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise RuntimeError(
            "scikit-learn {} is required to load this artifact; found {}".format(
                EXPECTED_SKLEARN_VERSION, sklearn.__version__
            )
        )
    if joblib.__version__ != EXPECTED_JOBLIB_VERSION:
        raise RuntimeError(
            "joblib {} is required to load this artifact; found {}".format(
                EXPECTED_JOBLIB_VERSION, joblib.__version__
            )
        )

    for path, description in (
        (MODEL_BUNDLE_PATH, "model bundle"),
        (FEATURE_COLUMNS_PATH, "feature-column JSON"),
    ):
        if not path.is_file():
            raise FileNotFoundError("Missing {}: {}".format(description, path))

    with FEATURE_COLUMNS_PATH.open("r", encoding="utf-8") as file:
        feature_columns = json.load(file)
    if not isinstance(feature_columns, list) or len(feature_columns) != EXPECTED_MODEL_FEATURES:
        raise ValueError("Feature-column JSON must contain exactly 410 ordered names")
    if len(set(feature_columns)) != EXPECTED_MODEL_FEATURES:
        raise ValueError("Feature-column JSON contains duplicate names")

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    if not isinstance(bundle, dict):
        raise TypeError("Saved model bundle is not a dictionary")
    model = bundle.get("model")
    preprocessor = bundle.get("preprocessor")
    if not isinstance(model, HistGradientBoostingRegressor):
        raise TypeError("The saved bundle does not contain the expected HGB model")
    if not isinstance(preprocessor, dict):
        raise TypeError("The saved bundle does not contain the expected preprocessor dictionary")

    if bundle.get("feature_columns") != feature_columns:
        raise ValueError("Bundle feature order does not match the saved feature-column JSON")
    if preprocessor.get("feature_columns") != feature_columns:
        raise ValueError("Preprocessor feature order does not match the saved feature-column JSON")
    if int(getattr(model, "n_features_in_", -1)) != EXPECTED_MODEL_FEATURES:
        raise ValueError("Saved HGB model does not expect exactly 410 features")

    kurtosis_columns = preprocessor.get("kurtosis_columns")
    if not isinstance(kurtosis_columns, list) or len(kurtosis_columns) != EXPECTED_KURTOSIS_FEATURES:
        raise ValueError("Saved preprocessor must identify exactly 62 kurtosis features")
    if len(set(kurtosis_columns)) != EXPECTED_KURTOSIS_FEATURES:
        raise ValueError("Saved kurtosis feature list contains duplicates")
    if not set(kurtosis_columns).issubset(set(feature_columns)):
        raise ValueError("A saved kurtosis feature is absent from the 410 model features")

    clip_lower = pd.Series(preprocessor.get("clip_lower", {}), dtype="float64").reindex(kurtosis_columns)
    clip_upper = pd.Series(preprocessor.get("clip_upper", {}), dtype="float64").reindex(kurtosis_columns)
    if clip_lower.isna().any() or clip_upper.isna().any():
        raise ValueError("Saved clipping bounds are missing one or more kurtosis features")
    if not np.isfinite(clip_lower.to_numpy()).all() or not np.isfinite(clip_upper.to_numpy()).all():
        raise ValueError("Saved clipping bounds contain non-finite values")

    scaler = preprocessor.get("scaler")
    if not isinstance(scaler, RobustScaler):
        raise TypeError("Saved preprocessor does not contain a fitted RobustScaler")
    if int(getattr(scaler, "n_features_in_", -1)) != EXPECTED_MODEL_FEATURES:
        raise ValueError("Saved RobustScaler does not expect exactly 410 features")
    if tuple(scaler.quantile_range) != (25, 75):
        raise ValueError("Saved RobustScaler quantile range is not (25, 75)")

    expected_scope = "official training + validation rows only"
    if preprocessor.get("winsor_fit_scope") != expected_scope:
        raise ValueError("Saved clipping bounds have an unexpected fit scope")
    if preprocessor.get("scaler_fit_scope") != expected_scope:
        raise ValueError("Saved scaler has an unexpected fit scope")

    shap_explainer = SHAPExplanationService(
        model=model,
        feature_columns=feature_columns,
        asset_dir=SHAP_ASSET_DIR,
    )
    _verify_legacy_runtime()
    logger.info(
        "Loaded frozen HGB model (%s), 410 saved features, validated legacy extractor, and SHAP notes",
        sklearn.__version__,
    )
    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "shap_explainer": shap_explainer,
    }


def _normalize_feature_name(value: Any) -> str:
    """Normalize a flattened FMA column name exactly as in the Colab audit."""
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _flatten_fma_column(column: Any) -> str:
    """Join non-empty parts of the extractor's three-level CSV header."""
    parts = column if isinstance(column, tuple) else (column,)
    clean: List[str] = []
    for value in parts:
        if pd.isna(value):
            continue
        value = str(value).strip()
        if not value or value.lower().startswith("unnamed:") or value.lower() == "nan":
            continue
        clean.append(value)
    return "__".join(clean)


@timed_stage("primary_extractor_process")
def _run_extractor(audio_path: Path, csv_path: Path) -> None:
    """Run the original 518-feature extractor in its isolated Python 3.6 process."""
    command = [
        str(LEGACY_PYTHON),
        str(EXTRACTOR_PATH),
        str(audio_path),
        "--output",
        str(csv_path),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(EXTRACTOR_PATH.parent),
            env=_legacy_environment(),
            capture_output=True,
            text=True,
            timeout=EXTRACTION_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        forward_worker_timings(exc.stderr)
        raise FeatureExtractionTimeout from exc
    except OSError as exc:
        raise FeatureExtractionFailure("Could not start the legacy extractor: {}".format(exc)) from exc

    forward_worker_timings(completed.stderr)
    if completed.returncode != 0:
        diagnostic = (completed.stderr or completed.stdout or "No extractor output")[-6000:]
        logger.error("Legacy extractor exited %s: %s", completed.returncode, diagnostic)
        raise FeatureExtractionFailure("The legacy extractor failed; inspect the API terminal log")
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise FeatureExtractionFailure("The extractor completed without writing a feature CSV")


@timed_stage("primary_410_feature_preparation")
def _make_model_input(csv_path: Path, pipeline: Dict[str, Any]) -> Tuple[pd.DataFrame, np.ndarray]:
    """Return the un-clipped raw 410 row for reference checks and scaled model input."""
    try:
        raw = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except Exception as exc:
        raise ValueError("Could not read the extractor's three-level feature CSV") from exc

    if raw.shape != (1, EXPECTED_RAW_FEATURES):
        raise ValueError(
            "Expected one row with 518 raw features; received shape {}".format(raw.shape)
        )
    normalized_columns = [
        _normalize_feature_name(_flatten_fma_column(column)) for column in raw.columns
    ]
    if len(set(normalized_columns)) != EXPECTED_RAW_FEATURES:
        raise ValueError("Raw feature names are duplicated after normalization")
    raw.columns = normalized_columns

    feature_columns = pipeline["feature_columns"]
    missing = [name for name in feature_columns if name not in raw.columns]
    if missing:
        raise ValueError("Missing saved model feature columns: {}".format(missing[:10]))

    raw_values = raw.to_numpy(dtype="float64")
    if not np.isfinite(raw_values).all():
        raise ValueError("Raw extractor output contains NaN or infinite values")

    # Keep the raw row for the percentile rule. The model still receives the
    # same saved clipping/scaling path and the exact saved feature order.
    raw_feature_row = raw.loc[:, feature_columns].astype("float64").copy()
    if list(raw_feature_row.columns) != feature_columns or raw_feature_row.shape != (1, EXPECTED_MODEL_FEATURES):
        raise ValueError("Could not construct the exact ordered 410-feature raw row")
    x = raw_feature_row.copy()

    preprocessor = pipeline["preprocessor"]
    kurtosis_columns = preprocessor["kurtosis_columns"]
    lower = pd.Series(preprocessor["clip_lower"], dtype="float64").reindex(kurtosis_columns)
    upper = pd.Series(preprocessor["clip_upper"], dtype="float64").reindex(kurtosis_columns)
    x.loc[:, kurtosis_columns] = x.loc[:, kurtosis_columns].clip(
        lower=lower, upper=upper, axis=1
    )

    # Use the saved, already-fitted scaler. Never fit or refit on an upload.
    transformed = preprocessor["scaler"].transform(x.loc[:, feature_columns])
    transformed = np.asarray(transformed, dtype=np.float32)
    if transformed.shape != (1, EXPECTED_MODEL_FEATURES):
        raise ValueError("Saved scaler returned an unexpected model-input shape")
    if not np.isfinite(transformed).all():
        raise ValueError("Scaled model input contains NaN or infinite values")
    return raw_feature_row, transformed


def _save_upload(upload: UploadFile, destination: Path) -> int:
    """Stream the upload to a temporary file while enforcing the size limit."""
    total_bytes = 0
    with destination.open("wb") as output:
        while True:
            chunk = upload.file.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Audio file exceeds the 100 MB upload limit",
                )
            output.write(chunk)
    if total_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
    return total_bytes


def _chunk_environment() -> Dict[str, str]:
    """Use the system FFmpeg for the chunk runtime, not the legacy minimal build."""
    env = os.environ.copy()
    if CHUNK_FFMPEG_CONFIG:
        configured = Path(CHUNK_FFMPEG_CONFIG).expanduser()
        bin_dir = configured.parent if configured.is_file() else configured
        if not bin_dir.is_dir():
            raise FileNotFoundError(
                "FMA_CHUNK_FFMPEG_BIN is not a directory or ffmpeg executable: {}".format(
                    configured
                )
            )
        env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    return env


def _verify_chunk_worker() -> Dict[str, Any]:
    """Validate the isolated chunk environment and model before combined use."""
    for path, description in (
        (CHUNK_PYTHON, "chunk Python interpreter"),
        (CHUNK_WORKER_PATH, "chunk inference worker"),
        (CHUNK_MODEL_PATH, "518-feature chunk model"),
    ):
        if not path.is_file():
            raise FileNotFoundError("Missing {}: {}".format(description, path))

    command = [
        str(CHUNK_PYTHON),
        str(CHUNK_WORKER_PATH),
        "--model",
        str(CHUNK_MODEL_PATH),
        "--check",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            env=_chunk_environment(),
            capture_output=True,
            text=True,
            timeout=CHUNK_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Chunk worker startup check exceeded 120 seconds") from exc

    if completed.returncode != 0:
        diagnostic = (completed.stdout + "\n" + completed.stderr).strip()[-3000:]
        raise RuntimeError("Chunk worker startup check failed: {}".format(diagnostic))
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Chunk worker startup check returned invalid JSON") from exc
    if result.get("status") != "ready" or result.get("model_features") != 518:
        raise RuntimeError("Chunk worker did not verify the expected 518-feature model")
    return result


@timed_stage("chunk_analysis")
def _run_chunk_inference(audio_path: Path) -> Dict[str, Any]:
    """Run the independent 518-feature chunk pipeline on a saved upload."""
    command = [
        str(CHUNK_PYTHON),
        str(CHUNK_WORKER_PATH),
        "--model",
        str(CHUNK_MODEL_PATH),
        "--audio",
        str(audio_path),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            env=_chunk_environment(),
            capture_output=True,
            text=True,
            timeout=CHUNK_INFERENCE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        forward_worker_timings(exc.stderr)
        raise ChunkInferenceTimeout from exc
    except OSError as exc:
        raise ChunkInferenceFailure("Could not start the chunk inference worker") from exc

    forward_worker_timings(completed.stderr)
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        diagnostic = (completed.stderr or completed.stdout or "no worker output").strip()[-2000:]
        raise ChunkInferenceFailure(
            "Chunk worker returned invalid output: {}".format(diagnostic)
        ) from exc

    if result.get("error_code") == "invalid_audio":
        raise InvalidChunkAudio(result.get("detail", "Chunk worker could not process the audio"))
    if completed.returncode != 0 or result.get("status") != "success":
        diagnostic = result.get("detail") or completed.stderr or "unknown chunk worker error"
        logger.error("Chunk inference worker failed: %s", str(diagnostic)[-3000:])
        raise ChunkInferenceFailure("Chunk model inference did not complete successfully")
    return result


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load primary artifacts and check the separate chunk runtime."""
    application.state.pipeline = None
    application.state.startup_error = None
    application.state.chunk_ready = False
    application.state.chunk_startup_error = None
    application.state.chunk_worker_info = None
    try:
        application.state.pipeline = _load_pipeline()
    except Exception as exc:
        application.state.startup_error = str(exc)
        logger.exception("Primary model API startup validation failed")
    try:
        application.state.chunk_worker_info = _verify_chunk_worker()
        application.state.chunk_ready = True
    except Exception as exc:
        application.state.chunk_startup_error = str(exc)
        logger.exception("Chunk model runtime startup validation failed")
    yield


app = FastAPI(
    title="Primary Music Listen Potential API",
    description=(
        "Extracts FMA-compatible full-track audio features and returns an estimate "
        "of historical FMA listen potential."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/", include_in_schema=False)
def root() -> Dict[str, Any]:
    """Return a small service landing page."""
    ready = getattr(app.state, "pipeline", None) is not None
    return {
        "service": app.title,
        "status": "ready" if ready else "not_ready",
        "links": {
            "docs": "/docs",
            "health": "/health",
            "prediction": {
                "method": "POST",
                "path": "/predict",
                "file_field": "file",
            },
            "combined_analysis": {
                "method": "POST",
                "path": "/analyze-audio",
                "file_field": "file",
            },
        },
    }

@app.get("/health")
def health() -> Any:
    """Report primary and chunk readiness without coupling their runtimes."""
    pipeline = getattr(app.state, "pipeline", None)
    chunk_ready = bool(getattr(app.state, "chunk_ready", False))
    chunk_detail = getattr(app.state, "chunk_startup_error", None)
    if pipeline is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "model_loaded": False,
                "extractor_available": False,
                "combined_analysis_available": False,
                "chunk_runtime_ready": chunk_ready,
                "chunk_runtime_detail": chunk_detail,
                "detail": getattr(app.state, "startup_error", "Startup validation has not completed"),
            },
        )
    return {
        "status": "ready",
        "model_loaded": True,
        "extractor_available": True,
        "model": "HistGradientBoostingRegressor",
        "model_features": EXPECTED_MODEL_FEATURES,
        "raw_extractor_features": EXPECTED_RAW_FEATURES,
        "shap_explanations_available": pipeline.get("shap_explainer") is not None,
        "chunk_runtime_ready": chunk_ready,
        "chunk_model_features": 518 if chunk_ready else None,
        "combined_analysis_available": chunk_ready,
        "chunk_runtime_detail": chunk_detail,
    }


def _validated_upload_name(file: UploadFile) -> Tuple[str, str]:
    """Use the same filename and extension policy for both upload endpoints."""
    original_name = (file.filename or "").replace("\\", "/")
    safe_filename = Path(original_name).name or "uploaded_audio"
    suffix = Path(safe_filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only MP3 and WAV uploads are supported")
    return safe_filename, suffix


def _run_primary_analysis(
    audio_path: Path, feature_csv_path: Path, pipeline: Dict[str, Any]
) -> Tuple[float, Dict[str, Any]]:
    """Share orchestration; preserve frozen math, locking, and SHAP fallback."""
    with INFERENCE_LOCK:
        _run_extractor(audio_path, feature_csv_path)
        raw_feature_row, model_input = _make_model_input(feature_csv_path, pipeline)
        try:
            with timed_stage("primary_prediction"):
                prediction_log = float(pipeline["model"].predict(model_input)[0])
        except Exception as exc:
            logger.exception("Saved HGB prediction failed")
            raise RuntimeError("Saved HGB prediction failed") from exc
        try:
            with timed_stage("shap_explanation"):
                shap_explanation = pipeline["shap_explainer"].explain(
                    raw_features=raw_feature_row,
                    model_input=model_input,
                )
        except Exception:
            logger.exception("SHAP explanation failed after successful prediction")
            shap_explanation = {
                "status": "unavailable",
                "feature_family": None,
                "message": EXPLANATION_UNAVAILABLE_MESSAGE,
            }
    return prediction_log, shap_explanation


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Extract, preprocess, and predict for one uploaded MP3 or PCM WAV file."""
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready; check /health and the API terminal log",
        )

    safe_filename, suffix = _validated_upload_name(file)

    try:
        # Every request receives its own temporary directory, removed on exit.
        with tempfile.TemporaryDirectory(prefix="primary_fma_predict_") as temp_dir:
            work_dir = Path(temp_dir)
            audio_path = work_dir / ("audio" + suffix)
            feature_csv_path = work_dir / "raw_features.csv"
            _save_upload(file, audio_path)

            prediction_log, shap_explanation = _run_primary_analysis(
                audio_path, feature_csv_path, pipeline
            )

            if not np.isfinite(prediction_log):
                raise RuntimeError("Model returned a non-finite prediction")
            estimate = float(np.expm1(prediction_log))
            if not np.isfinite(estimate):
                raise RuntimeError("Inverse-transformed estimate is non-finite")

            return {
                "filename": safe_filename,
                "status": "success",
                "estimated_listen_potential": estimate,
                "explanation": (
                    "An estimate of historical FMA listen potential based on audio features; "
                    "not a guaranteed count or a forecast of future plays."
                ),
                "shap_explanation": shap_explanation,
            }
    except FeatureExtractionTimeout:
        raise HTTPException(
            status_code=504,
            detail="Audio feature extraction exceeded the 15-minute processing limit",
        )
    except FeatureExtractionFailure as exc:
        logger.exception("Audio feature extraction failed")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        logger.exception("Audio features did not match the saved inference pipeline")
        raise HTTPException(
            status_code=422,
            detail="Extracted audio features could not pass the saved preprocessing checks",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected prediction failure")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed; inspect the API terminal log",
        ) from exc
    finally:
        try:
            file.file.close()
        except Exception:
            pass

@app.post("/analyze-audio")
def analyze_audio(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Run primary prediction + its SHAP explanation + separate chunk scoring."""
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Primary prediction service is not ready; check /health and the API terminal log",
        )
    if not getattr(app.state, "chunk_ready", False):
        raise HTTPException(
            status_code=503,
            detail=(
                "Combined analysis is not ready because the separate chunk runtime is unavailable; "
                "check chunk_runtime_detail in /health"
            ),
        )

    safe_filename, suffix = _validated_upload_name(file)

    try:
        # Save one upload once; both independent pipelines read this same temp file.
        with tempfile.TemporaryDirectory(prefix="combined_fma_analysis_") as temp_dir:
            work_dir = Path(temp_dir)
            audio_path = work_dir / ("audio" + suffix)
            feature_csv_path = work_dir / "primary_raw_features.csv"
            _save_upload(file, audio_path)

            prediction_log, shap_explanation = _run_primary_analysis(
                audio_path, feature_csv_path, pipeline
            )

            if not np.isfinite(prediction_log):
                raise RuntimeError("Primary model returned a non-finite prediction")
            primary_estimate = float(np.expm1(prediction_log))
            if not np.isfinite(primary_estimate):
                raise RuntimeError("Primary inverse-transformed estimate is non-finite")

            # The separate Python 3.12 worker uses only the 518-feature chunk pipeline.
            chunk_result = _run_chunk_inference(audio_path)

            return {
                "filename": safe_filename,
                "status": "success",
                "primary_prediction": {
                    "model": "frozen primary HistGradientBoostingRegressor",
                    "model_features": EXPECTED_MODEL_FEATURES,
                    "estimated_listen_potential": primary_estimate,
                                        "explanation": (
                        "Estimate of future listen potential from the primary model; "
                        "not a guaranteed count or commercial forecast."
                    ),
                },
                "primary_shap_explanation": shap_explanation,
                "chunk_prediction": {
                    "model": "separate 518-feature chunk HistGradientBoostingRegressor",
                    "model_features": 518,
                    **chunk_result,
                },
                "interpretation_notes": {
                    "shap": (
                        "SHAP explains the primary model relative to its saved background; "
                        "it is not causal or prescriptive."
                    ),
                                        "chunk_model": (
                        "Chunk scores use weak parent-song listen potential labels. "
                        "They are not commercial guarantees or true segment-level engagement labels."
                    ),
                },
            }
    except FeatureExtractionTimeout:
        raise HTTPException(
            status_code=504,
            detail="Primary audio feature extraction exceeded the 15-minute processing limit",
        )
    except ChunkInferenceTimeout:
        raise HTTPException(
            status_code=504,
            detail="Chunk audio extraction and inference exceeded the 15-minute processing limit",
        )
    except FeatureExtractionFailure as exc:
        logger.exception("Primary audio feature extraction failed in combined analysis")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InvalidChunkAudio as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ChunkInferenceFailure as exc:
        logger.exception("Chunk inference failed in combined analysis")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        logger.exception("Audio features did not match a saved inference pipeline")
        raise HTTPException(
            status_code=422,
            detail="Extracted audio features could not pass the saved preprocessing checks",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected combined-analysis failure")
        raise HTTPException(
            status_code=500,
            detail="Combined analysis failed; inspect the API terminal log",
        ) from exc
    finally:
        try:
            file.file.close()
        except Exception:
            pass
        
 

# ---------------------------------------------------------------------------
# Frontend Listening Workspace UI
# ---------------------------------------------------------------------------
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount(
        "/ui",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="music-ui",
    )       

