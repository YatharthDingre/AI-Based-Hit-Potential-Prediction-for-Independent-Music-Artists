"""Isolated chunk-model inference worker for the unified FastAPI app.

This script runs in its own Python 3.12 environment. It keeps the 518-feature
chunk model and extractor separate from the primary API's Python 3.13 / 410-
feature pipeline. It does not train or modify either model.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Resolve the shared helper when this file is launched as a standalone worker.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from inference_utils import timed_stage
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from pydub import AudioSegment

from fma_chunk_features import extract_fma_features

CHUNK_SECONDS = 30
EXPECTED_PYTHON = (3, 12)
EXPECTED_DISTRIBUTIONS = {
    "numpy": "2.5.4",
    "pandas": "3.1.0",
    "scipy": "1.18.1",
    "librosa": "1.0.0",
    "scikit-learn": "1.9.1",
    "joblib": "1.6.0",
    "soundfile": "0.14.0",
    "pydub": "0.25.1",
}
EXPECTED_FEATURE_COUNT = 518
EXPECTED_TARGET = "parent_target_log_listens"
LABEL_NOTE = (
    "Weakly supervised estimate of parent-song future listen potential based on FMA reference models. "
    "Training windows inherit their parent song's label; this is not a "
    "commercial forecast or a true segment-level engagement label."
)


class InvalidAudioError(Exception):
    """Raised when the uploaded audio cannot be decoded or feature-extracted."""


def verify_runtime() -> None:
    """Require the package versions used by the validated chunk environment."""
    if sys.version_info[:2] != EXPECTED_PYTHON:
        raise RuntimeError(
            "Chunk inference requires Python 3.12.x; found {}".format(
                sys.version.split()[0]
            )
        )

    mismatches = []
    for distribution, expected in EXPECTED_DISTRIBUTIONS.items():
        try:
            actual = version(distribution)
        except PackageNotFoundError:
            actual = None
        if actual != expected:
            mismatches.append(
                "{}={} (expected {})".format(distribution, actual, expected)
            )
    if mismatches:
        raise RuntimeError("Chunk runtime version mismatch: " + "; ".join(mismatches))
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg was not found on PATH for pydub audio decoding")


def load_bundle(model_path: Path) -> Tuple[Dict[str, Any], List[str]]:
    """Load and validate the frozen 518-feature model bundle."""
    verify_runtime()
    if not model_path.is_file():
        raise FileNotFoundError("Chunk model bundle not found: {}".format(model_path))

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict):
        raise TypeError("Chunk model bundle must be a dictionary")
    features = bundle.get("features")
    if not isinstance(features, list) or len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError("Chunk model must declare exactly 518 ordered features")
    if len(set(features)) != EXPECTED_FEATURE_COUNT:
        raise ValueError("Chunk model feature list contains duplicates")
    if bundle.get("chunk_seconds") != CHUNK_SECONDS:
        raise ValueError("Chunk model metadata does not specify 30-second windows")
    if bundle.get("target") != EXPECTED_TARGET:
        raise ValueError("Chunk model target does not match the expected parent-track label")
    if not hasattr(bundle.get("model"), "predict"):
        raise TypeError("Chunk bundle does not contain a prediction model")
    return bundle, features


@timed_stage("chunk_worker_analysis")
def score_audio(audio_path: Path, bundle: Dict[str, Any], features: List[str]) -> Dict[str, Any]:
    """Extract the existing 518-feature windows and score them independently."""
    chunks = []
    log_scores = []

    try:
        audio = AudioSegment.from_file(str(audio_path))
    except Exception as exc:
        raise InvalidAudioError("The audio file could not be decoded by the chunk runtime") from exc

    total_ms = len(audio)
    if total_ms <= 0:
        raise InvalidAudioError("The audio file has no readable duration")

    duration_sec = total_ms / 1000.0
    model = bundle["model"]

    def score_window(start_ms: int, end_ms: int) -> Tuple[float, int, float, float]:
        valid_duration = (end_ms - start_ms) / 1000.0
        start_sec = start_ms / 1000.0
        try:
            fresh_features = extract_fma_features(
                audio_path,
                offset_sec=start_sec,
                duration_sec=CHUNK_SECONDS,
            )
        except Exception as exc:
            raise InvalidAudioError(
                "The chunk feature extractor could not process an audio window"
            ) from exc

        missing = [name for name in features if name not in fresh_features]
        if missing:
            raise RuntimeError(
                "Chunk extractor is missing model inputs: {}".format(missing[:8])
            )

        model_input = pd.DataFrame(
            [{name: fresh_features[name] for name in features}],
            columns=features,
        )
        prediction_log = float(model.predict(model_input)[0])
        if not math.isfinite(prediction_log):
            raise RuntimeError("Chunk model returned a non-finite prediction")
        inverse = float(np.expm1(prediction_log))
        if not math.isfinite(inverse):
            raise RuntimeError("Chunk model inverse transform was non-finite")
        return prediction_log, max(0, round(inverse)), valid_duration, start_sec

    if total_ms <= CHUNK_SECONDS * 1000:
        prediction_log, listens_proxy, valid_duration, _ = score_window(0, total_ms)
        return {
            "prediction_mode": "single_audio",
            "audio_duration_sec": round(duration_sec, 2),
            "model_window_sec": CHUNK_SECONDS,
            "actual_audio_duration_sec": round(valid_duration, 2),
            "estimated_parent_log_listens": round(prediction_log, 4),
            "estimated_parent_listens_proxy": listens_proxy,
            "label_note": LABEL_NOTE,
        }

    for index, start_ms in enumerate(range(0, total_ms, CHUNK_SECONDS * 1000), start=1):
        end_ms = min(start_ms + CHUNK_SECONDS * 1000, total_ms)
        if (end_ms - start_ms) < 500:
            continue
        try:
            prediction_log, listens_proxy, valid_duration, start_sec = score_window(
                start_ms, end_ms
            )
            log_scores.append(prediction_log)
            chunks.append(
                {
                    "chunk_index": len(chunks) + 1,
                    "start_sec": round(start_sec, 2),
                    "end_sec": round(end_ms / 1000.0, 2),
                    "actual_audio_duration_sec": round(valid_duration, 2),
                    "model_window_sec": CHUNK_SECONDS,
                    "estimated_parent_log_listens_from_chunk": round(prediction_log, 4),
                    "estimated_parent_listens_proxy": listens_proxy,
                }
            )
        except Exception:
            if chunks:
                break
            raise

    mean_log_score = float(np.mean(log_scores)) if log_scores else 0.0
    return {
        "prediction_mode": "chunked",
        "audio_duration_sec": round(duration_sec, 2),
        "chunk_length_sec": CHUNK_SECONDS,
        "chunks_scored": len(chunks),
        "mean_chunk_log_score_proxy": round(mean_log_score, 4),
        "mean_listens_proxy_after_inverse_transform": max(
            0, round(float(np.expm1(mean_log_score)))
        ),
        "label_note": LABEL_NOTE,
        "chunks": chunks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    try:
        bundle, features = load_bundle(args.model.expanduser().resolve())
        if args.check:
            result = {
                "status": "ready",
                "model_features": len(features),
                "chunk_seconds": bundle["chunk_seconds"],
                "target": bundle["target"],
                "model_kind": bundle.get("model_kind"),
            }
        else:
            if args.audio is None:
                parser.error("--audio is required unless --check is used")
            audio_path = args.audio.expanduser().resolve()
            if not audio_path.is_file():
                raise InvalidAudioError("The temporary uploaded audio file is missing")
            result = {
                "status": "success",
                **score_audio(audio_path, bundle, features),
            }
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
        return 0
    except InvalidAudioError as exc:
        print(
            json.dumps(
                {"status": "error", "error_code": "invalid_audio", "detail": str(exc)},
                separators=(",", ":"),
            )
        )
        return 2
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(
            json.dumps(
                {"status": "error", "error_code": "worker_error", "detail": str(exc)},
                separators=(",", ":"),
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
