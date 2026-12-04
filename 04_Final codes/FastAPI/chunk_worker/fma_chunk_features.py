"""Extract FMA-style acoustic summary features from one audio segment.

The feature definitions mirror the official FMA/librosa feature set. Output
keys use the flattened names expected by the project's FMA feature CSV, e.g.
`mfcc__mean__01`. This module extracts features only; it does not predict.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from inference_utils import timed_stage

import librosa
import numpy as np
from scipy import stats

STAT_NAMES = ("mean", "std", "skew", "kurtosis", "median", "min", "max")
TARGET_SAMPLE_RATE = 44100


def _add_statistics(output, feature_name, values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(1, -1)

    summaries = (
        np.mean(values, axis=1),
        np.std(values, axis=1),
        stats.skew(values, axis=1),
        stats.kurtosis(values, axis=1),
        np.median(values, axis=1),
        np.min(values, axis=1),
        np.max(values, axis=1),
    )

    for stat_name, summary in zip(STAT_NAMES, summaries):
        for index, value in enumerate(np.asarray(summary).reshape(-1), start=1):
            output[f"{feature_name}__{stat_name}__{index:02d}"] = float(value)


def extract_fma_features(
    audio_path, offset_sec=0.0, duration_sec=30.0,
    target_sample_rate=TARGET_SAMPLE_RATE,
):
    """Return FMA-style summary features for one fixed-duration audio window.

    Audio is converted to mono at `target_sample_rate` (44.1 kHz by default)
    so training and upload inference use the same input convention. Override
    the rate only for feature-parity diagnostics. `offset_sec` and
    `duration_sec` select a window from a longer file.
    """
    audio_path = Path(audio_path)
    with timed_stage('chunk_window_audio_loading'):
        y, sr = librosa.load(
            audio_path,
            sr=int(target_sample_rate),
            mono=True,
            offset=float(offset_sec),
            duration=float(duration_sec),
        )
    if y.size == 0:
        raise ValueError(f"Audio window is empty: {audio_path}")

    with timed_stage('chunk_window_518_feature_math'):
        # Pad a short final upload window with silence so inference always uses
        # the same 30-second duration as the FMA Small training excerpts.
        target_samples = int(round(float(duration_sec) * sr))
        if y.size < target_samples:
            y = np.pad(y, (0, target_samples - y.size), mode="constant")

        output = {}

        # Time-domain feature.
        zcr = librosa.feature.zero_crossing_rate(
            y, frame_length=2048, hop_length=512
        )
        _add_statistics(output, "zcr", zcr)

        # Tonal features based on the constant-Q transform.
        cqt = np.abs(
            librosa.cqt(
                y,
                sr=sr,
                hop_length=512,
                bins_per_octave=12,
                n_bins=7 * 12,
                tuning=None,
            )
        )
        chroma_cqt = librosa.feature.chroma_cqt(
            C=cqt, n_chroma=12, n_octaves=7
        )
        _add_statistics(output, "chroma_cqt", chroma_cqt)

        chroma_cens = librosa.feature.chroma_cens(
            C=cqt, n_chroma=12, n_octaves=7
        )
        _add_statistics(output, "chroma_cens", chroma_cens)

        tonnetz = librosa.feature.tonnetz(chroma=chroma_cens)
        _add_statistics(output, "tonnetz", tonnetz)

        # Short-time Fourier transform and spectral features.
        stft = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        chroma_stft = librosa.feature.chroma_stft(S=stft ** 2, n_chroma=12)
        _add_statistics(output, "chroma_stft", chroma_stft)

        rms = librosa.feature.rms(S=stft)
        _add_statistics(output, "rmse", rms)

        # Match the official FMA features.py calls: these functions receive S but
        # no explicit sr, so librosa's historical default sample rate (22050 Hz)
        # is used even though the audio was loaded at its native rate.
        spectral_features = (
            ("spectral_centroid", librosa.feature.spectral_centroid(S=stft)),
            ("spectral_bandwidth", librosa.feature.spectral_bandwidth(S=stft)),
            ("spectral_contrast", librosa.feature.spectral_contrast(S=stft, n_bands=6)),
            ("spectral_rolloff", librosa.feature.spectral_rolloff(S=stft)),
        )
        for name, values in spectral_features:
            _add_statistics(output, name, values)

        # Mel-frequency cepstral coefficients.
        mel = librosa.feature.melspectrogram(sr=sr, S=stft ** 2)
        mfcc = librosa.feature.mfcc(
            S=librosa.power_to_db(mel), n_mfcc=20
        )
        _add_statistics(output, "mfcc", mfcc)

    return output
