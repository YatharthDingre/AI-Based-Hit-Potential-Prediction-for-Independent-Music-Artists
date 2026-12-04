#!/usr/bin/env python
"""Extract the official 518 FMA features with a pinned legacy runtime.

This module is separate from model-training experiments and the experimental
30-second chunk extractor. It follows the official FMA ``features.py``
calculation order for a complete input file. It does not load the saved
410-feature preprocessing or the HGB model.

Verified runtime: Python 3.6.0, NumPy 1.12.1, SciPy 0.19.0, pandas 0.19.2,
Librosa 0.5.0, audioread 2.1.4, resampy 0.1.5, and the minimal local
FFmpeg 3.4.13 build described in ``FMA_Legacy_Runtime_Guide.md``.

Official source: https://github.com/mdeff/fma/blob/master/features.py
"""

from __future__ import print_function

import argparse
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

# Resolve the shared helper when this file is launched as a standalone worker.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from inference_utils import timed_stage

import audioread
import librosa
import numpy as np
import pandas as pd
import resampy
import scipy
from scipy import stats


FEATURE_SIZES = dict(
    chroma_stft=12,
    chroma_cqt=12,
    chroma_cens=12,
    tonnetz=6,
    mfcc=20,
    rmse=1,
    zcr=1,
    spectral_centroid=1,
    spectral_bandwidth=1,
    spectral_contrast=7,
    spectral_rolloff=1,
)
STATISTICS = ('mean', 'std', 'skew', 'kurtosis', 'median', 'min', 'max')
FEATURE_INDEX_NAMES = ('feature', 'statistics', 'number')

EXPECTED_VERSIONS = {
    'numpy': '1.12.1',
    'pandas': '0.19.2',
    'scipy': '0.19.0',
    'librosa': '0.5.0',
    'audioread': '2.1.4',
    'resampy': '0.1.5',
}


class RuntimeCompatibilityError(RuntimeError):
    """Raised when the pinned historical extraction runtime is not active."""


def fma_feature_columns():
    """Return the official, lexicographically sorted 518-column MultiIndex."""
    columns = []
    for name, size in FEATURE_SIZES.items():
        for moment in STATISTICS:
            columns.extend(
                (name, moment, '{:02d}'.format(i + 1))
                for i in range(size)
            )
    index = pd.MultiIndex.from_tuples(columns, names=FEATURE_INDEX_NAMES)
    return index.sort_values()


def verify_legacy_runtime():
    """Fail early unless the historical package and decoder versions are active."""
    if tuple(sys.version_info[:3]) != (3, 6, 0):
        raise RuntimeCompatibilityError(
            'Expected Python 3.6.0; found {}.'.format(sys.version.split()[0])
        )

    actual_versions = {
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scipy': scipy.__version__,
        'librosa': librosa.__version__,
        'resampy': resampy.__version__,
    }
    try:
        import pkg_resources
        actual_versions['audioread'] = pkg_resources.get_distribution(
            'audioread'
        ).version
    except Exception as exc:
        raise RuntimeCompatibilityError(
            'Could not verify the installed audioread version: {}'.format(exc)
        )

    mismatches = []
    for package, expected in EXPECTED_VERSIONS.items():
        actual = actual_versions.get(package)
        if actual != expected:
            mismatches.append('{}={} (expected {})'.format(package, actual, expected))
    if mismatches:
        raise RuntimeCompatibilityError(
            'Legacy package versions do not match: ' + '; '.join(mismatches)
        )

    # The validated runtime uses librosa -> audioread -> FFmpeg. PySoundFile
    # can change WAV decoding, so reject it rather than silently switching paths.
    try:
        import soundfile  # noqa: F401
    except ImportError:
        pass
    else:
        raise RuntimeCompatibilityError(
            'PySoundFile is installed. Remove it so audio is decoded through '
            'the validated audioread/FFmpeg path.'
        )

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeCompatibilityError(
            'FFmpeg was not found on PATH. Build/install the minimal FFmpeg '
            '3.4.13 runtime first.'
        )
    try:
        output = subprocess.check_output(
            [ffmpeg, '-version'], stderr=subprocess.STDOUT
        ).decode('utf-8', 'replace')
    except Exception as exc:
        raise RuntimeCompatibilityError(
            'Could not run FFmpeg: {}'.format(exc)
        )

    first_line = output.splitlines()[0] if output.splitlines() else ''
    config_line = next(
        (line for line in output.splitlines() if line.startswith('configuration:')),
        '',
    )
    if '3.4.13' not in first_line:
        raise RuntimeCompatibilityError(
            'Expected FFmpeg 3.4.13; found {!r}.'.format(first_line)
        )
    if '--disable-network' not in config_line or '--disable-everything' not in config_line:
        raise RuntimeCompatibilityError(
            'FFmpeg must be the minimal build with network support and unrelated '
            'components disabled. Use the provided build script.'
        )

    return {
        'python': sys.version.split()[0],
        'packages': actual_versions,
        'ffmpeg': first_line,
    }


def _feature_stats(features, name, values):
    """Assign the official seven statistics for each feature coefficient."""
    features[name, 'mean'] = np.mean(values, axis=1)
    features[name, 'std'] = np.std(values, axis=1)
    features[name, 'skew'] = stats.skew(values, axis=1)
    features[name, 'kurtosis'] = stats.kurtosis(values, axis=1)
    features[name, 'median'] = np.median(values, axis=1)
    features[name, 'min'] = np.min(values, axis=1)
    features[name, 'max'] = np.max(values, axis=1)


def extract_fma_features(audio_path, check_runtime=True):
    """Extract 518 official FMA features from a complete MP3 or WAV file.

    Audio is loaded in mono at its native sample rate, matching the official
    ``librosa.load(filepath, sr=None, mono=True)`` call. No crop or fixed-length
    window is applied. The returned float32 Series uses the official sorted
    three-level feature index.

    ``check_runtime`` is intended only for controlled parity tests. Normal use
    should leave it enabled so a different Librosa or FFmpeg build cannot
    silently produce a non-matching vector.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise IOError('Audio file not found: {}'.format(path))

    if check_runtime:
        verify_legacy_runtime()

    features = pd.Series(
        index=fma_feature_columns(),
        dtype=np.float32,
        name=path.stem,
    )

    try:
        # Match the official extractor: Librosa warnings are treated as errors.
        with warnings.catch_warnings():
            warnings.filterwarnings('error', module='librosa')

            with timed_stage('primary_audio_loading'):
                x, sr = librosa.load(str(path), sr=None, mono=True)
            if x.ndim != 1 or x.size == 0:
                raise ValueError('Audio did not decode to a non-empty mono signal.')

            with timed_stage('primary_518_feature_math'):
                f = librosa.feature.zero_crossing_rate(
                    x, frame_length=2048, hop_length=512
                )
                _feature_stats(features, 'zcr', f)

                cqt = np.abs(
                    librosa.cqt(
                        x,
                        sr=sr,
                        hop_length=512,
                        bins_per_octave=12,
                        n_bins=7 * 12,
                        tuning=None,
                    )
                )
                if cqt.shape[0] != 7 * 12:
                    raise RuntimeError('Expected 84 CQT bins; got {}.'.format(cqt.shape[0]))
                if not (np.ceil(len(x) / 512.0) <= cqt.shape[1] <=
                        np.ceil(len(x) / 512.0) + 1):
                    raise RuntimeError('Unexpected CQT frame count: {}.'.format(cqt.shape[1]))

                f = librosa.feature.chroma_cqt(C=cqt, n_chroma=12, n_octaves=7)
                _feature_stats(features, 'chroma_cqt', f)
                f = librosa.feature.chroma_cens(C=cqt, n_chroma=12, n_octaves=7)
                _feature_stats(features, 'chroma_cens', f)
                _feature_stats(features, 'tonnetz', librosa.feature.tonnetz(chroma=f))
                del cqt

                stft = np.abs(librosa.stft(x, n_fft=2048, hop_length=512))
                if stft.shape[0] != 1 + 2048 // 2:
                    raise RuntimeError('Unexpected STFT bin count: {}.'.format(stft.shape[0]))
                if not (np.ceil(len(x) / 512.0) <= stft.shape[1] <=
                        np.ceil(len(x) / 512.0) + 1):
                    raise RuntimeError('Unexpected STFT frame count: {}.'.format(stft.shape[1]))
                del x

                f = librosa.feature.chroma_stft(S=stft ** 2, n_chroma=12)
                _feature_stats(features, 'chroma_stft', f)
                f = librosa.feature.rmse(S=stft)
                _feature_stats(features, 'rmse', f)
                f = librosa.feature.spectral_centroid(S=stft)
                _feature_stats(features, 'spectral_centroid', f)
                f = librosa.feature.spectral_bandwidth(S=stft)
                _feature_stats(features, 'spectral_bandwidth', f)
                f = librosa.feature.spectral_contrast(S=stft, n_bands=6)
                _feature_stats(features, 'spectral_contrast', f)
                f = librosa.feature.spectral_rolloff(S=stft)
                _feature_stats(features, 'spectral_rolloff', f)

                mel = librosa.feature.melspectrogram(sr=sr, S=stft ** 2)
                del stft
                f = librosa.feature.mfcc(
                    S=librosa.power_to_db(mel), n_mfcc=20
                )
                _feature_stats(features, 'mfcc', f)

    except Exception as exc:
        raise RuntimeError(
            'FMA feature extraction failed for {}: {}'.format(path, exc)
        )

    expected = fma_feature_columns()
    if len(features) != 518 or list(features.index) != list(expected):
        raise RuntimeError('Extractor did not produce the official 518-column order.')
    if not np.isfinite(features.values).all():
        raise RuntimeError('Extraction produced NaN or infinite values.')

    return features.astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Extract the official 518 FMA features from a full audio file.'
    )
    parser.add_argument('audio_path', help='Input MP3 or PCM WAV file')
    parser.add_argument(
        '--output',
        help='Optional CSV path. The output uses the official three-row feature header.',
    )
    args = parser.parse_args(argv)

    result = extract_fma_features(args.audio_path)
    if args.output:
        frame = pd.DataFrame(
            [result.values],
            columns=result.index,
            index=pd.Index([Path(args.audio_path).stem], name='track_id'),
        )
        frame.to_csv(args.output, float_format='%.10e')
        print('Wrote {} features to {}'.format(result.size, args.output))
    else:
        print('Extracted {} features from {}'.format(result.size, args.audio_path))
        print('Librosa {}; FFmpeg 3.4.13; full-track mode'.format(librosa.__version__))


if __name__ == '__main__':
    main()
