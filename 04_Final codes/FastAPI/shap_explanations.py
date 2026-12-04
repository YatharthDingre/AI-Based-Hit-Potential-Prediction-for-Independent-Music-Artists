"""Neutral, fixed-rule SHAP notes for the frozen 410-feature model.

The service explains the already-produced model estimate. It never fits or
re-trains a model and never turns a SHAP sign into advice to change audio.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


GLOBAL_TOP20_MIN = 0.80
LOCAL_FEATURE_TOP_K = 5
GROUP_TOP_K = 2
SIGN_CONSISTENCY_MIN = 5.0 / 6.0
SHAP_ADD_VALUE_TOLERANCE = 1e-4

FAMILY_PREFIXES = {
    "Pitch-class profile — CQT chroma": "chroma_cqt_",
    "Pitch-class profile — STFT chroma": "chroma_stft_",
    "Tonal relationships — Tonnetz": "tonnetz_",
    "Timbre / spectral envelope — MFCC": "mfcc_",
    "Spectral contrast — bandwise": "spectral_contrast_",
    "Frame energy — RMSE": "rmse_",
    "Waveform sign changes — ZCR": "zcr_",
    "Spectral centroid — brightness proxy": "spectral_centroid_",
    "Spectral bandwidth — spread": "spectral_bandwidth_",
    "Spectral rolloff — upper-spectrum distribution": "spectral_rolloff_",
}

FAMILY_DISPLAY_NAMES = {
    "Pitch-class profile — CQT chroma": "CQT chroma pattern",
    "Pitch-class profile — STFT chroma": "STFT chroma pattern",
    "Tonal relationships — Tonnetz": "Tonal relationships (Tonnetz)",
    "Timbre / spectral envelope — MFCC": "Timbre features (MFCC)",
    "Spectral contrast — bandwise": "Spectral contrast",
    "Frame energy — RMSE": "Frame-energy features (RMSE)",
    "Waveform sign changes — ZCR": "Waveform sign-change features (ZCR)",
    "Spectral centroid — brightness proxy": "Spectral centroid",
    "Spectral bandwidth — spread": "Spectral bandwidth",
    "Spectral rolloff — upper-spectrum distribution": "Spectral rolloff",
}

POSITIVE_NOTE_TEMPLATE = (
    "Model note — {family}: A measurement in this feature family was outside the middle 80% "
    "of the model’s FMA reference tracks. This helps explain the model’s estimate of future "
    "listen potential; it is not advice to change the sound and does not promise future plays."
)
NO_SUGGESTION_MESSAGE = (
    "No suggestion: We did not find a clear, stable feature pattern to comment on for this track. "
    "The estimate represents future listen potential and is not a guarantee of future plays."
)
EXPLANATION_UNAVAILABLE_MESSAGE = (
    "A prediction was produced, but a SHAP explanation is unavailable for this upload."
)


def percentile_tail(value: float, p10: float, p90: float, iqr: float) -> Optional[str]:
    """Return an inclusive raw-value tail label; zero-IQR features are never tails."""
    if not all(np.isfinite([value, p10, p90, iqr])) or iqr <= 0.0:
        return None
    if p90 < p10:
        raise ValueError("Reference p90 is lower than p10")
    if value <= p10:
        return "below"
    if value >= p90:
        return "above"
    return None


def _sign_agreement(values: np.ndarray) -> float:
    """Fraction of background runs agreeing with the majority non-zero sign."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    positive = int((values > 1e-12).sum())
    negative = int((values < -1e-12).sum())
    return float(max(positive, negative) / len(values)) if len(values) else 0.0


def _prepare_reference_rows(reference: pd.DataFrame, feature_columns: Sequence[str]):
    """Cache fixed scalar lookups without changing percentile or clipping rules."""
    rows = []
    for feature in feature_columns:
        row = reference.loc[feature]
        has_clip = bool(row["has_saved_kurtosis_clip"])
        rows.append((
            float(row["dev_p10"]), float(row["dev_p90"]), float(row["dev_iqr"]),
            has_clip,
            float(row["saved_clip_lower"]) if has_clip else None,
            float(row["saved_clip_upper"]) if has_clip else None,
        ))
    return tuple(rows)


def evaluate_balanced_rule(
    raw_values: np.ndarray,
    shap_by_background: np.ndarray,
    feature_columns: Sequence[str],
    reference: pd.DataFrame,
    stable_top20_frequency: np.ndarray,
    family_cutoffs: Dict[str, float],
    family_indices: Dict[str, np.ndarray],
    reference_rows=None,
) -> Dict[str, Any]:
    """Apply the validated balanced note gate to one whole-track feature row."""
    raw_values = np.asarray(raw_values, dtype=np.float64).reshape(-1)
    shap_by_background = np.asarray(shap_by_background, dtype=np.float64)
    feature_columns = list(feature_columns)
    n_features = len(feature_columns)
    if raw_values.shape != (n_features,):
        raise ValueError("Raw feature row does not match the saved feature order")
    if shap_by_background.ndim != 2 or shap_by_background.shape[1] != n_features:
        raise ValueError("SHAP array must have shape (backgrounds, 410 features)")
    if shap_by_background.shape[0] != 6:
        raise ValueError("The balanced rule requires its six fixed background explanations")
    if not np.isfinite(raw_values).all() or not np.isfinite(shap_by_background).all():
        raise ValueError("Raw features or SHAP values contain non-finite values")
    if list(reference.index) != feature_columns:
        raise ValueError("Raw reference feature order does not match the model feature order")
    if stable_top20_frequency.shape != (n_features,):
        raise ValueError("Stable-feature frequency table does not match the model feature count")

    mean_abs_local = np.abs(shap_by_background).mean(axis=0)
    signed_mean_local = shap_by_background.mean(axis=0)
    local_ranks = pd.Series(mean_abs_local).rank(ascending=False, method="min").to_numpy(dtype=int)
    feature_sign_consistency = np.asarray(
        [_sign_agreement(shap_by_background[:, i]) for i in range(n_features)],
        dtype=np.float64,
    )

    raw_tails: List[Optional[str]] = []
    raw_is_clipped = np.zeros(n_features, dtype=bool)
    if reference_rows is None:
        reference_rows = _prepare_reference_rows(reference, feature_columns)
    for i, (p10, p90, iqr, has_clip, low_clip, high_clip) in enumerate(reference_rows):
        raw_tails.append(percentile_tail(raw_values[i], p10, p90, iqr))
        if has_clip:
            if not np.isfinite([low_clip, high_clip]).all():
                raise ValueError("A saved kurtosis clipping limit is missing or non-finite")
            raw_is_clipped[i] = raw_values[i] < low_clip or raw_values[i] > high_clip

    feature_candidate = (
        (np.asarray(stable_top20_frequency, dtype=np.float64) >= GLOBAL_TOP20_MIN)
        & (local_ranks <= LOCAL_FEATURE_TOP_K)
        & (feature_sign_consistency >= SIGN_CONSISTENCY_MIN)
        & np.asarray([tail is not None for tail in raw_tails], dtype=bool)
        & ~raw_is_clipped
    )

    family_names = list(FAMILY_PREFIXES)
    group_values = np.empty((6, len(family_names)), dtype=np.float64)
    for family_i, family in enumerate(family_names):
        indices = family_indices[family]
        if indices.size == 0:
            raise ValueError("A feature family has no mapped columns: {}".format(family))
        group_values[:, family_i] = shap_by_background[:, indices].sum(axis=1)
    group_mean = group_values.mean(axis=0)
    group_sign_consistency = np.asarray(
        [_sign_agreement(group_values[:, i]) for i in range(len(family_names))],
        dtype=np.float64,
    )
    group_ranks = pd.Series(np.abs(group_mean)).rank(ascending=False, method="min").to_numpy(dtype=int)

    candidates: List[Dict[str, Any]] = []
    for family_i, family in enumerate(family_names):
        indices = family_indices[family]
        family_ok = (
            group_ranks[family_i] <= GROUP_TOP_K
            and group_sign_consistency[family_i] >= SIGN_CONSISTENCY_MIN
            and abs(float(group_mean[family_i])) >= float(family_cutoffs[family])
        )
        if not family_ok:
            continue
        for feature_i in indices:
            if feature_candidate[feature_i]:
                candidates.append({
                    "feature_index": int(feature_i),
                    "family": family,
                    "local_abs_shap": float(mean_abs_local[feature_i]),
                    "local_signed_shap": float(signed_mean_local[feature_i]),
                    "raw_tail": raw_tails[feature_i],
                })

    if not candidates:
        return {
            "status": "no_suggestion",
            "feature_family": None,
            "message": NO_SUGGESTION_MESSAGE,
        }

    # Keep the Stage 6 selection policy: show one family, associated with the
    # eligible feature having the largest absolute mean local SHAP contribution.
    best = max(candidates, key=lambda row: row["local_abs_shap"])
    family_label = FAMILY_DISPLAY_NAMES[best["family"]]
    return {
        "status": "model_note",
        "feature_family": family_label,
        "message": POSITIVE_NOTE_TEMPLATE.format(family=family_label),
    }


class SHAPExplanationService:
    """Load the frozen Stage 7 assets and explain one model input at a time."""

    def __init__(
        self,
        model: Any,
        feature_columns: Sequence[str],
        asset_dir: Path,
        explainer_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.model = model
        self.feature_columns = list(feature_columns)
        self.asset_dir = Path(asset_dir)
        if len(self.feature_columns) != 410 or len(set(self.feature_columns)) != 410:
            raise ValueError("SHAP assets require the authoritative 410-feature order")
        if int(getattr(model, "n_features_in_", -1)) != 410:
            raise ValueError("The saved model must expect exactly 410 features")

        required = [
            "shap_asset_manifest.json",
            "shap_feature_columns.json",
            "shap_inference_backgrounds.npz",
            "shap_raw_feature_reference.csv",
            "shap_fixed_family_cutoffs.csv",
            "shap_feature_rank_stability.csv",
        ]
        for name in required:
            if not (self.asset_dir / name).is_file():
                raise FileNotFoundError("Missing SHAP inference asset: {}".format(self.asset_dir / name))

        with (self.asset_dir / "shap_asset_manifest.json").open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        if int(manifest.get("feature_count", -1)) != 410:
            raise ValueError("SHAP asset manifest feature_count is not 410")
        if manifest.get("shap_output_scale") != "log1p model-output scale; not raw listener-count changes":
            raise ValueError("SHAP asset scale metadata is unexpected")

        with (self.asset_dir / "shap_feature_columns.json").open("r", encoding="utf-8") as file:
            asset_columns = json.load(file)
        if asset_columns != self.feature_columns:
            raise ValueError("SHAP feature order does not match the frozen model feature order")

        self.reference = pd.read_csv(self.asset_dir / "shap_raw_feature_reference.csv")
        if "feature" not in self.reference or self.reference["feature"].duplicated().any():
            raise ValueError("Raw feature reference is missing names or contains duplicate rows")
        self.reference = self.reference.set_index("feature").reindex(self.feature_columns)
        required_reference_columns = ["dev_p10", "dev_p90", "dev_iqr", "has_saved_kurtosis_clip"]
        if self.reference[required_reference_columns].isna().any().any():
            raise ValueError("Raw feature reference is missing percentile/IQR values for a model feature")
        clip_mask = self.reference["has_saved_kurtosis_clip"].astype(bool).to_numpy()
        clip_bounds = self.reference[["saved_clip_lower", "saved_clip_upper"]].to_numpy(dtype=np.float64)
        if not np.isfinite(clip_bounds[clip_mask]).all():
            raise ValueError("Saved kurtosis clipping limits are incomplete or non-finite")

        stability = pd.read_csv(self.asset_dir / "shap_feature_rank_stability.csv")
        if "feature" not in stability or stability["feature"].duplicated().any():
            raise ValueError("Stable-feature table is missing names or contains duplicate rows")
        self.stable_top20_frequency = (
            stability.set_index("feature")["top20_frequency"].reindex(self.feature_columns).to_numpy(dtype=np.float64)
        )
        if not np.isfinite(self.stable_top20_frequency).all():
            raise ValueError("Stable top-20 feature frequencies are incomplete")

        cutoffs = pd.read_csv(self.asset_dir / "shap_fixed_family_cutoffs.csv")
        if "family" not in cutoffs or cutoffs["family"].duplicated().any():
            raise ValueError("Fixed family cutoff table is missing names or contains duplicates")
        self.family_cutoffs = cutoffs.set_index("family")[
            "fixed_abs_net_group_shap_p75_log_scale"
        ].to_dict()
        if set(self.family_cutoffs) != set(FAMILY_PREFIXES):
            raise ValueError("Fixed family cutoff table does not match the ten mapped families")
        if not np.isfinite(list(self.family_cutoffs.values())).all():
            raise ValueError("Fixed family cutoffs contain non-finite values")

        self.family_indices = {
            family: np.asarray(
                [i for i, name in enumerate(self.feature_columns) if name.startswith(prefix)],
                dtype=int,
            )
            for family, prefix in FAMILY_PREFIXES.items()
        }
        if sum(len(indices) for indices in self.family_indices.values()) != 410:
            raise ValueError("Feature-family mapping does not cover exactly the 410 model features")

        # All reference assets and scalar lookups are initialized once per service.
        # explain() performs no file reads and reuses the six constructed explainers.
        self.reference_rows = _prepare_reference_rows(self.reference, self.feature_columns)

        if explainer_factory is None:
            try:
                import shap
            except ImportError as exc:
                raise RuntimeError("Install the validated SHAP dependency before starting FastAPI") from exc
            explainer_factory = shap.TreeExplainer

        background_path = self.asset_dir / "shap_inference_backgrounds.npz"
        with np.load(background_path, allow_pickle=False) as saved:
            backgrounds = {name: saved[name].astype(np.float32, copy=True) for name in saved.files}
        background_metadata = manifest.get("background_arrays", [])
        if len(background_metadata) != 6:
            raise ValueError("Expected six fixed Stage 7 background designs")
        self.explainers: List[Tuple[str, Any]] = []
        for item in background_metadata:
            name = str(item["background_name"])
            key = str(item["npz_key"])
            if key not in backgrounds:
                raise ValueError("Missing background array {}".format(key))
            background = backgrounds[key]
            if background.ndim != 2 or background.shape[1] != 410:
                raise ValueError("Background {} does not have 410 columns".format(name))
            if background.shape[0] != int(item["size"]) or not np.isfinite(background).all():
                raise ValueError("Background {} has wrong size or non-finite values".format(name))
            self.explainers.append((name, explainer_factory(
                model,
                data=background,
                feature_perturbation="interventional",
                model_output="raw",
            )))
        if len(self.explainers) != 6:
            raise ValueError("Exactly six fixed background explainers are required")

    def explain(self, raw_features: Any, model_input: np.ndarray) -> Dict[str, Any]:
        """Return a neutral family-level note or no-suggestion fallback."""
        if isinstance(raw_features, pd.DataFrame):
            if list(raw_features.columns) != self.feature_columns or raw_features.shape != (1, 410):
                raise ValueError("Raw feature row is not the exact saved 410-column order")
            raw_values = raw_features.to_numpy(dtype=np.float64).reshape(-1)
        elif isinstance(raw_features, pd.Series):
            if list(raw_features.index) != self.feature_columns:
                raise ValueError("Raw feature Series is not in the exact saved feature order")
            raw_values = raw_features.to_numpy(dtype=np.float64).reshape(-1)
        else:
            raw_values = np.asarray(raw_features, dtype=np.float64).reshape(-1)
            if raw_values.shape != (410,):
                raise ValueError("Raw feature row must contain exactly 410 values")

        x = np.asarray(model_input, dtype=np.float32)
        if x.shape != (1, 410) or not np.isfinite(x).all():
            raise ValueError("Transformed model input must be one finite 410-feature row")
        if not np.isfinite(raw_values).all():
            raise ValueError("Raw feature row contains NaN or infinite values")

        prediction = float(np.asarray(self.model.predict(x), dtype=np.float64).reshape(-1)[0])
        shap_rows = []
        for background_name, explainer in self.explainers:
            result = explainer(x)
            values = np.asarray(result.values, dtype=np.float64)
            if values.ndim == 3 and values.shape[-1] == 1:
                values = values[:, :, 0]
            if values.shape != (1, 410) or not np.isfinite(values).all():
                raise ValueError("SHAP returned an invalid explanation for {}".format(background_name))
            bases = np.asarray(result.base_values, dtype=np.float64).reshape(-1)
            if bases.size != 1 or not np.isfinite(bases[0]):
                raise ValueError("SHAP returned an invalid baseline for {}".format(background_name))
            base = float(bases[0])
            reconstructed = base + float(values.sum())
            if not np.isclose(reconstructed, prediction, rtol=SHAP_ADD_VALUE_TOLERANCE,
                              atol=SHAP_ADD_VALUE_TOLERANCE):
                raise ValueError("SHAP additivity check failed for {}".format(background_name))
            shap_rows.append(values[0])

        return evaluate_balanced_rule(
            raw_values=raw_values,
            shap_by_background=np.stack(shap_rows, axis=0),
            feature_columns=self.feature_columns,
            reference=self.reference,
            stable_top20_frequency=self.stable_top20_frequency,
            family_cutoffs=self.family_cutoffs,
            family_indices=self.family_indices,
            reference_rows=self.reference_rows,
        )
