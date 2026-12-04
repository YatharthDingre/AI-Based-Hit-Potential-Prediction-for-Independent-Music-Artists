import os
import pandas as pd
import numpy as np

# 1. Reference Data: Baseline Training Audio Features
np.random.seed(42)
n_ref = 150
reference_data = pd.DataFrame({
    'tempo_bpm': np.random.normal(120, 15, n_ref).round(1),
    'spectral_centroid': np.random.normal(2500, 400, n_ref).round(1),
    'rms_energy': np.random.normal(0.25, 0.05, n_ref).round(4),
    'chroma_mean': np.random.normal(0.45, 0.08, n_ref).round(4),
    'future_listen_potential': np.random.normal(0.70, 0.12, n_ref).round(3),
})

# 2. Current Data: Live Uploaded Songs (Simulating shift toward high-tempo, energetic EDM)
np.random.seed(101)
n_curr = 100
current_data = pd.DataFrame({
    'tempo_bpm': np.random.normal(136, 18, n_curr).round(1),       # Drifted: Faster beats
    'spectral_centroid': np.random.normal(2750, 450, n_curr).round(1), # Drifted: Brighter acoustics
    'rms_energy': np.random.normal(0.33, 0.06, n_curr).round(4),      # Drifted: Louder energy
    'chroma_mean': np.random.normal(0.46, 0.08, n_curr).round(4),      # Stable
    'future_listen_potential': np.random.normal(0.76, 0.13, n_curr).round(3),
})

print("=" * 65)
print("[*] Generating Evidently AI Data Drift & Model Monitoring Report...")
print(f"    • Reference (Training) Tracks : {len(reference_data)}")
print(f"    • Current (Production) Tracks: {len(current_data)}")
print("=" * 65)

# Import Evidently (Compatible with all versions)
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
except ImportError:
    try:
        from evidently.legacy.report import Report
        from evidently.legacy.metric_preset import DataDriftPreset, DataQualityPreset
    except ImportError:
        from evidently import Report
        from evidently.presets import DataDriftPreset, DataQualityPreset

# 3. Build Monitoring Report
report = Report(metrics=[
    DataDriftPreset(),
    DataQualityPreset(),
])

# 4. Run calculation comparing Reference vs Current audio features
report.run(reference_data=reference_data, current_data=current_data)

# 5. Save the standalone interactive HTML dashboard
output_file = "evidently_report.html"
report.save_html(output_file)

print("=" * 65)
print(f"[SUCCESS] Evidently report generated successfully: '{output_file}'")
print("👉 To view in Safari, run: open evidently_report.html")
print("=" * 65)