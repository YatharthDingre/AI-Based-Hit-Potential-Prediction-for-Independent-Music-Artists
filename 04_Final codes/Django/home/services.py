import os
import requests
from django.conf import settings
from .models import SongAnalysis

FASTAPI_BASE_URL = getattr(settings, 'FASTAPI_BASE_URL', 'http://127.0.0.1:8000')


def check_fastapi_health() -> dict:
    """Check if the FastAPI backend microservice is online and ready."""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            return {"online": True, "details": response.json()}
        return {"online": False, "error": f"HTTP {response.status_code}"}
    except requests.exceptions.RequestException as exc:
        return {"online": False, "error": str(exc)}


def analyze_song_with_fastapi(analysis_record: SongAnalysis) -> bool:
    """
    Sends the stored audio file to the FastAPI /analyze-audio endpoint,
    parses the response, and populates the database fields.
    """
    file_path = analysis_record.audio_file.path
    if not os.path.exists(file_path):
        analysis_record.status = 'failed'
        analysis_record.error_message = "Audio file was not found on local storage."
        analysis_record.save()
        return False

    url = f"{FASTAPI_BASE_URL}/analyze-audio"

    try:
        with open(file_path, 'rb') as f:
            files = {'file': (os.path.basename(file_path), f, 'audio/mpeg' if file_path.lower().endswith('.mp3') else 'audio/wav')}
            # Audio feature extraction can take up to 2-3 minutes for large tracks
            response = requests.post(url, files=files, timeout=900)

        if response.status_code != 200:
            analysis_record.status = 'failed'
            analysis_record.error_message = f"FastAPI returned HTTP {response.status_code}: {response.text[:300]}"
            analysis_record.save()
            return False

        data = response.json()
        analysis_record.raw_response_json = data

        # 1. Parse Primary Prediction
        primary = data.get('primary_prediction', {})
        score = primary.get('estimated_listen_potential')
        if score is not None:
            analysis_record.listen_potential_score = round(float(score), 2)
            analysis_record.listen_potential_tier = analysis_record.calculate_tier()

        # 2. Parse SHAP Explanation
        shap_data = data.get('primary_shap_explanation', {})
        analysis_record.shap_status = shap_data.get('status', 'unavailable')
        analysis_record.shap_family = shap_data.get('feature_family')
        analysis_record.shap_message = shap_data.get('message', '')

        # 3. Parse Chunk Predictions
        chunk_data = data.get('chunk_prediction', {})
        analysis_record.duration_seconds = chunk_data.get('audio_duration_sec')
        chunks = chunk_data.get('chunks', [])
        analysis_record.total_chunks = len(chunks) if chunks else 1

        # Identify peak engagement 30-second window
        if chunks:
            best_chunk = max(chunks, key=lambda c: c.get('estimated_parent_log_listens_from_chunk', -999.0))
            analysis_record.peak_chunk_index = best_chunk.get('chunk_index')
            analysis_record.peak_chunk_start = best_chunk.get('start_sec')
            analysis_record.peak_chunk_end = best_chunk.get('end_sec')
            analysis_record.peak_chunk_score = best_chunk.get('estimated_parent_log_listens_from_chunk')
        elif chunk_data.get('prediction_mode') == 'single_audio':
            analysis_record.peak_chunk_index = 1
            analysis_record.peak_chunk_start = 0.0
            analysis_record.peak_chunk_end = chunk_data.get('actual_audio_duration_sec', 0.0)
            analysis_record.peak_chunk_score = chunk_data.get('estimated_parent_log_listens')

        analysis_record.status = 'completed'
        analysis_record.error_message = None
        analysis_record.save()
        return True

    except requests.exceptions.Timeout:
        analysis_record.status = 'failed'
        analysis_record.error_message = "Feature extraction and inference timed out after 15 minutes."
        analysis_record.save()
        return False
    except requests.exceptions.ConnectionError:
        analysis_record.status = 'failed'
        analysis_record.error_message = f"Could not connect to FastAPI at {FASTAPI_BASE_URL}. Ensure uvicorn main:app is running."
        analysis_record.save()
        return False
    except Exception as exc:
        analysis_record.status = 'failed'
        analysis_record.error_message = f"Unexpected processing error: {str(exc)}"
        analysis_record.save()
        return False
