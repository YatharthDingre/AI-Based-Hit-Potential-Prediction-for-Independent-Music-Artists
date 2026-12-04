from rest_framework import serializers
from .models import Genre, SongAnalysis


class GenreSerializer(serializers.ModelSerializer):
    song_count = serializers.IntegerField(read_only=True)

    class Meta:
        model = Genre
        fields = ['id', 'name', 'code', 'description', 'created_at', 'song_count']


class SongAnalysisSerializer(serializers.ModelSerializer):
    genre_name = serializers.CharField(source='genre.name', read_only=True)

    class Meta:
        model = SongAnalysis
        fields = [
            'id',
            'title',
            'artist',
            'genre',
            'genre_name',
            'audio_file',
            'uploaded_at',
            'status',
            'error_message',
            'listen_potential_score',
            'listen_potential_tier',
            'primary_model_name',
            'shap_status',
            'shap_family',
            'shap_message',
            'duration_seconds',
            'total_chunks',
            'peak_chunk_index',
            'peak_chunk_start',
            'peak_chunk_end',
            'peak_chunk_score',
            'raw_response_json',
        ]
        read_only_fields = [
            'uploaded_at',
            'status',
            'error_message',
            'listen_potential_score',
            'listen_potential_tier',
            'shap_status',
            'shap_family',
            'shap_message',
            'duration_seconds',
            'total_chunks',
            'peak_chunk_index',
            'peak_chunk_start',
            'peak_chunk_end',
            'peak_chunk_score',
            'raw_response_json',
        ]
