from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.http import JsonResponse
from django.db.models import Q
from django.views.decorators.csrf import csrf_exempt
from rest_framework import viewsets, filters

from .models import Genre, SongAnalysis
from .serializers import GenreSerializer, SongAnalysisSerializer
from .forms import SongUploadForm, SongEditForm
from .services import analyze_song_with_fastapi, check_fastapi_health


# ===========================================================================
# 1. REST API ViewSets (DRF CRUD operations using DefaultRouter)
# ===========================================================================
class GenreViewSet(viewsets.ModelViewSet):
    """
    API endpoint that allows genres to be viewed or edited.
    Provides standard CRUD: list, retrieve, create, update, delete.
    """
    queryset = Genre.objects.all()
    serializer_class = GenreSerializer
    filter_backends = [filters.SearchFilter]
    search_fields = ['name', 'code']


class SongAnalysisViewSet(viewsets.ModelViewSet):
    """
    API endpoint that allows song analyses to be viewed, created, or deleted.
    Explicitly uses select_related('genre') to optimize SQL queries.
    """
    queryset = SongAnalysis.objects.select_related('genre').all()
    serializer_class = SongAnalysisSerializer
    filter_backends = [filters.SearchFilter]
    search_fields = ['title', 'artist', 'genre__name']


# ===========================================================================
# 2. HTML Views (Full CRUD: List, Add/Upload, View Detail, Edit, Delete)
# ===========================================================================
def song_list_view(request):
    """
    Landing Page & Unified Workspace:
    Combines the clean, minimal audio upload & player workspace at the top
    with the searchable Genre taxonomy catalog & CRUD table below.
    """
    selected_genre_id = request.GET.get('genre')
    search_query = request.GET.get('q', '').strip()

    songs = SongAnalysis.objects.select_related('genre').all()

    if selected_genre_id:
        songs = songs.filter(genre_id=selected_genre_id)

    if search_query:
        songs = songs.filter(
            Q(title__icontains=search_query) |
            Q(artist__icontains=search_query) |
            Q(genre__name__icontains=search_query)
        )

    genres = Genre.objects.all()
    fastapi_status = check_fastapi_health()

    return render(request, 'home/song_list.html', {
        'songs': songs,
        'genres': genres,
        'selected_genre_id': int(selected_genre_id) if selected_genre_id and selected_genre_id.isdigit() else None,
        'search_query': search_query,
        'total_count': songs.count(),
        'fastapi_status': fastapi_status,
    })


@csrf_exempt
def analyze_audio_api(request):
    """
    Asynchronous Analysis Endpoint:
    Receives an audio file from the landing page, creates a persistent SongAnalysis record,
    triggers FastAPI 410-feature extraction & TreeSHAP, and returns the full report JSON
    so the page can smoothly render results box-by-box with the Podtalk animation.
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST request required'}, status=405)

    audio_file = request.FILES.get('file') or request.FILES.get('audio_file')
    if not audio_file:
        return JsonResponse({'error': 'No audio file provided. Please select an MP3 or WAV.'}, status=400)

    title = request.POST.get('title', '').strip()
    if not title:
        title = audio_file.name.rsplit('.', 1)[0].replace('_', ' ')

    artist = request.POST.get('artist', '').strip() or 'Unknown Artist'
    genre_id = request.POST.get('genre', '').strip()
    if len(title) > 255 or len(artist) > 255:
        return JsonResponse({'error': 'Title and artist must each be at most 255 characters.'}, status=400)
    if genre_id and (not genre_id.isdigit() or not Genre.objects.filter(pk=int(genre_id)).exists()):
        return JsonResponse({'error': 'Please choose a valid genre.'}, status=400)

    analysis = SongAnalysis(
        title=title,
        artist=artist,
        audio_file=audio_file
    )
    if genre_id and str(genre_id).isdigit():
        analysis.genre_id = int(genre_id)
    analysis.save()

    # Trigger FastAPI inference pipeline
    success = analyze_song_with_fastapi(analysis)

    if success and analysis.raw_response_json:
        response_payload = {
            **analysis.raw_response_json,
            'status': 'success',
            'song_id': analysis.pk,
            'title': analysis.title,
            'artist': analysis.artist,
            'genre': analysis.genre.name if analysis.genre else 'Unassigned',
            'listen_potential_score': analysis.listen_potential_score,
            'listen_potential_tier': analysis.listen_potential_tier
        }
        return JsonResponse(response_payload)
    else:
        return JsonResponse({
            'status': 'error',
            'detail': analysis.error_message or 'Analysis could not finish. Please check the backend log.'
        }, status=502)


def song_upload_view(request):
    """Dedicated upload page."""
    fastapi_status = check_fastapi_health()

    if request.method == 'POST':
        form = SongUploadForm(request.POST, request.FILES)
        if form.is_valid():
            analysis = form.save(commit=False)
            if not analysis.title.strip():
                analysis.title = request.FILES['audio_file'].name.rsplit('.', 1)[0].replace('_', ' ')
            analysis.save()

            success = analyze_song_with_fastapi(analysis)
            if success:
                messages.success(request, f"Successfully analyzed '{analysis.title}'!")
            else:
                messages.error(request, f"Analysis failed: {analysis.error_message}")
            return redirect('song_detail', pk=analysis.pk)
    else:
        form = SongUploadForm()

    return render(request, 'home/song_upload.html', {
        'form': form,
        'fastapi_status': fastapi_status,
    })


def song_detail_view(request, pk):
    """View detailed prediction dashboard (Hero score, SHAP, and 30s chunks)."""
    song = get_object_or_404(SongAnalysis.objects.select_related('genre'), pk=pk)

    chunks_list = []
    max_score = 0.0
    if song.raw_response_json:
        chunk_data = song.raw_response_json.get('chunk_prediction', {})
        raw_chunks = chunk_data.get('chunks', [])
        if raw_chunks:
            scores = [c.get('estimated_parent_log_listens_from_chunk', 0.0) for c in raw_chunks]
            max_score = max(scores) if scores else 1.0
            min_score = min(scores) if scores else 0.0
            score_range = max(max_score - min_score, 0.5)

            for c in raw_chunks:
                score = c.get('estimated_parent_log_listens_from_chunk', 0.0)
                height_pct = 25 + int(((score - min_score) / score_range) * 75) if score_range > 0 else 50
                is_peak = (c.get('chunk_index') == song.peak_chunk_index)
                chunks_list.append({
                    'index': c.get('chunk_index'),
                    'start_sec': c.get('start_sec'),
                    'end_sec': c.get('end_sec'),
                    'score': score,
                    'proxy': c.get('estimated_parent_listens_proxy'),
                    'height_pct': height_pct,
                    'is_peak': is_peak,
                })

    return render(request, 'home/song_detail.html', {
        'song': song,
        'chunks_list': chunks_list,
        'max_score': max_score,
    })


def song_edit_view(request, pk):
    """Edit track details (Title, Artist, Genre)."""
    song = get_object_or_404(SongAnalysis, pk=pk)
    if request.method == 'POST':
        form = SongEditForm(request.POST, instance=song)
        if form.is_valid():
            form.save()
            messages.success(request, f"Updated track details for '{song.title}'.")
            return redirect('song_detail', pk=song.pk)
    else:
        form = SongEditForm(instance=song)

    return render(request, 'home/song_edit.html', {
        'form': form,
        'song': song,
    })


def song_delete_view(request, pk):
    """Delete track analysis and audio file."""
    if request.method == 'POST':
        song = get_object_or_404(SongAnalysis, pk=pk)
        if song.audio_file:
            song.audio_file.delete(save=False)
        title = song.title
        song.delete()
        messages.success(request, f"Deleted '{title}' from catalog.")
    return redirect('song_list')


def fastapi_health_api(request):
    """Poll FastAPI backend status."""
    return JsonResponse(check_fastapi_health())
