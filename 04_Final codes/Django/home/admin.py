from django.contrib import admin
from .models import Genre, SongAnalysis


@admin.register(Genre)
class GenreAdmin(admin.ModelAdmin):
    list_display = ('name', 'code', 'song_count', 'created_at')
    prepopulated_fields = {'code': ('name',)}
    search_fields = ('name', 'code')


@admin.register(SongAnalysis)
class SongAnalysisAdmin(admin.ModelAdmin):
    list_display = ('title', 'artist', 'genre', 'listen_potential_score', 'listen_potential_tier', 'status', 'uploaded_at')
    list_filter = ('status', 'genre', 'listen_potential_tier', 'uploaded_at')
    search_fields = ('title', 'artist', 'genre__name')
    readonly_fields = ('uploaded_at', 'raw_response_json')
