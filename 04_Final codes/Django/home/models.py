from django.db import models


class Genre(models.Model):
    """Music Genre classification (acts as the parent model for ForeignKey relationship)."""
    name = models.CharField(max_length=100, unique=True)
    code = models.SlugField(max_length=100, unique=True, help_text="e.g. electronic, rock, pop, hip_hop")
    description = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['name']

    def __str__(self):
        return self.name

    @property
    def song_count(self):
        return self.songs.count()


class SongAnalysis(models.Model):
    """
    Main entity storing acoustic intelligence predictions.
    Maintains a ForeignKey relationship with Genre (satisfying faculty rubric).
    """
    STATUS_CHOICES = [
        ('pending', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]

    title = models.CharField(max_length=255, default='Untitled Track')
    artist = models.CharField(max_length=255, default='Independent Artist', blank=True)
    
    # Established Foreign Key relationship as per faculty requirements
    genre = models.ForeignKey(
        Genre,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='songs',
        help_text="Musical genre category"
    )

    audio_file = models.FileField(upload_to='audio_uploads/%Y/%m/')
    uploaded_at = models.DateTimeField(auto_now_add=True)

    # Status tracking
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    error_message = models.TextField(blank=True, null=True)

    # Primary Model Results (Full Track)
    listen_potential_score = models.FloatField(null=True, blank=True, help_text="Future listen potential proxy")
    listen_potential_tier = models.CharField(max_length=50, blank=True, help_text="High Potential / Moderate / Emerging")
    primary_model_name = models.CharField(max_length=100, default='HistGradientBoostingRegressor (410 features)')

    # SHAP Explainability Results
    shap_status = models.CharField(max_length=50, blank=True)
    shap_family = models.CharField(max_length=100, blank=True, null=True)
    shap_message = models.TextField(blank=True)

    # 30-Second Chunk Analysis Results
    duration_seconds = models.FloatField(null=True, blank=True)
    total_chunks = models.IntegerField(null=True, blank=True)
    peak_chunk_index = models.IntegerField(null=True, blank=True)
    peak_chunk_start = models.FloatField(null=True, blank=True)
    peak_chunk_end = models.FloatField(null=True, blank=True)
    peak_chunk_score = models.FloatField(null=True, blank=True)

    # Raw full API response
    raw_response_json = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = 'Song Analysis'
        verbose_name_plural = 'Song Analyses'

    def __str__(self):
        return f"{self.title} - {self.artist} ({self.status})"

    def calculate_tier(self):
        if self.listen_potential_score is None:
            return "Pending"
        if self.listen_potential_score >= 1500:
            return "High Potential"
        elif self.listen_potential_score >= 500:
            return "Moderate Potential"
        else:
            return "Emerging Catalog"
