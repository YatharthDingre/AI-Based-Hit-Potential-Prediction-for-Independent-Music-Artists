from django import forms
from .models import Genre, SongAnalysis


class SongUploadForm(forms.ModelForm):
    class Meta:
        model = SongAnalysis
        fields = ['title', 'artist', 'genre', 'audio_file']
        widgets = {
            'title': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'e.g. Midnight Waves',
            }),
            'artist': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'e.g. Neon Horizon',
            }),
            'genre': forms.Select(attrs={
                'class': 'form-select',
            }),
            'audio_file': forms.FileInput(attrs={
                'class': 'form-control',
                'accept': '.mp3,.wav',
                'id': 'audio-file-input',
            }),
        }

    def clean_audio_file(self):
        file = self.cleaned_data.get('audio_file')
        if not file:
            raise forms.ValidationError("Please choose an MP3 or WAV file.")
        name = file.name.lower()
        if not (name.endswith('.mp3') or name.endswith('.wav')):
            raise forms.ValidationError("Only MP3 and WAV files are supported.")
        if file.size > 100 * 1024 * 1024:
            raise forms.ValidationError("File size exceeds 100 MB limit.")
        return file


class SongEditForm(forms.ModelForm):
    class Meta:
        model = SongAnalysis
        fields = ['title', 'artist', 'genre']
        widgets = {
            'title': forms.TextInput(attrs={'class': 'form-control'}),
            'artist': forms.TextInput(attrs={'class': 'form-control'}),
            'genre': forms.Select(attrs={'class': 'form-select'}),
        }
