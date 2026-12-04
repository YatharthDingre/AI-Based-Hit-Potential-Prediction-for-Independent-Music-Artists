/**
 * Dynamic Interactions & REST API Integration
 * Fulfills Faculty Requirement #5 & #6
 */
document.addEventListener('DOMContentLoaded', function() {
  console.log("Acoustic AI Portal Loaded");

  // 1. Client-Side Real-Time Search Filter
  const liveSearch = document.getElementById('live-search-input');
  if (liveSearch) {
    liveSearch.addEventListener('input', function(e) {
      const query = e.target.value.toLowerCase();
      const rows = document.querySelectorAll('.song-row');
      rows.forEach(row => {
        const rowText = row.innerText.toLowerCase();
        row.style.display = rowText.includes(query) ? '' : 'none';
      });
    });
  }

  // 2. Client-Side Audio File Validation
  const audioInput = document.getElementById('audio-file-input');
  if (audioInput) {
    audioInput.addEventListener('change', function(e) {
      const file = e.target.files[0];
      if (file) {
        const validExtensions = ['.mp3', '.wav'];
        const fileName = file.name.toLowerCase();
        const isValidExt = validExtensions.some(ext => fileName.endsWith(ext));

        if (!isValidExt) {
          alert('Invalid file format! Please upload an MP3 or WAV audio file.');
          audioInput.value = '';
          return;
        }

        // 100 MB Limit Check
        const maxBytes = 100 * 1024 * 1024;
        if (file.size > maxBytes) {
          alert('File size exceeds 100 MB limit. Please choose a smaller track.');
          audioInput.value = '';
          return;
        }
      }
    });
  }

  // 3. Quick Fetch Example to verify REST API via JavaScript
  fetch('/api/songs/')
    .then(res => res.json())
    .then(data => {
      console.log(`[REST API] Successfully connected. Found ${data.count || (data.results ? data.results.length : 0)} songs in database.`);
    })
    .catch(err => console.debug("[REST API] Offline or not yet queried:", err));
});
