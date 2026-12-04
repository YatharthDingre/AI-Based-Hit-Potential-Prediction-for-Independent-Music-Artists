/* Music analysis workspace. No libraries, build step, model changes or embedded colors. */
(() => {
  'use strict';
  const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const formatNumber = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
  const formatLog = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const errorCopy = {
    400: 'This file is empty or the upload could not be read. Choose an MP3 or WAV.',
    413: 'Choose a file no larger than 100 MiB (104,857,600 bytes).',
    415: 'Only MP3 and WAV files are supported.',
    422: 'This audio could not be analyzed. Try exporting a new MP3 or PCM WAV.',
    500: 'The analysis service could not finish. Your local audio is still available. You can retry.',
    502: 'The audio analysis worker could not finish. Your local audio is still available. You can retry.',
    503: 'The analysis service is not ready. Your local audio is still available. Try again later.',
    504: 'Analysis exceeded the processing limit. Your local audio is still available. You can retry or choose another file.'
  };
  function timeLabel(seconds, precise = false) {
    if (!finite(seconds) || seconds < 0) return '—';
    if (precise) seconds = Math.round(seconds * 100) / 100;
    const total = Math.floor(seconds);
    const minutes = Math.floor(total / 60);
    const remainder = total % 60;
    const fraction = precise && Math.abs(seconds - total) > .009
      ? (seconds - total).toFixed(2).slice(1) : '';
    return `${minutes}:${String(remainder).padStart(2, '0')}${fraction}`;
  }
  function validateFile(file) {
    if (!file) return { code: 400, message: 'Choose one MP3 or WAV file.' };
    if (file.size === 0) return { code: 400, message: 'This file is empty. Choose an MP3 or WAV.' };
    if (file.size > MAX_UPLOAD_BYTES) return { code: 413, message: errorCopy[413] };
    if (!/\.(mp3|wav)$/i.test(file.name)) return { code: 415, message: errorCopy[415] };
    return null;
  }
  function normalizeChunks(data) {
    if (!data || typeof data !== 'object') return { windows: [], reason: 'Chunk analysis was not returned.' };
    if (!finite(data.audio_duration_sec) || data.audio_duration_sec <= 0) return { windows: [], reason: 'Chunk duration is unavailable.' };
    let windows;
    const duration = data.audio_duration_sec;
    if (data.prediction_mode === 'single_audio') {
      windows = [{ start: 0, end: duration, duration: data.actual_audio_duration_sec,
        score: data.estimated_parent_log_listens, proxy: data.estimated_parent_listens_proxy,
        windowSeconds: data.model_window_sec }];
    } else if (data.prediction_mode === 'chunked' && Array.isArray(data.chunks) && data.chunks.length) {
      windows = data.chunks.map(chunk => ({ start: chunk.start_sec, end: chunk.end_sec,
        duration: chunk.actual_audio_duration_sec, score: chunk.estimated_parent_log_listens_from_chunk,
        proxy: chunk.estimated_parent_listens_proxy, windowSeconds: chunk.model_window_sec }));
    } else return { windows: [], reason: 'The chunk response could not be displayed.' };
    let previousEnd = 0;
    for (const window of windows) {
      if (![window.start, window.end, window.score].every(finite) || window.start < 0 ||
          window.end <= window.start || window.start < previousEnd - .001 || window.end > duration + .05) {
        return { windows: [], reason: 'The returned chunk timestamps or scores are invalid. The whole-track estimate is still shown.' };
      }
      window.duration = finite(window.duration) ? window.duration : window.end - window.start;
      window.windowSeconds = finite(window.windowSeconds) ? window.windowSeconds : 30;
      window.padded = window.duration < window.windowSeconds - .005;
      previousEnd = window.end;
    }
    return { windows, duration, mode: data.prediction_mode, mean: finite(data.mean_chunk_log_score_proxy) ? data.mean_chunk_log_score_proxy : null };
  }
  function normalizeReport(data, mode) {
    if (!data || data.status !== 'success') throw new Error('The server did not return a successful analysis.');
    const primary = mode === 'primary' ? data : data.primary_prediction;
    const shap = mode === 'primary' ? data.shap_explanation : data.primary_shap_explanation;
    const proxy = primary?.estimated_listen_potential;
    return {
      proxy: finite(proxy) ? proxy : null,
      log: finite(proxy) && proxy >= 0 ? Math.log1p(proxy) : null,
      shap: shap && typeof shap.message === 'string' ? shap : null,
      chunks: mode === 'primary' ? { windows: [], reason: 'Whole-track analysis only. Chunk analysis was not requested.' } : normalizeChunks(data.chunk_prediction)
    };
  }
  function chartDomain(windows, mean) {
    const values = windows.map(window => window.score);
    if (finite(mean)) values.push(mean);
    let low = Math.floor(Math.min(...values) * 2) / 2;
    let high = Math.ceil(Math.max(...values) * 2) / 2;
    if (high - low < 1) { const center = (high + low) / 2; low = Math.floor((center - .5) * 2) / 2; high = low + 1; }
    return { low, high };
  }
  if (typeof document === 'undefined') {
    if (typeof module !== 'undefined') module.exports = { validateFile, normalizeChunks, normalizeReport, chartDomain, timeLabel, errorCopy };
    return;
  }
  const $ = id => document.getElementById(id);
  const audio = $('audio');
  const apiBase = (document.querySelector('meta[name="api-base"]')?.content || '').replace(/\/$/, '');
  const state = {
    file: null, draft: null, fileVersion: 0, requestVersion: 0, xhr: null,
    objectURL: null, audioContext: null, waveformVersion: 0, pendingSeek: null,
    windows: [], chunks: null, selected: 0, playUntil: null, chartGeometry: null,
    reportVisible: false, ready: false, currentWindow: -1, animation: 0, currentMode: 'combined'
  };
  const svgNS = 'http://www.w3.org/2000/svg';
  function svgNode(name, attributes = {}, text) {
    const node = document.createElementNS(svgNS, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function setStatus(message) { $('status-line').textContent = message; }
  function clearError() { $('error-panel').hidden = true; }
  function showError(message, title = 'Analysis could not finish') {
    $('error-title').textContent = title; $('error-message').textContent = message; $('error-panel').hidden = false;
  }
  function setBusy(busy) {
    $('analyze').disabled = busy || !state.file;
    $('primary-only').disabled = busy;
    $('cancel').hidden = !busy;
    $('analysis-actions').setAttribute('aria-busy', String(busy));
  }
  function abortRequest(announce = true) {
    state.requestVersion += 1;
    if (state.xhr) { state.xhr.abort(); state.xhr = null; }
    setBusy(false);
    if (announce) setStatus('Request canceled. Server computation may continue. You can keep listening.');
  }
  function resetReport() {
    state.reportVisible = false; state.windows = []; state.chunks = null; state.currentWindow = -1;
    state.playUntil = null; $('report').hidden = true; $('primary-only').hidden = true;
    $('timeline').replaceChildren(); $('chunk-table').replaceChildren(); state.chartGeometry = null;
  }
  function receiveFiles(files) {
    if (files.length !== 1) { showError('Choose one audio file at a time.', 'Check your file'); return; }
    const issue = validateFile(files[0]);
    if (issue) { showError(issue.message, 'Check your file'); return; }
    clearError();
    if (state.file && state.reportVisible) {
      abortRequest(false); state.draft = files[0]; $('draft-name').textContent = files[0].name;
      $('draft-panel').hidden = false; return;
    }
    activateFile(files[0]);
  }
  function activateFile(file) {
    abortRequest(false); resetReport(); clearError();
    state.fileVersion += 1; state.waveformVersion += 1; state.file = file; state.draft = null;
    state.pendingSeek = null; state.ready = false;
    audio.pause(); audio.removeAttribute('src'); audio.load();
    if (state.objectURL) URL.revokeObjectURL(state.objectURL);
    if (state.audioContext) { state.audioContext.close().catch(() => {}); state.audioContext = null; }
    $('draft-panel').hidden = true; $('upload-zone').hidden = true; $('audio-anchor').hidden = false;
    $('analysis-actions').hidden = false; $('replace-track').hidden = false;
    $('track-name').textContent = file.name;
    $('track-meta').textContent = `${file.name.split('.').pop().toUpperCase()} · ${(file.size / 1048576).toFixed(2)} MiB`;
    $('track-duration').textContent = ''; $('total-time').textContent = '—';
    $('playback-message').hidden = true;
    $('wave-base').setAttribute('d', ''); $('wave-played').setAttribute('d', '');
    $('waveform-message').hidden = false; $('waveform-message').textContent = 'Preparing amplitude waveform…';
    $('waveform-control').setAttribute('aria-disabled', 'true');
    $('play-toggle').disabled = true; $('seek').disabled = true; $('seek').value = '0';
    audio.controls = true; audio.hidden = true;
    state.objectURL = URL.createObjectURL(file); audio.src = state.objectURL; audio.load();
    setBusy(false); setStatus('Ready to analyze.'); updatePlayback();
  }
  $('choose-track').addEventListener('click', () => $('audio-file').click());
  $('replace-track').addEventListener('click', () => $('audio-file').click());
  $('audio-file').addEventListener('change', event => { receiveFiles(event.target.files); event.target.value = ''; });
  $('use-draft').addEventListener('click', () => { if (state.draft) { const file = state.draft; activateFile(file); analyze('combined'); } });
  $('discard-draft').addEventListener('click', () => { state.draft = null; $('draft-panel').hidden = true; });
  const dropZone = $('upload-zone');
  dropZone.addEventListener('dragover', event => { event.preventDefault(); dropZone.classList.add('is-dragging'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('is-dragging'));
  dropZone.addEventListener('drop', event => { event.preventDefault(); dropZone.classList.remove('is-dragging'); receiveFiles(event.dataTransfer.files); });
  document.addEventListener('dragover', event => { if (event.dataTransfer?.types.includes('Files')) event.preventDefault(); });
  document.addEventListener('drop', event => { if (event.dataTransfer?.types.includes('Files')) event.preventDefault(); });

  async function createWaveform(file, duration, version) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const memoryEstimate = duration * 48000 * 2 * 4;
    if (!AudioContextClass || file.size > 32 * 1048576 || duration > 900 || memoryEstimate > 128 * 1048576) {
      waveformFallback('Waveform omitted for this file size or duration. Use the position slider.'); return;
    }
    let context;
    try {
      context = new AudioContextClass(); state.audioContext = context;
      const buffer = await context.decodeAudioData(await file.arrayBuffer());
      if (version !== state.waveformVersion) return;
      const columns = 500; const channels = buffer.numberOfChannels;
      const step = Math.max(1, Math.floor(buffer.length / columns));
      const peaks = new Float32Array(columns);
      for (let column = 0; column < columns; column++) {
        let peak = 0;
        const start = column * step;
        const end = column === columns - 1 ? buffer.length : Math.min(buffer.length, start + step);
        for (let channel = 0; channel < channels; channel++) {
          const samples = buffer.getChannelData(channel);
          for (let sample = start; sample < end; sample++) peak = Math.max(peak, Math.abs(samples[sample]));
        }
        peaks[column] = Math.min(1, peak);
        if (column % 24 === 0) {
          await new Promise(resolve => setTimeout(resolve, 0));
          if (version !== state.waveformVersion) return;
        }
      }
      const path = Array.from(peaks, (peak, index) => {
        const x = index * 2 + 1; const halfHeight = peak * 30;
        return `M${x},${32 - halfHeight}V${32 + halfHeight}`;
      }).join(' ');
      $('wave-base').setAttribute('d', path); $('wave-played').setAttribute('d', path);
      $('waveform-message').hidden = true; updatePlayback();
    } catch (error) {
      if (version === state.waveformVersion) waveformFallback('Waveform unavailable in this browser. Use the position slider.');
    } finally {
      if (context && context.state !== 'closed') await context.close().catch(() => {});
      if (state.audioContext === context) state.audioContext = null;
    }
  }
  function waveformFallback(message) {
    $('waveform-message').hidden = false; $('waveform-message').textContent = message;
    audio.hidden = false;
  }
  audio.addEventListener('loadedmetadata', () => {
    if (!finite(audio.duration) || audio.duration <= 0 || !state.file) return;
    state.ready = true; $('play-toggle').disabled = false; $('seek').disabled = false;
    $('seek').max = String(audio.duration);
    $('waveform-control').setAttribute('aria-disabled', 'false');
    $('waveform-control').setAttribute('aria-valuemax', String(audio.duration));
    $('total-time').textContent = timeLabel(audio.duration); $('track-duration').textContent = timeLabel(audio.duration);
    if (state.pendingSeek !== null) { const pending = state.pendingSeek; state.pendingSeek = null; seekTo(pending); }
    createWaveform(state.file, audio.duration, state.waveformVersion);
    if (state.windows.length) selectWindow(state.selected, false, false);
    checkDuration(); updatePlayback();
  });
  audio.addEventListener('error', () => {
    if (!state.file || !audio.getAttribute('src')) return;
    state.ready = false; $('play-toggle').disabled = true; $('seek').disabled = true;
    $('waveform-control').setAttribute('aria-disabled', 'true');
    $('playback-message').hidden = false;
    $('playback-message').textContent = 'This browser could not play the file. You can still submit it for server analysis.';
    waveformFallback('Audio playback and waveform unavailable in this browser.');
  });
  function seekTo(seconds) {
    if (!finite(seconds)) return;
    state.playUntil = null;
    if (!state.ready) { state.pendingSeek = seconds; return; }
    audio.currentTime = Math.max(0, Math.min(seconds, audio.duration));
    updatePlayback();
  }

  let isToggling = false;
  async function togglePlayback() {
    if (!state.ready || isToggling) return;
    isToggling = true;
    state.playUntil = null;
    try {
      if (!audio.paused) {
        audio.pause();
      } else {
        await audio.play();
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        const msg = $('playback-message');
        if (msg) { msg.hidden = false; msg.textContent = 'Playback could not start.'; }
      }
    } finally {
      isToggling = false;
      updatePlayback();
    }
  }

  function playbackKey(event) {
    if (event.key === ' ' && event.target !== $('seek')) { event.preventDefault(); togglePlayback(); }
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); seekTo(audio.currentTime + (event.key === 'ArrowLeft' ? -5 : 5)); }
    else if (event.key === 'Home') { event.preventDefault(); seekTo(0); }
    else if (event.key === 'End') { event.preventDefault(); seekTo(audio.duration); }
  }
  $('waveform-control').addEventListener('keydown', playbackKey);
  $('seek').addEventListener('keydown', event => {
    if (event.key === ' ') { event.preventDefault(); togglePlayback(); } else playbackKey(event);
  });
  $('play-toggle').addEventListener('click', togglePlayback);
  $('compact-play').addEventListener('click', togglePlayback);
  $('seek').addEventListener('input', event => seekTo(Number(event.target.value)));
  $('volume').addEventListener('input', event => { audio.volume = Number(event.target.value); });
  function waveformSeek(event) {
    if (!state.ready) return;
    const bounds = $('waveform-control').getBoundingClientRect();
    seekTo(Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)) * audio.duration);
  }
  $('waveform-control').addEventListener('pointerdown', event => {
    if (event.button !== 0 || !state.ready) return;
    $('waveform-control').focus(); $('waveform-control').setPointerCapture(event.pointerId); waveformSeek(event);
  });
  $('waveform-control').addEventListener('pointermove', event => { if ($('waveform-control').hasPointerCapture(event.pointerId)) waveformSeek(event); });

  function updatePlayback() {
    const current = finite(audio.currentTime) ? audio.currentTime : 0;
    const duration = finite(audio.duration) && audio.duration > 0 ? audio.duration : 0;
    const fraction = duration ? Math.max(0, Math.min(1, current / duration)) : 0;
    $('current-time').textContent = timeLabel(current); $('compact-time').textContent = timeLabel(current);
    $('seek').value = String(current);
    $('waveform-control').setAttribute('aria-valuenow', String(current));
    $('waveform-control').setAttribute('aria-valuetext', `${timeLabel(current)} of ${timeLabel(duration)}`);
    $('wave-played').style.clipPath = `inset(0 ${(1 - fraction) * 100}% 0 0)`;
    $('wave-playhead').setAttribute('x1', fraction * 1000); $('wave-playhead').setAttribute('x2', fraction * 1000);
    const playing = !audio.paused && !audio.ended;
    for (const id of ['play-toggle', 'compact-play']) {
      const el = $(id);
      if (el) { el.textContent = playing ? 'Pause' : 'Play'; el.setAttribute('aria-label', playing ? 'Pause audio' : 'Play audio'); }
    }
    const isChunkPlaying = playing && state.playUntil !== null;
    const pw = $('play-window');
    if (pw) { pw.textContent = isChunkPlaying ? 'Pause window' : 'Play window'; }
    if ($('compact-play')) $('compact-play').disabled = !state.ready;
    if (state.playUntil !== null && current >= state.playUntil) {
      audio.pause();
      state.playUntil = null;
      if (pw) pw.textContent = 'Play window';
    }
    const index = state.windows.findIndex(window => current >= window.start && current < window.end);
    if (index !== state.currentWindow) {
      state.currentWindow = index;
      $('timeline').querySelectorAll('.chunk-target').forEach((node, i) => node.classList.toggle('is-current', i === index));
    }
    const playhead = $('timeline').querySelector('.chart-playhead');
    if (playhead && state.chartGeometry) {
      const { left, plotWidth, duration: chartDuration } = state.chartGeometry;
      const x = left + Math.max(0, Math.min(1, current / chartDuration)) * plotWidth;
      playhead.setAttribute('x1', x); playhead.setAttribute('x2', x);
    }
  }
  function animationTick() {
    updatePlayback();
    if (!audio.paused && !audio.ended) state.animation = requestAnimationFrame(animationTick);
  }
  audio.addEventListener('play', () => { cancelAnimationFrame(state.animation); state.animation = requestAnimationFrame(animationTick); });
  for (const event of ['timeupdate', 'pause', 'ended', 'seeked', 'durationchange']) audio.addEventListener(event, updatePlayback);
  audio.addEventListener('volumechange', () => { $('volume').value = String(audio.volume); });
  $('return-player').addEventListener('click', () => { $('audio-anchor').scrollIntoView({ block: 'start' }); $('audio-anchor').focus({ preventScroll: true }); });
  let playerVisible = true;
  function compactVisibility() {
    const show = state.file && !playerVisible && window.matchMedia('(max-width: 767px)').matches;
    $('compact-player').hidden = !show; document.body.classList.toggle('has-compact-player', Boolean(show));
  }
  if ('IntersectionObserver' in window) new IntersectionObserver(entries => { playerVisible = entries[0].isIntersecting; compactVisibility(); }, { threshold: .1 }).observe($('audio-anchor'));

  async function checkPrimaryAvailability(version) {
    const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch(`${apiBase}/health`, { signal: controller.signal });
      const health = await response.json();
      if (version !== state.requestVersion) return;
      if (health.model_loaded === true && health.chunk_runtime_ready === false) {
        $('primary-only').hidden = false;
        setStatus('Chunk analysis is unavailable. You can explicitly run whole-track analysis only.');
      }
    } catch { }
    finally { clearTimeout(timer); }
  }

  function analyze(mode = 'combined') {
    const issue = validateFile(state.file); if (issue) { showError(issue.message); return; }
    abortRequest(false); clearError(); resetReport();
    state.currentMode = mode;
    const requestVersion = ++state.requestVersion; const fileVersion = state.fileVersion;
    const file = state.file;
    const xhr = new XMLHttpRequest(); state.xhr = xhr;
    const active = () => requestVersion === state.requestVersion && fileVersion === state.fileVersion;
    xhr.open('POST', `${apiBase}${mode === 'primary' ? '/predict' : '/analyze-audio'}`);
    xhr.timeout = 0;
    setBusy(true); setStatus('Uploading audio…');
    xhr.upload.addEventListener('load', () => { if (active()) setStatus('Analyzing your track. You can keep listening.'); });
    xhr.addEventListener('load', () => {
      if (!active()) return;
      state.xhr = null; setBusy(false);
      if (xhr.status < 200 || xhr.status >= 300) {
        showError(errorCopy[xhr.status] || `The server could not complete this request (HTTP ${xhr.status}). Please retry.`);
        setStatus('Analysis did not finish.');
        if (xhr.status === 503 && mode === 'combined') checkPrimaryAvailability(requestVersion);
        return;
      }
      try {
        const data = JSON.parse(xhr.responseText);
        clearError();
        renderReport(normalizeReport(data, mode), file.name);
        clearError();
        setStatus(state.windows.length ? 'Analysis complete. Select a window to listen more closely.' : 'Whole-track analysis complete.');
      } catch (err) {
        console.error('Report display error:', err);
        if (!state.reportVisible) {
          showError('The server returned an incomplete or unreadable response. No estimates have been invented. Please retry.');
          setStatus('The analysis response could not be displayed.');
        } else {
          clearError();
        }
      }
    });
    xhr.addEventListener('error', () => {
      if (!active()) return;
      state.xhr = null; setBusy(false);
      showError('Could not reach the analysis service. Check your connection and retry. Your local audio remains available.');
      setStatus('Connection interrupted.');
    });
    xhr.addEventListener('timeout', () => {
      if (!active()) return;
      state.xhr = null; setBusy(false); showError(errorCopy[504]); setStatus('Request timed out.');
    });
    const body = new FormData(); body.append('file', file, file.name);
    try { xhr.send(body); } catch { state.xhr = null; setBusy(false); showError('The upload could not start. Check the service connection and retry.'); setStatus('Upload could not start.'); }
  }
  $('analyze').addEventListener('click', () => analyze('combined'));
  $('primary-only').addEventListener('click', () => analyze('primary'));
  $('cancel').addEventListener('click', () => abortRequest());

  function renderReport(report, filename) {
    state.reportVisible = true; $('report').hidden = false; $('report-file').textContent = filename;
    $('listen-proxy').textContent = report.proxy === null ? 'Not available' : report.proxy < 0 ? String(report.proxy) : `≈ ${formatNumber.format(report.proxy)}`;
    $('log-score').textContent = report.log === null ? 'Not available' : formatLog.format(report.log);
    $('score-issue').hidden = report.proxy === null || report.proxy >= 0;
    $('score-issue').textContent = 'The model returned a negative listen proxy. It is shown without clamping; a derived score or tier is not presented.';
    $('feature-family').hidden = !(report.shap?.status === 'model_note' && typeof report.shap.feature_family === 'string');
    $('feature-family').textContent = report.shap?.status === 'model_note' && typeof report.shap.feature_family === 'string' ? report.shap.feature_family : '';
    const labels = { model_note: 'A stable acoustic pattern', no_suggestion: 'No clear pattern to comment on', unavailable: 'Explanation unavailable' };
    $('note-status').textContent = labels[report.shap?.status] || 'Explanation unavailable';
    $('shap-message').textContent = report.shap?.message ?? 'An acoustic explanation was not returned by the service.';
    state.chunks = report.chunks; state.windows = report.chunks.windows; state.selected = 0;
    $('chunk-content').hidden = !state.windows.length; $('chunk-unavailable').hidden = !!state.windows.length;
    $('chunk-unavailable').textContent = report.chunks.reason || '';
    if (state.windows.length) {
      $('chart-zoom').value = '1';
      $('single-window-note').hidden = state.windows.length !== 1;
      $('padding-note').hidden = !state.windows.some(window => window.padded);
      $('chart-legend').textContent = finite(report.chunks.mean)
        ? `Solid line: window estimate. Dashed line: mean chunk log estimate (${formatLog.format(report.chunks.mean)}). Shading: selection. Top rule: current playback window.`
        : 'Solid line: window estimate. Shading: selection. Top rule: current playback window.';
      drawTimeline(); renderTable(); selectWindow(0, false, false); checkDuration();
    }
  }
  function checkDuration() {
    if (!state.chunks?.duration || !finite(audio.duration)) { $('duration-warning').hidden = true; return; }
    $('duration-warning').hidden = Math.abs(audio.duration - state.chunks.duration) <= .25;
  }
  function drawTimeline() {
    if (!state.windows.length) return;
    const svg = $('timeline'); const mobile = window.matchMedia('(max-width: 767px)').matches;
    const available = Math.max(240, $('chart-scroll').clientWidth - 8);
    const width = available * Number($('chart-zoom').value); const height = mobile ? 188 : 224;
    const left = 44, right = 16, top = 18, bottom = 32;
    const plotWidth = width - left - right; const plotHeight = height - top - bottom;
    const duration = state.chunks.duration;
    const domain = chartDomain(state.windows, state.chunks.mean);
    const x = seconds => left + seconds / duration * plotWidth;
    const y = score => top + (domain.high - score) / (domain.high - domain.low) * plotHeight;
    state.chartGeometry = { left, plotWidth, duration };
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`); svg.style.width = `${width}px`; svg.replaceChildren();
    for (let tick = 0; tick <= 4; tick++) {
      const value = domain.low + (domain.high - domain.low) * tick / 4;
      svg.append(svgNode('line', { x1: left, x2: width - right, y1: y(value), y2: y(value), class: 'chart-grid' }));
      svg.append(svgNode('text', { x: left - 8, y: y(value) + 4, 'text-anchor': 'end' }, formatLog.format(value)));
    }
    svg.append(svgNode('line', { x1: left, x2: width - right, y1: top + plotHeight, y2: top + plotHeight, class: 'chart-axis' }));
    const tickStep = Math.max(mobile ? 60 : 30, Math.ceil(duration / Math.max(1, Math.floor(plotWidth / 70)) / 30) * 30);
    for (let seconds = 0; seconds < duration; seconds += tickStep) {
      if (seconds > 0 && x(duration) - x(seconds) < 55) continue;
      svg.append(svgNode('text', { x: x(seconds), y: height - 7, 'text-anchor': seconds === 0 ? 'start' : 'middle' }, timeLabel(seconds)));
    }
    svg.append(svgNode('text', { x: x(duration), y: height - 7, 'text-anchor': 'end' }, timeLabel(duration, true)));
    const targetLayer = svgNode('g', { class: 'chunk-target-layer' }); svg.append(targetLayer);
    state.windows.forEach((window, index) => {
      const group = svgNode('g', { class: 'chunk-target', role: 'button', tabindex: index === state.selected ? 0 : -1,
        'aria-pressed': String(index === state.selected), 'aria-label': `${timeLabel(window.start, true)} to ${timeLabel(window.end, true)}, log estimate ${formatLog.format(window.score)}${window.padded ? ', short padded window' : ''}. Select to seek.` });
      group.append(svgNode('rect', { x: x(window.start), y: top, width: x(window.end) - x(window.start), height: plotHeight, class: 'chunk-hit' }));
      group.append(svgNode('line', { x1: x(window.start), x2: x(window.end), y1: top, y2: top, class: 'chunk-current' }));
      if (window.padded) group.append(svgNode('line', { x1: x(window.start), x2: x(window.end), y1: top + plotHeight - 2, y2: top + plotHeight - 2, class: 'chunk-padding' }));
      group.addEventListener('click', () => selectWindow(index, true, true));
      group.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); selectWindow(index, true, true); }
        else if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
          event.preventDefault();
          const next = event.key === 'Home' ? 0 : event.key === 'End' ? state.windows.length - 1 : Math.max(0, Math.min(state.windows.length - 1, index + (event.key === 'ArrowLeft' ? -1 : 1)));
          const nodes = svg.querySelectorAll('.chunk-target'); nodes.forEach((node, i) => node.setAttribute('tabindex', i === next ? '0' : '-1'));
          nodes[next].focus();
        }
      });
      group.classList.toggle('is-selected', index === state.selected); targetLayer.append(group);
    });
    if (finite(state.chunks.mean)) svg.append(svgNode('line', { x1: left, x2: width - right, y1: y(state.chunks.mean), y2: y(state.chunks.mean), class: 'chart-mean' }));
    let path = '';
    state.windows.forEach((window, index) => {
      const previous = state.windows[index - 1];
      path += !previous || Math.abs(previous.end - window.start) > .001 ? ` M${x(window.start)},${y(window.score)}` : ` V${y(window.score)}`;
      path += ` H${x(window.end)}`;
    });
    svg.append(svgNode('path', { d: path, class: 'chart-step' }));
    svg.append(svgNode('line', { x1: left, x2: left, y1: top, y2: top + plotHeight, class: 'chart-playhead' }));
    state.currentWindow = -2; updatePlayback();
  }

  function selectWindow(index, seek, announce) {
    const window = state.windows[index]; if (!window) return;
    state.selected = index;
    $('timeline').querySelectorAll('.chunk-target').forEach((node, i) => {
      node.classList.toggle('is-selected', index === i); node.setAttribute('aria-pressed', String(index === i)); node.setAttribute('tabindex', index === i ? '0' : '-1');
    });
    const range = `${timeLabel(window.start, true)}–${timeLabel(window.end, true)}`;
    const selRange = $('selected-range'); if (selRange) selRange.textContent = range;
    const selVal = $('selected-values'); if (selVal) selVal.textContent = `Log estimate ${formatLog.format(window.score)} · Listen proxy ${finite(window.proxy) ? formatNumber.format(window.proxy) : 'not available'}`;
    const selPad = $('selected-padding'); if (selPad) selPad.textContent = window.padded ? `${window.duration.toFixed(2)} seconds of audio; padded with silence to ${window.windowSeconds} seconds for analysis.` : `${window.duration.toFixed(2)} seconds of audio.`;
    const prevBtn = $('previous-window'); if (prevBtn) prevBtn.disabled = index === 0;
    const nextBtn = $('next-window'); if (nextBtn) nextBtn.disabled = index === state.windows.length - 1;
    const playWinBtn = $('play-window'); if (playWinBtn) playWinBtn.disabled = !state.ready;
    if (seek) seekTo(window.start);
    if (announce && $('selection-announcement')) $('selection-announcement').textContent = `Selected ${range}. ${selVal?.textContent || ''}`;
  }

  function renderTable() {
    const tbody = $('chunk-table'); tbody.replaceChildren();
    state.windows.forEach((window, index) => {
      const row = document.createElement('tr');
      const first = document.createElement('td'); const button = document.createElement('button');
      button.type = 'button'; button.className = 'button button-quiet'; button.textContent = `${timeLabel(window.start, true)}–${timeLabel(window.end, true)}`;
      button.setAttribute('aria-label', `Seek to ${timeLabel(window.start, true)}`); button.addEventListener('click', () => selectWindow(index, true, true)); first.append(button); row.append(first);
      for (const text of [formatLog.format(window.score), finite(window.proxy) ? formatNumber.format(window.proxy) : 'Not available', `${window.duration.toFixed(2)} s${window.padded ? ' · padded' : ''}`]) {
        const cell = document.createElement('td'); cell.textContent = text; row.append(cell);
      }
      tbody.append(row);
    });
  }

  async function playCurrentChunk() {
    if (!state.ready || !state.windows[state.selected]) return;
    const window = state.windows[state.selected];
    audio.currentTime = window.start;
    state.playUntil = Math.min(window.end, audio.duration);
    try {
      await audio.play();
    } catch (err) {
      if (err.name !== 'AbortError') {
        state.playUntil = null;
      }
    }
    updatePlayback();
  }

  $('previous-window').addEventListener('click', async () => {
    if (state.selected > 0) {
      selectWindow(state.selected - 1, true, true);
      await playCurrentChunk();
    }
  });

  $('next-window').addEventListener('click', async () => {
    if (state.selected < state.windows.length - 1) {
      selectWindow(state.selected + 1, true, true);
      await playCurrentChunk();
    }
  });

  $('play-window').addEventListener('click', async () => {
    if (!state.ready || !state.windows[state.selected]) return;
    if (!audio.paused && state.playUntil !== null) {
      audio.pause();
      state.playUntil = null;
      updatePlayback();
      return;
    }
    await playCurrentChunk();
  });

  $('chart-zoom').addEventListener('change', drawTimeline);
  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { drawTimeline(); compactVisibility(); }, 100); });
  window.addEventListener('pageshow', event => {
    if (event.persisted && state.file && !state.objectURL) {
      state.pendingSeek = audio.currentTime;
      state.objectURL = URL.createObjectURL(state.file); audio.src = state.objectURL; audio.load();
    }
  });
  window.addEventListener('pagehide', () => {
    abortRequest(false); state.waveformVersion += 1;
    if (state.audioContext) state.audioContext.close().catch(() => {});
    if (state.objectURL) { URL.revokeObjectURL(state.objectURL); state.objectURL = null; }
    cancelAnimationFrame(state.animation);
  });
})();