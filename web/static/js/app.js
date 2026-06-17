/* app.js — LightGCN Web Interface */

let liveChart = null;
let chartLoss = null;
let chartMetrics = null;
let pollInterval = null;
let currentEpochs = 50;

/* ── Navigation ──────────────────────────────────── */
function showTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.querySelector(`[data-tab="${name}"]`).classList.add('active');
  if (name === 'metrics') loadMetrics();
  if (name === 'data')    loadUsers();
}

/* ── Status polling ──────────────────────────────── */
async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();

    // Stats
    if (d.stats && d.stats.users) {
      document.getElementById('statUsers').textContent   = d.stats.users.toLocaleString();
      document.getElementById('statMovies').textContent  = d.stats.movies.toLocaleString();
      document.getElementById('statRatings').textContent = d.stats.total_ratings.toLocaleString();
      document.getElementById('statAvgRating').textContent = d.stats.avg_rating.toFixed(1) + ' ★';
    }

    // Badges
    setBadge('badgeData',   d.data_ready,   'Disponible',    'Absent');
    setBadge('badgeModel',  d.model_ready,  'Entraîné',      'Manquant');
    setBadge('badgeLoaded', d.model_loaded, 'En mémoire',    'Non chargé');

    // Sidebar status
    const dot  = document.getElementById('statusDot');
    const stxt = document.getElementById('statusText');
    if (d.training) {
      dot.className = 'status-dot warn';
      stxt.textContent = 'Entraînement…';
    } else if (d.model_loaded) {
      dot.className = 'status-dot ok';
      stxt.textContent = 'Prêt';
    } else if (d.data_ready) {
      dot.className = 'status-dot warn';
      stxt.textContent = 'Modèle requis';
    } else {
      dot.className = 'status-dot error';
      stxt.textContent = 'Données requises';
    }

  } catch(e) {
    document.getElementById('statusText').textContent = 'Hors ligne';
  }
}

function setBadge(id, ok, okLabel, koLabel) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent  = ok ? okLabel : koLabel;
  el.className    = 'badge ' + (ok ? 'ok' : 'warn');
}

/* ── Data download ───────────────────────────────── */
async function downloadData() {
  const btn = document.getElementById('btnDownload');
  const log = document.getElementById('downloadLog');
  btn.disabled = true;
  btn.textContent = 'Téléchargement…';
  log.style.display = 'block';
  log.innerHTML = '<span class="log-info">Connexion aux serveurs GroupLens…</span>\n';

  await fetch('/api/download-data', { method: 'POST' });

  // Poll until data appears
  const iv = setInterval(async () => {
    const r = await fetch('/api/status');
    const d = await r.json();
    if (d.data_ready) {
      clearInterval(iv);
      log.innerHTML += '<span class="log-ok">✔ Dataset prêt dans data/ml-latest-small/</span>\n';
      btn.disabled = false;
      btn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg> Télécharger à nouveau`;
      refreshStatus();
      loadUsers();
    } else {
      log.innerHTML += '<span class="log-info">…</span>\n';
      log.scrollTop = log.scrollHeight;
    }
  }, 2500);
}

/* ── Users table ─────────────────────────────────── */
async function loadUsers() {
  const el = document.getElementById('usersTable');
  if (!el) return;
  try {
    const r = await fetch('/api/users');
    const users = await r.json();
    if (users.error) { el.innerHTML = `<p class="muted">${users.error}</p>`; return; }

    let html = '<table class="data-table"><thead><tr><th>#</th><th>User ID</th><th>Évaluations</th></tr></thead><tbody>';
    users.slice(0, 20).forEach((u, i) => {
      html += `<tr><td>${i+1}</td><td>${u.userId}</td><td>${u.n_ratings}</td></tr>`;
    });
    html += '</tbody></table>';
    el.innerHTML = html;
  } catch(e) {
    el.innerHTML = '<p class="muted">Données non disponibles.</p>';
  }
}

/* ── Training ────────────────────────────────────── */
async function startTraining() {
  const btn = document.getElementById('btnTrain');
  btn.disabled = true;
  currentEpochs = parseInt(document.getElementById('epochs').value) || 50;

  document.getElementById('trainingBadge').textContent  = 'En cours';
  document.getElementById('trainingBadge').className    = 'badge warn';
  document.getElementById('trainProgress').style.display = 'block';
  document.getElementById('trainLog').innerHTML = '<span class="log-info">Initialisation…</span>\n';

  const params = {
    embed_dim:  parseInt(document.getElementById('embedDim').value),
    n_layers:   parseInt(document.getElementById('nLayers').value),
    lr:         parseFloat(document.getElementById('lr').value),
    decay:      parseFloat(document.getElementById('decay').value),
    batch_size: parseInt(document.getElementById('batchSize').value),
    epochs:     currentEpochs,
    topk:       parseInt(document.getElementById('topk').value),
  };

  await fetch('/api/train', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(params) });
  initLiveChart();
  startTrainPolling();
}

async function loadModel() {
  const r = await fetch('/api/load-model', { method: 'POST' });
  const d = await r.json();
  if (d.error) {
    alert('Erreur : ' + d.error.substring(0, 300));
  } else {
    document.getElementById('trainingBadge').textContent = 'Modèle chargé';
    document.getElementById('trainingBadge').className   = 'badge ok';
    refreshStatus();
  }
}

function startTrainPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(async () => {
    const r  = await fetch('/api/train-log');
    const d  = await r.json();
    updateTrainUI(d);
    if (!d.training) {
      clearInterval(pollInterval);
      pollInterval = null;
      document.getElementById('btnTrain').disabled = false;
      document.getElementById('trainingBadge').textContent = d.error ? 'Erreur' : 'Terminé';
      document.getElementById('trainingBadge').className   = 'badge ' + (d.error ? 'error' : 'ok');
      refreshStatus();
    }
  }, 1500);
}

function updateTrainUI(d) {
  const log = document.getElementById('trainLog');
  log.innerHTML = '';
  d.log.forEach(row => {
    log.innerHTML += `<span class="log-info">Epoch ${row.epoch.toString().padStart(3)}/${currentEpochs}</span>  ` +
      `Loss: <span class="log-warn">${row.loss}</span>  ` +
      `Recall@K: <span class="log-ok">${row.recall}</span>  ` +
      `NDCG@K: <span class="log-ok">${row.ndcg}</span>  ` +
      `(${row.time}s)\n`;
  });
  log.scrollTop = log.scrollHeight;

  if (d.log.length > 0) {
    const last = d.log[d.log.length - 1];
    const pct  = Math.round((last.epoch / currentEpochs) * 100);
    document.getElementById('progressFill').style.width = pct + '%';
    document.getElementById('progressLabel').textContent = `Epoch ${last.epoch} / ${currentEpochs} — ${pct}%`;
    updateLiveChart(d.log);
  }
}

/* ── Live chart ──────────────────────────────────── */
function initLiveChart() {
  const card = document.getElementById('liveChartCard');
  card.style.display = 'block';
  const ctx = document.getElementById('liveChart').getContext('2d');
  if (liveChart) liveChart.destroy();
  liveChart = new Chart(ctx, {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'Recall@K', data: [], borderColor: '#16a34a', backgroundColor: 'transparent', tension: .3, pointRadius: 3 },
      { label: 'NDCG@K',  data: [], borderColor: '#2563eb', backgroundColor: 'transparent', tension: .3, pointRadius: 3 },
    ]},
    options: { animation: false, responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'top' } },
      scales: { y: { beginAtZero: true } } }
  });
}

function updateLiveChart(log) {
  if (!liveChart) return;
  liveChart.data.labels = log.map(r => `E${r.epoch}`);
  liveChart.data.datasets[0].data = log.map(r => r.recall);
  liveChart.data.datasets[1].data = log.map(r => r.ndcg);
  liveChart.update('none');
}

/* ── Recommendations ─────────────────────────────── */
async function getRecommendations() {
  const userId = parseInt(document.getElementById('userId').value);
  const topk   = parseInt(document.getElementById('recTopk').value);
  const errEl  = document.getElementById('recError');
  const resEl  = document.getElementById('recResults');
  errEl.style.display = 'none';
  resEl.style.display = 'none';

  const r = await fetch('/api/recommend', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ user_id: userId, topk }),
  });
  const d = await r.json();

  if (d.error) {
    errEl.textContent   = d.error.includes('non chargé') ? '⚠ Modèle non chargé. Chargez ou entraînez le modèle d'abord.' : d.error.substring(0, 400);
    errEl.style.display = 'block';
    return;
  }

  // Recommendations
  const recList = document.getElementById('recList');
  document.getElementById('recCount').textContent = `Top ${d.recommendations.length}`;
  recList.innerHTML = d.recommendations.map(rec => {
    const rankClass = rec.rank === 1 ? 'gold' : rec.rank === 2 ? 'silver' : rec.rank === 3 ? 'bronze' : '';
    const genres = rec.genres.replace(/\|/g, ' · ');
    return `<div class="rec-item">
      <div class="rec-rank ${rankClass}">${rec.rank}</div>
      <div style="flex:1;min-width:0">
        <div class="rec-title">${rec.title}</div>
        <div class="rec-genres">${genres}</div>
      </div>
      <div class="rec-score">${rec.score.toFixed(3)}</div>
    </div>`;
  }).join('');

  // Seen
  const seenList = document.getElementById('seenList');
  seenList.innerHTML = d.seen_sample.map(f => {
    const genres = f.genres.replace(/\|/g, ' · ');
    return `<div class="rec-item">
      <div class="rec-rank" style="background:#f1f5f9;color:#64748b">✓</div>
      <div style="flex:1;min-width:0">
        <div class="rec-title">${f.title}</div>
        <div class="rec-genres">${genres}</div>
      </div>
    </div>`;
  }).join('');

  resEl.style.display = 'grid';
}

/* ── Metrics ─────────────────────────────────────── */
async function loadMetrics() {
  try {
    const r = await fetch('/api/metrics');
    const d = await r.json();
    if (d.error) return;

    document.getElementById('mBestRecall').textContent = d.best_recall.toFixed(4);
    document.getElementById('mBestNdcg').textContent   = d.best_ndcg.toFixed(4);
    document.getElementById('mBestEpoch').textContent  = d.best_epoch;

    const labels = d.history.map(r => `E${r.epoch}`);

    // Loss chart
    const ctxL = document.getElementById('chartLoss').getContext('2d');
    if (chartLoss) chartLoss.destroy();
    chartLoss = new Chart(ctxL, {
      type: 'line',
      data: { labels, datasets: [{
        label: 'BPR Loss', data: d.history.map(r => r.loss),
        borderColor: '#dc2626', backgroundColor: 'rgba(220,38,38,.08)', fill: true, tension: .3, pointRadius: 3,
      }]},
      options: { responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: false } } }
    });

    // Recall + NDCG chart
    const ctxM = document.getElementById('chartMetrics').getContext('2d');
    if (chartMetrics) chartMetrics.destroy();
    chartMetrics = new Chart(ctxM, {
      type: 'line',
      data: { labels, datasets: [
        { label: 'Recall@20', data: d.history.map(r => r.recall), borderColor: '#16a34a', backgroundColor: 'transparent', tension: .3, pointRadius: 3 },
        { label: 'NDCG@20',  data: d.history.map(r => r.ndcg),   borderColor: '#2563eb', backgroundColor: 'transparent', tension: .3, pointRadius: 3 },
      ]},
      options: { responsive: true, maintainAspectRatio: false,
        plugins: { legend: { position: 'top' } },
        scales: { y: { beginAtZero: true } } }
    });

    // History table
    const hist = document.getElementById('historyTable');
    let html = '<table class="data-table"><thead><tr><th>Epoch</th><th>Loss BPR</th><th>Recall@20</th><th>NDCG@20</th></tr></thead><tbody>';
    d.history.forEach(row => {
      const isBest = row.epoch === d.best_epoch;
      html += `<tr style="${isBest ? 'background:#eff6ff;font-weight:600' : ''}">
        <td>${row.epoch}${isBest ? ' ★' : ''}</td>
        <td>${row.loss.toFixed(4)}</td>
        <td>${row.recall.toFixed(4)}</td>
        <td>${row.ndcg.toFixed(4)}</td>
      </tr>`;
    });
    html += '</tbody></table>';
    hist.innerHTML = html;

  } catch(e) {
    console.error(e);
  }
}

/* ── Init ────────────────────────────────────────── */
refreshStatus();
setInterval(refreshStatus, 5000);