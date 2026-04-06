/* ═══════════════════════════════════════════════════════════════
   Quantum Weather Whisperer — Dashboard JavaScript
   ═══════════════════════════════════════════════════════════════ */

Chart.defaults.color = '#94a3b8';
Chart.defaults.borderColor = 'rgba(99, 179, 237, 0.08)';
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size = 12;
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.padding = 20;

const C = {
    cyan: '#22d3ee', cyanA: 'rgba(34,211,238,0.15)',
    purple: '#a78bfa', purpleA: 'rgba(167,139,250,0.15)',
    orange: '#fb923c', orangeA: 'rgba(251,146,60,0.15)',
    green: '#4ade80', greenA: 'rgba(74,222,128,0.15)',
    blue: '#60a5fa', muted: '#64748b'
};

let tData = null, wData = null, predChart = null;

const tooltipStyle = {
    backgroundColor: 'rgba(10,15,30,0.95)',
    borderColor: 'rgba(99,179,237,0.2)',
    borderWidth: 1, cornerRadius: 8, padding: 12
};

document.addEventListener('DOMContentLoaded', async () => {
    initParticles();
    initSectionObserver();
    drawCircuit();
    try {
        const r = await fetch('../results/training_results.json');
        if (!r.ok) throw new Error('not found');
        tData = await r.json();
        const wr = await fetch('../results/raw_weather.json');
        if (wr.ok) wData = await wr.json();
        populateStats();
        renderLossChart();
        renderTestLossChart();
        renderPredictionChart('test');
        renderErrorChart();
        renderScatterChart();
        if (wData) renderWeatherChart();
        document.querySelectorAll('.chart-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.chart-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                renderPredictionChart(tab.dataset.target);
            });
        });
        hideLoading();
    } catch (e) { showFallback(); }
});

function hideLoading() {
    const o = document.getElementById('loading-overlay');
    o.classList.add('hidden');
    setTimeout(() => o.style.display = 'none', 600);
}
function showFallback() {
    const o = document.getElementById('loading-overlay');
    o.querySelector('.loading-spinner').style.display = 'none';
    o.querySelector('p').textContent = 'No training results found.';
    o.querySelector('.loading-hint').innerHTML = 'Run <code>python train.py</code> first, then refresh.';
}
function populateStats() {
    document.getElementById('accuracy-val').textContent = tData.quantum.history.test_loss.slice(-1)[0].toFixed(4);
    document.getElementById('samples-val').textContent = (tData.metadata.train_size + tData.metadata.test_size).toLocaleString();
}

function makeLineDS(label, data, color, colorA, opts = {}) {
    return { label, data, borderColor: color, backgroundColor: colorA, borderWidth: 2, fill: true, tension: 0.4, pointRadius: 0, pointHoverRadius: 5, ...opts };
}

function renderLossChart() {
    const epochs = tData.quantum.history.train_loss.map((_, i) => i + 1);
    new Chart(document.getElementById('loss-chart'), {
        type: 'line',
        data: { labels: epochs, datasets: [
            makeLineDS('Quantum', tData.quantum.history.train_loss, C.cyan, C.cyanA),
            makeLineDS('Classical', tData.classical.history.train_loss, C.purple, C.purpleA)
        ]},
        options: { responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
            scales: { x: { title: { display: true, text: 'Epoch' } }, y: { title: { display: true, text: 'MSE Loss' }, beginAtZero: true } },
            plugins: { tooltip: tooltipStyle } }
    });
}

function renderTestLossChart() {
    const epochs = tData.quantum.history.test_loss.map((_, i) => i + 1);
    new Chart(document.getElementById('test-loss-chart'), {
        type: 'line',
        data: { labels: epochs, datasets: [
            makeLineDS('Quantum', tData.quantum.history.test_loss, C.cyan, C.cyanA),
            makeLineDS('Classical', tData.classical.history.test_loss, C.purple, C.purpleA)
        ]},
        options: { responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
            scales: { x: { title: { display: true, text: 'Epoch' } }, y: { title: { display: true, text: 'MSE Loss' }, beginAtZero: true } },
            plugins: { tooltip: tooltipStyle } }
    });
}

function renderPredictionChart(mode) {
    const ctx = document.getElementById('prediction-chart');
    if (predChart) predChart.destroy();
    const actual = mode === 'test' ? tData.actual.test : tData.actual.train;
    const qp = mode === 'test' ? tData.quantum.test_predictions : tData.quantum.train_predictions;
    const cp = mode === 'test' ? tData.classical.test_predictions : tData.classical.train_predictions;
    const step = Math.max(1, Math.floor(actual.length / 200));
    const labels = actual.filter((_, i) => i % step === 0).map((_, i) => i * step);
    predChart = new Chart(ctx, {
        type: 'line',
        data: { labels, datasets: [
            makeLineDS('Actual', actual.filter((_, i) => i % step === 0), C.muted, 'rgba(100,116,139,0.05)', { borderWidth: 1.5 }),
            makeLineDS('Quantum', qp.filter((_, i) => i % step === 0), C.cyan, C.cyanA, { fill: false }),
            makeLineDS('Classical', cp.filter((_, i) => i % step === 0), C.purple, C.purpleA, { fill: false, borderDash: [6, 3] })
        ]},
        options: { responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
            scales: { x: { title: { display: true, text: `Hour (${mode})` } }, y: { title: { display: true, text: 'Temp (°C)' } } },
            plugins: { tooltip: { ...tooltipStyle, callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y.toFixed(1)}°C` } } } }
    });
}

function renderErrorChart() {
    const actual = tData.actual.test;
    const pred = tData.quantum.test_predictions;
    const errors = actual.map((a, i) => +(a - pred[i]).toFixed(2));
    const n = 20, min = Math.min(...errors), max = Math.max(...errors), bw = (max - min) / n;
    const bins = Array(n).fill(0), labels = [];
    for (let i = 0; i < n; i++) labels.push((min + (i + 0.5) * bw).toFixed(1));
    errors.forEach(e => { bins[Math.min(Math.floor((e - min) / bw), n - 1)]++; });
    new Chart(document.getElementById('error-chart'), {
        type: 'bar',
        data: { labels, datasets: [{ label: 'Count', data: bins, backgroundColor: C.cyanA, borderColor: C.cyan, borderWidth: 1, borderRadius: 4 }] },
        options: { responsive: true, maintainAspectRatio: false,
            scales: { x: { title: { display: true, text: 'Error (°C)' } }, y: { title: { display: true, text: 'Count' }, beginAtZero: true } } }
    });
}

function renderScatterChart() {
    const actual = tData.actual.test, pred = tData.quantum.test_predictions;
    const pts = actual.map((a, i) => ({ x: a, y: pred[i] }));
    const lo = Math.min(...actual, ...pred), hi = Math.max(...actual, ...pred);
    new Chart(document.getElementById('scatter-chart'), {
        type: 'scatter',
        data: { datasets: [
            { label: 'Predictions', data: pts, backgroundColor: C.cyanA, borderColor: C.cyan, pointRadius: 3, pointHoverRadius: 6 },
            { label: 'Perfect', data: [{ x: lo, y: lo }, { x: hi, y: hi }], type: 'line', borderColor: C.muted, borderDash: [6, 3], borderWidth: 1.5, pointRadius: 0, fill: false }
        ]},
        options: { responsive: true, maintainAspectRatio: false,
            scales: { x: { title: { display: true, text: 'Actual (°C)' } }, y: { title: { display: true, text: 'Predicted (°C)' } } } }
    });
}

function renderWeatherChart() {
    const step = Math.max(1, Math.floor(wData.hours.length / 300));
    const labels = wData.hours.filter((_, i) => i % step === 0);
    new Chart(document.getElementById('weather-chart'), {
        type: 'line',
        data: { labels, datasets: [
            { label: 'Temp (°C)', data: wData.temperature.filter((_, i) => i % step === 0), borderColor: C.orange, backgroundColor: C.orangeA, borderWidth: 1.5, fill: true, tension: 0.3, pointRadius: 0, yAxisID: 'y' },
            { label: 'Humidity (%)', data: wData.humidity.filter((_, i) => i % step === 0), borderColor: C.blue, backgroundColor: 'rgba(96,165,250,0.08)', borderWidth: 1.5, fill: true, tension: 0.3, pointRadius: 0, yAxisID: 'y1' },
            { label: 'Pressure (hPa)', data: wData.pressure.filter((_, i) => i % step === 0), borderColor: C.green, backgroundColor: C.greenA, borderWidth: 1.5, fill: false, tension: 0.3, pointRadius: 0, yAxisID: 'y2' }
        ]},
        options: { responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
            scales: {
                x: { title: { display: true, text: 'Hour' } },
                y: { position: 'left', title: { display: true, text: 'Temp', color: C.orange }, ticks: { color: C.orange } },
                y1: { position: 'right', title: { display: true, text: 'Humidity', color: C.blue }, ticks: { color: C.blue }, grid: { drawOnChartArea: false } },
                y2: { position: 'right', title: { display: true, text: 'Pressure', color: C.green }, ticks: { color: C.green }, grid: { drawOnChartArea: false }, offset: true }
            },
            plugins: { tooltip: tooltipStyle } }
    });
}

function drawCircuit() {
    const canvas = document.getElementById('circuit-canvas');
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = 900 * dpr; canvas.height = 380 * dpr;
    canvas.style.width = '900px'; canvas.style.height = '380px';
    ctx.scale(dpr, dpr);
    const wy = [80, 160, 240, 320], sx = 60, ex = 860, gw = 60, gh = 36;
    ctx.strokeStyle = 'rgba(99,179,237,0.15)'; ctx.lineWidth = 1.5;
    wy.forEach(y => { ctx.beginPath(); ctx.moveTo(sx, y); ctx.lineTo(ex, y); ctx.stroke(); });
    ctx.fillStyle = '#94a3b8'; ctx.font = '600 14px "JetBrains Mono"'; ctx.textAlign = 'right';
    wy.forEach((y, i) => ctx.fillText(`|q${i}⟩`, sx - 10, y + 5));
    const gx = [130, 230, 340, 450, 560, 670, 780];
    function gate(x, y, label, c, bg) {
        ctx.fillStyle = bg; ctx.strokeStyle = c; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.roundRect(x - gw/2, y - gh/2, gw, gh, 8); ctx.fill(); ctx.stroke();
        ctx.fillStyle = c; ctx.font = '600 12px "JetBrains Mono"'; ctx.textAlign = 'center'; ctx.fillText(label, x, y + 4);
    }
    function cnot(x, cy, ty, c) {
        ctx.strokeStyle = c; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x, cy); ctx.lineTo(x, ty); ctx.stroke();
        ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, cy, 5, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.arc(x, ty, 10, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x, ty - 10); ctx.lineTo(x, ty + 10); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x - 10, ty); ctx.lineTo(x + 10, ty); ctx.stroke();
    }
    ctx.fillStyle = '#64748b'; ctx.font = '500 10px Inter'; ctx.textAlign = 'center';
    ['ENCODE','ENTANGLE','ROTATE','ENTANGLE','ROTATE','','MEASURE'].forEach((l, i) => { if (l) ctx.fillText(l, gx[i], 30); });
    gate(gx[0], wy[0], 'RY(T)', '#22d3ee', 'rgba(34,211,238,0.12)');
    gate(gx[0], wy[1], 'RY(H)', '#22d3ee', 'rgba(34,211,238,0.12)');
    gate(gx[0], wy[2], 'RY(P)', '#22d3ee', 'rgba(34,211,238,0.12)');
    gate(gx[0], wy[3], 'RY(μ)', '#22d3ee', 'rgba(34,211,238,0.12)');
    const cc = '#a78bfa';
    cnot(gx[1] - 20, wy[0], wy[1], cc); cnot(gx[1] + 20, wy[1], wy[2], cc); cnot(gx[1] + 50, wy[2], wy[3], cc);
    wy.forEach(y => gate(gx[2], y, 'RZ·RX', '#fb923c', 'rgba(251,146,60,0.12)'));
    cnot(gx[3] - 15, wy[0], wy[2], cc); cnot(gx[3] + 15, wy[1], wy[3], cc);
    wy.forEach(y => gate(gx[4], y, 'RZ·RX', '#fb923c', 'rgba(251,146,60,0.12)'));
    wy.forEach((y, i) => gate(gx[6], y, `⟨Z${i}⟩`, '#4ade80', 'rgba(74,222,128,0.12)'));
    [185, 290, 400, 510, 620].forEach(x => {
        ctx.strokeStyle = 'rgba(99,179,237,0.06)'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(x, 45); ctx.lineTo(x, 350); ctx.stroke(); ctx.setLineDash([]);
    });
}

function initParticles() {
    const canvas = document.getElementById('particle-canvas');
    const ctx = canvas.getContext('2d');
    let w, h; const ps = [];
    function resize() { w = canvas.width = innerWidth; h = canvas.height = innerHeight; }
    resize(); addEventListener('resize', resize);
    for (let i = 0; i < 50; i++) ps.push({ x: Math.random() * w, y: Math.random() * h, vx: (Math.random() - 0.5) * 0.3, vy: (Math.random() - 0.5) * 0.3, r: Math.random() * 2 + 0.5, c: Math.random() > 0.5 ? 'rgba(34,211,238,0.3)' : 'rgba(167,139,250,0.3)' });
    (function anim() {
        ctx.clearRect(0, 0, w, h);
        ps.forEach(p => { p.x += p.vx; p.y += p.vy; if (p.x < 0) p.x = w; if (p.x > w) p.x = 0; if (p.y < 0) p.y = h; if (p.y > h) p.y = 0; ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fillStyle = p.c; ctx.fill(); });
        for (let i = 0; i < ps.length; i++) for (let j = i + 1; j < ps.length; j++) { const d = Math.hypot(ps[i].x - ps[j].x, ps[i].y - ps[j].y); if (d < 150) { ctx.strokeStyle = `rgba(34,211,238,${0.06 * (1 - d / 150)})`; ctx.lineWidth = 0.5; ctx.beginPath(); ctx.moveTo(ps[i].x, ps[i].y); ctx.lineTo(ps[j].x, ps[j].y); ctx.stroke(); } }
        requestAnimationFrame(anim);
    })();
}

function initSectionObserver() {
    const obs = new IntersectionObserver(entries => { entries.forEach(e => { if (e.isIntersecting) e.target.classList.add('visible'); }); }, { threshold: 0.1 });
    document.querySelectorAll('.section').forEach(s => obs.observe(s));
}
