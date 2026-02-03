const videoInput = document.getElementById('videoInput');
const fileName = document.getElementById('fileName');
const analyzeBtn = document.getElementById('analyzeBtn');
const statusBox = document.getElementById('status');
const results = document.getElementById('results');
const totalShotsEl = document.getElementById('totalShots');
const totalMakesEl = document.getElementById('totalMakes');
const totalPctEl = document.getElementById('totalPct');
const zoneTable = document.getElementById('zoneTable');
const shotTable = document.getElementById('shotTable');
const warningsEl = document.getElementById('warnings');
const courtScrollHintEl = document.getElementById('courtScrollHint');
const rimScrollHintEl = document.getElementById('rimScrollHint');
const clipViewerEl = document.getElementById('clipViewer');
const clipVideoEl = document.getElementById('clipVideo');
const clipMetaEl = document.getElementById('clipMeta');
const courtCalibrationEl = document.getElementById('courtCalibration');
const courtCalibImage = document.getElementById('courtCalibImage');
const courtCalibCanvas = document.getElementById('courtCalibCanvas');
const courtConfirmBtn = document.getElementById('courtConfirm');
const courtResetBtn = document.getElementById('courtReset');
const courtDismissBtn = document.getElementById('courtDismiss');
const netZoneCalibrationEl = document.getElementById('rimCalibration');
const netZoneCalibImage = document.getElementById('rimCalibImage');
const netZoneCalibCanvas = document.getElementById('rimCalibCanvas');
const netZoneConfirmBtn = document.getElementById('rimConfirm');
const netZoneDismissBtn = document.getElementById('rimDismiss');
const netZoneHintEl = document.getElementById('rimCalibHint');
const resetCalibrationBtn = document.getElementById('resetCalibrationBtn');
const buildBadgeEl = document.getElementById('buildBadge');
const collectTrainingDataEl = document.getElementById('collectTrainingData');
let statusPoll = null;
let selectedFile = null;
let courtSelection = [];
let courtCalibrationMeta = null;
let netZoneSelection = null;
let netZoneCalibrationMeta = null;
let calibrationState = null;
let currentResults = null;

const ZONE_LABELS = {
    restricted_area: 'Restricted Area',
    paint: 'Paint',
    mid_range: 'Mid Range',
    left_corner_3: 'Left Corner 3',
    right_corner_3: 'Right Corner 3',
    left_wing_3: 'Left Wing 3',
    right_wing_3: 'Right Wing 3',
    top_of_key_3: 'Top of Key 3',
    left_baseline_2: 'Left Baseline 2',
    right_baseline_2: 'Right Baseline 2',
    left_wing_2: 'Left Wing 2',
    right_wing_2: 'Right Wing 2',
    unknown: 'Unknown'
};

const COURT_LANDMARKS = [
    { key: 'basket', label: 'Basket Center', required: true },
    { key: 'free_throw', label: 'Free Throw Line', required: true },
    { key: 'left_wing', label: 'Left 3PT Wing', required: true },
    { key: 'right_wing', label: 'Right 3PT Wing', required: true },
    { key: 'baseline_left', label: 'Left Baseline Corner', required: true },
    { key: 'baseline_right', label: 'Right Baseline Corner', required: true },
    { key: 'top_of_key', label: 'Top of Key', required: false }
];

const LANDMARK_HELP = {
    basket: {
        title: 'Basket center',
        desc: 'Click the middle of the hoop ring (center of the circle).',
        tip: 'Not the net or the pole.'
    },
    free_throw: {
        title: 'Free throw line center',
        desc: 'Click the middle of the free throw line (15 ft from the hoop).',
        tip: 'It is a straight line across the lane.'
    },
    left_wing: {
        title: 'Left 3PT wing',
        desc: 'Click the arc on the left side, around free throw line height.',
        tip: 'This is NOT the corner.'
    },
    right_wing: {
        title: 'Right 3PT wing',
        desc: 'Click the arc on the right side, around free throw line height.',
        tip: 'This is NOT the corner.'
    },
    baseline_left: {
        title: 'Left baseline corner',
        desc: 'Click the corner where the left sideline meets the baseline.',
        tip: 'Near the corner three spot.'
    },
    baseline_right: {
        title: 'Right baseline corner',
        desc: 'Click the corner where the right sideline meets the baseline.',
        tip: 'Near the corner three spot.'
    },
    top_of_key: {
        title: 'Top of key',
        desc: 'Click the top of the 3PT arc, straight above the hoop.',
        tip: 'Optional, improves accuracy.'
    }
};

const COURT_COLORS = {
    basket: '#ff4d4d',
    free_throw: '#4dff8f',
    left_wing: '#4da3ff',
    right_wing: '#ff7ad1',
    baseline_left: '#a37dff',
    baseline_right: '#ffb74d',
    top_of_key: '#ffd54d'
};

videoInput.addEventListener('change', () => {
    if (videoInput.files && videoInput.files[0]) {
        selectedFile = videoInput.files[0];
        fileName.textContent = selectedFile.name;
        analyzeBtn.disabled = false;
        courtSelection = [];
        courtCalibrationMeta = null;
        netZoneSelection = null;
        netZoneCalibrationMeta = null;
        hideClipViewer();
        hideCourtCalibration();
        hideNetZoneCalibration();
    } else {
        selectedFile = null;
        fileName.textContent = 'No file selected';
        analyzeBtn.disabled = true;
    }
});

async function loadBuildBadge() {
    if (!buildBadgeEl) return;
    try {
        const res = await fetch('/api/shotlab_build');
        if (!res.ok) throw new Error('build request failed');
        const data = await res.json();
        if (data && data.build_id) {
            buildBadgeEl.textContent = `build: ${data.build_id}`;
        }
    } catch (error) {
        buildBadgeEl.textContent = 'build: unavailable';
    }
}

loadBuildBadge();

analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    runAnalysis();
});

if (resetCalibrationBtn) {
    resetCalibrationBtn.addEventListener('click', async () => {
        const confirmReset = window.confirm(
            'Clear the saved basket calibration? You will be asked to mark it again on your next upload.'
        );
        if (!confirmReset) return;
        try {
            await fetch('/api/reset_calibration', { method: 'POST' });
            setStatus('Calibration cleared (court + basket). You will be prompted to recalibrate on next upload.');
        } catch (error) {
            setStatus('Unable to clear calibration.');
        }
    });
}


function setStatus(message) {
    statusBox.textContent = message;
    statusBox.classList.remove('hidden');
}

function showProgress(message) {
    setStatus(message);
    statusBox.classList.add('loading');
}

function hideProgress() {
    statusBox.classList.remove('loading');
}

function startStatusPoll() {
    stopStatusPoll();
    statusPoll = setInterval(async () => {
        try {
            const response = await fetch('/api/shotlab_status');
            if (!response.ok) return;
            const data = await response.json();
            if (!data || !data.stage) return;
            const pct = data.progress !== undefined ? Math.round(data.progress * 100) : null;
            const detail = data.detail ? ` — ${data.detail}` : '';
            const message = pct !== null
                ? `Processing (${data.stage}) ${pct}%${detail}`
                : `Processing (${data.stage})${detail}`;
            setStatus(message);
        } catch (e) {
            // ignore polling errors
        }
    }, 2000);
}

function stopStatusPoll() {
    if (statusPoll) {
        clearInterval(statusPoll);
        statusPoll = null;
    }
}

function showCalibrationUI(frameBase64, type, autoCalibration) {
    const existing = document.getElementById('calibration-modal');
    if (existing) {
        existing.remove();
    }

    const mode = type === 'court' ? 'court' : 'net_zone';
    const autoNetZone = autoCalibration && autoCalibration.net_zone;
    const autoCourtLandmarks = autoCalibration && autoCalibration.landmarks;
    const autoConfidence = autoCalibration && typeof autoCalibration.confidence === 'number'
        ? autoCalibration.confidence
        : null;
    const autoMarkup = (autoNetZone || autoCourtLandmarks)
        ? `<div class="calibration-auto">Auto-detected ${mode === 'court' ? 'basket' : 'net zone'}${autoConfidence !== null ? ` (${Math.round(autoConfidence * 100)}% conf)` : ''}. Confirm or adjust.</div>`
        : '';

    const steps = [
        'Top-left corner at rim height',
        'Bottom-right corner at net bottom'
    ];
    const stepMarkup = steps.map((label, idx) => `
        <div class="instruction-step ${idx === 0 ? 'active' : ''}" id="calib-step-${idx}">
            <span class="step-number">${idx + 1}</span>
            <p>${label}</p>
        </div>
    `).join('');

    const landmarkMarkup = COURT_LANDMARKS.map((landmark) => `
        <button class="landmark-select ${landmark.required ? 'required' : ''}" data-landmark="${landmark.key}">
            <span>${landmark.label}</span>
            ${landmark.required ? '<span class="required-pill">Required</span>' : '<span class="optional-pill">Optional</span>'}
            <span class="landmark-check" data-check="${landmark.key}"></span>
        </button>
    `).join('');

    const instructionsMarkup = mode === 'court'
        ? `<div class="landmark-grid">${landmarkMarkup}</div><div class="landmark-status" id="landmark-status"></div>`
        : `<div class="calibration-instructions">${stepMarkup}</div>`;

    const modal = document.createElement('div');
    modal.id = 'calibration-modal';
    modal.className = 'calibration-modal';
    modal.innerHTML = `
        <div class="calibration-content">
            <div class="calibration-header">
                <h2>${mode === 'court' ? 'Quick setup — map the court' : 'Quick setup — mark the basket'}</h2>
                <p class="calibration-subtitle">Pick each landmark on the image. Required: basket + free throw + both wings + one baseline corner.</p>
            </div>
            ${autoMarkup}
            ${mode === 'court' ? `
                <div class="calibration-help">
                    <div class="help-card">
                        <h3>What to click</h3>
                        <ul class="help-list">
                            <li><strong>Basket center:</strong> middle of the rim circle.</li>
                            <li><strong>Free throw:</strong> middle of the free throw line.</li>
                            <li><strong>Left/Right wing:</strong> arc on the side, around free throw height.</li>
                            <li><strong>Baseline corner:</strong> court corner by the baseline (corner three spot).</li>
                        </ul>
                        <p class="help-note">Left/right are from the shooter facing the basket.</p>
                    </div>
                    <div class="help-card">
                        <h3>Quick diagram</h3>
                        <div class="court-mini">
                            <svg viewBox="0 0 240 160" role="img" aria-label="Half court landmark guide">
                                <rect x="10" y="10" width="220" height="140" rx="10" ry="10" fill="none" stroke="currentColor" stroke-width="2"/>
                                <line x1="10" y1="90" x2="230" y2="90" stroke="currentColor" stroke-width="1.5" opacity="0.5"/>
                                <circle cx="120" cy="20" r="8" fill="none" stroke="currentColor" stroke-width="2"/>
                                <circle cx="120" cy="52" r="18" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.6"/>
                                <path d="M 40 90 A 80 80 0 0 1 200 90" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.6"/>
                                <circle cx="120" cy="20" r="3" fill="currentColor"/>
                                <circle cx="120" cy="90" r="3" fill="currentColor"/>
                                <circle cx="65" cy="80" r="3" fill="currentColor"/>
                                <circle cx="175" cy="80" r="3" fill="currentColor"/>
                                <circle cx="25" cy="140" r="3" fill="currentColor"/>
                                <circle cx="215" cy="140" r="3" fill="currentColor"/>
                                <text x="130" y="18" font-size="10" fill="currentColor">B</text>
                                <text x="130" y="92" font-size="10" fill="currentColor">FT</text>
                                <text x="50" y="78" font-size="9" fill="currentColor">LW</text>
                                <text x="185" y="78" font-size="9" fill="currentColor">RW</text>
                                <text x="12" y="154" font-size="9" fill="currentColor">BL</text>
                                <text x="200" y="154" font-size="9" fill="currentColor">BR</text>
                            </svg>
                        </div>
                    </div>
                </div>
                ${instructionsMarkup}
                <div class="landmark-hint" id="landmark-hint">Select a landmark to see a quick tip.</div>
            ` : instructionsMarkup}
            <div class="canvas-container">
                <canvas id="calibration-canvas"></canvas>
                <div class="helper-overlay" id="calibration-overlay">
                    <div class="crosshair"></div>
                </div>
            </div>
            <div class="calibration-actions">
                <button class="btn-secondary" id="calibration-reset">${mode === 'court' ? 'Reset Landmarks' : 'Start Over'}</button>
                <button class="btn-primary" id="calibration-use" disabled>Use This Setting</button>
            </div>
        </div>
    `;
    document.body.appendChild(modal);

    const canvas = modal.querySelector('#calibration-canvas');
    const ctx = canvas.getContext('2d');
    const useBtn = modal.querySelector('#calibration-use');
    const resetBtn = modal.querySelector('#calibration-reset');
    if (autoNetZone && resetBtn) {
        resetBtn.textContent = 'Adjust manually';
    }

    const img = new Image();
    img.onload = () => {
        const maxWidth = 900;
        const scale = Math.min(1, maxWidth / img.width);
        canvas.width = img.width * scale;
        canvas.height = img.height * scale;
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        calibrationState = {
            modal,
            canvas,
            ctx,
            img,
            points: [],
            landmarks: {},
            activeLandmark: null,
            scale,
            mode,
            source: autoNetZone || autoCourtLandmarks ? 'auto' : 'manual',
            autoSuggested: Boolean(autoNetZone || autoCourtLandmarks),
            autoCalibration
        };
        canvas.addEventListener('click', handleCalibrationClick);
        canvas.addEventListener('mousemove', handleCalibrationHover);

        if (mode === 'net_zone' && autoNetZone) {
            const x1 = autoNetZone.x1_norm * canvas.width;
            const y1 = autoNetZone.y1_norm * canvas.height;
            const x2 = autoNetZone.x2_norm * canvas.width;
            const y2 = autoNetZone.y2_norm * canvas.height;
            calibrationState.points = [
                { x: x1, y: y1 },
                { x: x2, y: y2 }
            ];
            redrawCalibrationCanvas();
            updateCalibrationSteps();
        }

        if (mode === 'court' && autoCourtLandmarks && autoCourtLandmarks.basket) {
            const basket = autoCourtLandmarks.basket;
            calibrationState.landmarks.basket = {
                x: basket.x_norm * canvas.width,
                y: basket.y_norm * canvas.height
            };
            updateCalibrationSteps();
            redrawCalibrationCanvas();
        }
    };
    if (frameBase64 && frameBase64.startsWith('data:')) {
        img.src = frameBase64;
    } else {
        img.src = `data:image/jpeg;base64,${frameBase64}`;
    }

    if (mode === 'court') {
        const buttons = modal.querySelectorAll('.landmark-select');
        buttons.forEach((btn) => {
            btn.addEventListener('click', () => {
                const key = btn.dataset.landmark;
                calibrationState.activeLandmark = key;
                calibrationState.source = 'manual';
                buttons.forEach((b) => b.classList.remove('active'));
                btn.classList.add('active');
                const hint = modal.querySelector('#landmark-hint');
                if (hint && LANDMARK_HELP[key]) {
                    hint.innerHTML = `<strong>${LANDMARK_HELP[key].title}:</strong> ${LANDMARK_HELP[key].desc} <span>${LANDMARK_HELP[key].tip}</span>`;
                }
            });
        });
    }

    resetBtn.addEventListener('click', resetCalibrationUI);
    useBtn.addEventListener('click', submitCalibration);
}

function handleCalibrationHover(event) {
    if (!calibrationState) return;
    const overlay = calibrationState.modal.querySelector('#calibration-overlay');
    if (!overlay) return;
    const rect = calibrationState.canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    overlay.style.left = `${x}px`;
    overlay.style.top = `${y}px`;
}

function handleCalibrationClick(event) {
    if (!calibrationState) return;
    const rect = calibrationState.canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * (calibrationState.canvas.width / rect.width);
    const y = (event.clientY - rect.top) * (calibrationState.canvas.height / rect.height);

    if (calibrationState.mode === 'court') {
        if (!calibrationState.activeLandmark) {
            alert('Select a landmark button first.');
            return;
        }
        calibrationState.landmarks[calibrationState.activeLandmark] = { x, y };
        calibrationState.activeLandmark = null;
        const buttons = calibrationState.modal.querySelectorAll('.landmark-select');
        buttons.forEach((btn) => btn.classList.remove('active'));
        redrawCalibrationCanvas();
        updateCalibrationSteps();
        return;
    }

    const maxPoints = 2;
    if (calibrationState.points.length >= maxPoints) return;
    calibrationState.points.push({ x, y });
    redrawCalibrationCanvas();
    updateCalibrationSteps();
}

function redrawCalibrationCanvas() {
    if (!calibrationState) return;
    const { ctx, canvas, img, points, mode, landmarks } = calibrationState;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(111, 255, 143, 0.95)';
    ctx.fillStyle = 'rgba(111, 255, 143, 0.9)';

    if (mode === 'court') {
        Object.entries(landmarks || {}).forEach(([name, pos]) => {
            const color = COURT_COLORS[name] || '#6fff8f';
            ctx.strokeStyle = color;
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, 8, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = '#101010';
            ctx.font = 'bold 12px Space Grotesk, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(name.replace('_', ' ').toUpperCase(), pos.x, pos.y - 14);
            ctx.fillStyle = color;
        });
        return;
    }

    if (mode === 'net_zone') {
        if (points[0]) {
            ctx.beginPath();
            ctx.arc(points[0].x, points[0].y, 7, 0, Math.PI * 2);
            ctx.fill();
            ctx.font = 'bold 14px Space Grotesk, sans-serif';
            ctx.fillText('RIM', points[0].x + 12, points[0].y - 8);
        }
        if (points.length >= 2) {
            const p1 = points[0];
            const p2 = points[1];
            const left = Math.min(p1.x, p2.x);
            const top = Math.min(p1.y, p2.y);
            const width = Math.abs(p2.x - p1.x);
            const height = Math.abs(p2.y - p1.y);
            ctx.strokeRect(left, top, width, height);
            ctx.fillStyle = 'rgba(111, 255, 143, 0.12)';
            ctx.fillRect(left, top, width, height);
            ctx.fillStyle = 'rgba(111, 255, 143, 0.9)';
            ctx.fillText('NET', left + width - 36, top + height + 18);
        }
        return;
    }

    if (mode === 'court') {
        if (points.length >= 2) {
            ctx.beginPath();
            points.forEach((pt, idx) => {
                if (idx === 0) {
                    ctx.moveTo(pt.x, pt.y);
                } else {
                    ctx.lineTo(pt.x, pt.y);
                }
            });
            ctx.stroke();
        }
        points.forEach((pt, idx) => {
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#101010';
            ctx.font = 'bold 12px Space Grotesk, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(String(idx + 1), pt.x, pt.y + 0.5);
            ctx.fillStyle = 'rgba(111, 255, 143, 0.9)';
        });
    }
}

function updateCalibrationSteps() {
    if (!calibrationState) return;
    if (calibrationState.mode === 'court') {
        const buttons = calibrationState.modal.querySelectorAll('.landmark-select');
        buttons.forEach((btn) => {
            const key = btn.dataset.landmark;
            const check = calibrationState.modal.querySelector(`[data-check=\"${key}\"]`);
            if (calibrationState.landmarks[key]) {
                btn.classList.add('selected');
                if (check) check.textContent = '✓';
            } else {
                btn.classList.remove('selected');
                if (check) check.textContent = '';
            }
        });
        const statusEl = calibrationState.modal.querySelector('#landmark-status');
        const ready = isCourtReady(calibrationState.landmarks);
        if (statusEl) {
            const count = Object.keys(calibrationState.landmarks || {}).length;
            statusEl.textContent = ready
                ? `Ready: ${count} landmark(s) selected.`
                : `Need basket, free throw, both wings, and one baseline corner (${count} selected).`;
            statusEl.classList.toggle('ready', ready);
        }
        const useBtn = calibrationState.modal.querySelector('#calibration-use');
        if (useBtn) {
            useBtn.disabled = !ready;
            useBtn.classList.toggle('pulse', ready);
        }
        return;
    }

    const steps = calibrationState.modal.querySelectorAll('.instruction-step');
    steps.forEach((step, idx) => {
        step.classList.remove('active', 'complete');
        if (idx < calibrationState.points.length) {
            step.classList.add('complete');
        } else if (idx === calibrationState.points.length) {
            step.classList.add('active');
        }
    });
    const useBtn = calibrationState.modal.querySelector('#calibration-use');
    const maxPoints = 2;
    if (useBtn) {
        useBtn.disabled = calibrationState.points.length < maxPoints;
        useBtn.classList.toggle('pulse', calibrationState.points.length >= maxPoints);
    }
}

function isCourtReady(landmarks) {
    if (!landmarks) return false;
    if (!landmarks.basket || !landmarks.free_throw) return false;
    if (!landmarks.left_wing || !landmarks.right_wing) return false;
    if (!landmarks.baseline_left && !landmarks.baseline_right) return false;
    return Object.keys(landmarks).length >= 5;
}

function resetCalibrationUI() {
    if (!calibrationState) return;
    const { ctx, canvas, img } = calibrationState;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    calibrationState.points = [];
    calibrationState.landmarks = {};
    calibrationState.source = 'manual';
    if (calibrationState.mode === 'court' && calibrationState.autoCalibration?.landmarks?.basket) {
        const basket = calibrationState.autoCalibration.landmarks.basket;
        calibrationState.landmarks.basket = {
            x: basket.x_norm * canvas.width,
            y: basket.y_norm * canvas.height
        };
        calibrationState.source = 'auto';
    }
    redrawCalibrationCanvas();
    updateCalibrationSteps();
}

async function submitCalibration() {
    if (!calibrationState) return;
    if (calibrationState.mode === 'net_zone' && calibrationState.points.length < 2) return;
    const canvas = calibrationState.canvas;
    if (calibrationState.mode === 'court') {
        if (!isCourtReady(calibrationState.landmarks)) return;
    } else {
        const maxPoints = 2;
        if (calibrationState.points.length < maxPoints) return;
    }

    showProgress('Saving calibration...');
    try {
        let response;
        if (calibrationState.mode === 'court') {
            const landmarks = {};
            Object.entries(calibrationState.landmarks).forEach(([key, pt]) => {
                landmarks[key] = {
                    x_norm: pt.x / canvas.width,
                    y_norm: pt.y / canvas.height
                };
            });
            response = await fetch('/api/save_court_calibration', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    landmarks,
                    source: calibrationState.source,
                    auto_landmarks: calibrationState.autoCalibration?.landmarks || null
                })
            });
        } else {
            const [p1, p2] = calibrationState.points;
            const x1 = Math.min(p1.x, p2.x);
            const y1 = Math.min(p1.y, p2.y);
            const x2 = Math.max(p1.x, p2.x);
            const y2 = Math.max(p1.y, p2.y);
            const netZone = {
                x1_norm: x1 / canvas.width,
                y1_norm: y1 / canvas.height,
                x2_norm: x2 / canvas.width,
                y2_norm: y2 / canvas.height
            };
            response = await fetch('/api/save_calibration', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    ...netZone,
                    source: calibrationState.source,
                    auto_confidence: calibrationState.autoCalibration?.confidence ?? null,
                    auto_net_zone: calibrationState.autoCalibration?.net_zone ?? null
                })
            });
        }
        const data = await response.json();
        if (!data.success) {
            throw new Error(data.error || 'Calibration failed');
        }
        if (calibrationState.modal) {
            calibrationState.modal.remove();
        }
        calibrationState = null;
        showProgress('Processing with saved calibration...');
        runAnalysis();
    } catch (error) {
        hideProgress();
        setStatus(`Calibration failed: ${error.message}`);
    }
}

async function runAnalysis() {
    if (!selectedFile) return;
    setStatus('Uploading and analyzing... This can take a minute.');
    showProgress('Analyzing your shots...');
    analyzeBtn.disabled = true;
    courtConfirmBtn.disabled = true;
    netZoneConfirmBtn.disabled = true;
    hideClipViewer();
    startStatusPoll();

    const formData = new FormData();
    formData.append('video', selectedFile);
    const allowTraining = collectTrainingDataEl ? collectTrainingDataEl.checked : true;
    formData.append('collect_training_data', allowTraining ? 'true' : 'false');

    try {
        const response = await fetch('/api/process_shotlab_v4', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        if (data.needs_calibration) {
            stopStatusPoll();
            hideProgress();
            analyzeBtn.disabled = false;
            showCalibrationUI(
                data.calibration_frame || data.calibrationFrame || data.frame || '',
                data.calibration_type || 'net_zone',
                data.auto_calibration || null
            );
            if (data.message) {
                setStatus(data.message);
            } else {
                setStatus('Quick setup needed — mark the basket once to continue.');
            }
            return;
        }
        if (data.calibration && (data.calibration.court_required || data.calibration.net_zone_required)) {
            stopStatusPoll();
            hideProgress();
            analyzeBtn.disabled = false;
            const needsCourt = data.calibration.court_required;
            const calibrationType = needsCourt ? 'court' : 'net_zone';
            const courtFrame = data.calibration.court ? data.calibration.court.court_frame : null;
            const netZoneFrame = data.calibration.net_zone ? (data.calibration.net_zone.net_zone_frame || data.calibration.net_zone.rim_frame) : null;
            showCalibrationUI(
                needsCourt ? (courtFrame || data.calibration_frame || '') : (netZoneFrame || data.calibration_frame || ''),
                calibrationType,
                data.auto_calibration || null
            );
            setStatus(data.message || 'Quick setup needed — mark the basket once to continue.');
            return;
        }
        if (!data.success) {
            throw new Error(data.error || 'Analysis failed');
        }
        renderResults(data);
        setStatus('Analysis complete.');
    } catch (error) {
        setStatus(`Error: ${error.message}`);
    } finally {
        stopStatusPoll();
        hideProgress();
        analyzeBtn.disabled = false;
        courtConfirmBtn.disabled = courtSelection.length !== 4;
        netZoneConfirmBtn.disabled = !isNetZoneReady();
    }
}

function renderResults(data) {
    currentResults = data;
    results.classList.remove('hidden');

    const totalAttempts = data.total_attempts || 0;
    const totalMakes = data.total_makes || 0;
    const pct = totalAttempts > 0 ? (totalMakes / totalAttempts) * 100 : 0;

    totalShotsEl.textContent = totalAttempts;
    totalMakesEl.textContent = totalMakes;
    totalPctEl.textContent = `${pct.toFixed(1)}%`;

    renderHeatmap(data.zone_stats || {});

    zoneTable.innerHTML = '';
    const zones = Object.entries(data.zone_stats || {}).sort((a, b) => b[1].attempts - a[1].attempts);
    if (zones.length === 0) {
        zoneTable.innerHTML = '<tr><td colspan="5">No zone data available.</td></tr>';
    } else {
        zones.forEach(([zone, stats]) => {
            const zoneLabel = ZONE_LABELS[zone] || zone;
            const attempts = stats.attempts || 0;
            const makes = stats.makes || 0;
            const completion = stats.percentage !== undefined ? stats.percentage.toFixed(1) : '0.0';
            const score = stats.shotsync_score !== null && stats.shotsync_score !== undefined
                ? stats.shotsync_score.toFixed(1)
                : '—';
            const benchmark = stats.benchmark !== null && stats.benchmark !== undefined
                ? stats.benchmark.toFixed(1)
                : '—';

            zoneTable.insertAdjacentHTML('beforeend', `
                <tr>
                    <td>${zoneLabel}</td>
                    <td>${attempts}</td>
                    <td>${makes}</td>
                    <td>${completion}%</td>
                    <td>${score} <span class="muted">(bench ${benchmark})</span></td>
                </tr>
            `);
        });
    }

    shotTable.innerHTML = '';
    const shots = data.shots || [];
    if (shots.length === 0) {
        shotTable.innerHTML = '<tr><td colspan="4">No shots detected.</td></tr>';
        hideClipViewer();
    } else {
        shots.forEach((shot) => {
            const zoneLabel = ZONE_LABELS[shot.zone] || shot.zone || 'Unknown';
            const result = shot.outcome === 'make' ? 'Make' : shot.outcome === 'miss' ? 'Miss' : 'Unknown';
            const badgeClass = shot.outcome === 'make' ? 'make' : shot.outcome === 'miss' ? 'miss' : 'unknown';
            const score = shot.shotsync_score !== null && shot.shotsync_score !== undefined
                ? shot.shotsync_score.toFixed(1)
                : '—';
            const clipUrlAttr = shot.clip_url ? `data-clip-url="${shot.clip_url}"` : '';
            const clipStartAttr = Number.isFinite(shot.clip_start) ? `data-clip-start="${shot.clip_start.toFixed(3)}"` : '';
            const clipEndAttr = Number.isFinite(shot.clip_end) ? `data-clip-end="${shot.clip_end.toFixed(3)}"` : '';
            const videoUrlAttr = shot.video_url ? `data-video-url="${shot.video_url}"` : '';
            const shotMeta = `${zoneLabel} • ${result}`;

            shotTable.insertAdjacentHTML('beforeend', `
                <tr class="shot-row" ${clipUrlAttr} ${clipStartAttr} ${clipEndAttr} ${videoUrlAttr}
                    data-shot-meta="${shotMeta}" data-shot-index="${shot.shot_number - 1}">
                    <td>${shot.shot_number}</td>
                    <td>${zoneLabel}</td>
                    <td><span class="badge ${badgeClass}">${result}</span></td>
                    <td>${score}</td>
                    <td><button class="btn-remove" data-shot-index="${shot.shot_number - 1}">Remove</button></td>
                </tr>
            `);
        });

        // Wire click handlers after rows are rendered.
        const rows = shotTable.querySelectorAll('tr.shot-row');
        rows.forEach((row) => {
            row.addEventListener('click', () => {
                const clipUrl = row.getAttribute('data-clip-url');
                const videoUrl = row.getAttribute('data-video-url');
                const clipStart = parseFloat(row.getAttribute('data-clip-start'));
                const clipEnd = parseFloat(row.getAttribute('data-clip-end'));
                const meta = row.getAttribute('data-shot-meta') || 'Shot replay';
                if (clipUrl || videoUrl) {
                    showClipViewer({ clipUrl, videoUrl, clipStart, clipEnd }, meta);
                }
            });
        });

        const removeButtons = shotTable.querySelectorAll('.btn-remove');
        removeButtons.forEach((btn) => {
            btn.addEventListener('click', (event) => {
                event.stopPropagation();
                const index = Number(btn.getAttribute('data-shot-index'));
                if (Number.isFinite(index)) {
                    removeShotAt(index);
                }
            });
        });
    }

    if (data.warnings && data.warnings.length) {
        warningsEl.classList.remove('hidden');
        warningsEl.textContent = `Warnings: ${data.warnings.join(', ')}`;
    } else {
        warningsEl.classList.add('hidden');
        warningsEl.textContent = '';
    }

    if (data.debug) {
        const parts = [];
        const shots = data.debug.shots || {};
        const pose = data.debug.pose || {};
        const ball = data.debug.ball || {};
        const court = data.debug.court || {};
        const rim = data.debug.rim || {};
        const netZone = data.debug.net_zone || {};
        const shotDet = (pose.shot_detection || {});

        if (shots.shot_attempts !== undefined) {
            parts.push(`shots=${shots.shot_attempts}`);
        }
        if (shots.outcome_reasons) {
            const reasons = Object.entries(shots.outcome_reasons)
                .map(([key, value]) => `${key}:${value}`)
                .join(',');
            if (reasons) {
                parts.push(`outcomes=${reasons}`);
            }
        }
        if (pose.state_counts) {
            const pre = pose.state_counts.pre_shot || 0;
            const follow = pose.state_counts.follow_through || 0;
            parts.push(`pose(pre=${pre}, follow=${follow})`);
        }
        if (shotDet.follow_entries !== undefined) {
            const vel = shotDet.velocity_candidates || 0;
            const repl = shotDet.replaced_close_candidate || 0;
            const seg = shotDet.follow_segments || 0;
            const allowFollow = shotDet.allow_follow_only ? 1 : 0;
            parts.push(`shotDet(follow=${shotDet.follow_entries}, seg=${seg}, vel=${vel}, followOnly=${shotDet.follow_only_used || 0}, allowFollow=${allowFollow}, replaced=${repl})`);
        }
        if (shotDet.mode) {
            parts.push(`mode=${shotDet.mode}`);
        }
        if (shotDet.shots_detected !== undefined) {
            parts.push(`shots=${shotDet.shots_detected}`);
        }
        if (shotDet.ball_filter) {
            const kept = shotDet.ball_filter.kept ?? 0;
            const dropped = shotDet.ball_filter.dropped ?? 0;
            parts.push(`ballFilter(kept=${kept}, dropped=${dropped})`);
        }
        if (shotDet.dedupe) {
            const kept = shotDet.dedupe.kept ?? 0;
            const dropped = shotDet.dedupe.dropped ?? 0;
            parts.push(`dedupe(kept=${kept}, dropped=${dropped})`);
        }
        if (ball.tracks !== undefined) {
            parts.push(`ball(tracks=${ball.tracks}, timeouts=${ball.timeouts || 0})`);
        }
        if (court.court_transform_available === false) {
            parts.push('court_transform=missing');
        }
        if (netZone.available === false) {
            parts.push('net_zone=missing');
        } else if (rim.available === false) {
            parts.push('rim=missing');
        }
        if (data.calibration && data.calibration.court_required) {
            parts.push('court=needs_clicks');
        }
        if (data.calibration && data.calibration.net_zone_required) {
            parts.push('net_zone=needs_box');
        } else if (data.calibration && data.calibration.rim_required) {
            parts.push('rim=needs_click');
        }

        if (parts.length) {
            warningsEl.classList.remove('hidden');
            const prefix = warningsEl.textContent ? `${warningsEl.textContent} | ` : '';
            warningsEl.textContent = `${prefix}Debug: ${parts.join(' | ')}`;
        }
    }
}

function buildZoneStatsFromShots(shots, baseZoneStats = {}) {
    const stats = {};
    shots.forEach((shot) => {
        const zone = shot.zone || 'unknown';
        if (!stats[zone]) {
            stats[zone] = {
                attempts: 0,
                makes: 0,
                score_total: 0,
                score_count: 0,
                benchmark: baseZoneStats[zone]?.benchmark ?? null,
                benchmark_std: baseZoneStats[zone]?.benchmark_std ?? null
            };
        }
        stats[zone].attempts += 1;
        if (shot.outcome === 'make') {
            stats[zone].makes += 1;
        }
        if (shot.shotsync_score !== null && shot.shotsync_score !== undefined) {
            stats[zone].score_total += shot.shotsync_score;
            stats[zone].score_count += 1;
        }
    });

    const finalStats = {};
    Object.entries(stats).forEach(([zone, entry]) => {
        const attempts = entry.attempts;
        const makes = entry.makes;
        finalStats[zone] = {
            attempts,
            makes,
            percentage: attempts > 0 ? (makes / attempts) * 100.0 : 0.0,
            shotsync_score: entry.score_count > 0 ? entry.score_total / entry.score_count : null,
            benchmark: entry.benchmark,
            benchmark_std: entry.benchmark_std
        };
    });
    return finalStats;
}

function removeShotAt(index) {
    if (!currentResults || !Array.isArray(currentResults.shots)) return;
    if (index < 0 || index >= currentResults.shots.length) return;
    currentResults.shots.splice(index, 1);
    currentResults.shots.forEach((shot, idx) => {
        shot.shot_number = idx + 1;
    });
    currentResults.total_attempts = currentResults.shots.length;
    currentResults.total_makes = currentResults.shots.filter((shot) => shot.outcome === 'make').length;
    currentResults.zone_stats = buildZoneStatsFromShots(currentResults.shots, currentResults.zone_stats || {});
    renderResults(currentResults);
}

function showClipViewer({ clipUrl, videoUrl, clipStart, clipEnd }, metaText) {
    clipViewerEl.classList.remove('hidden');
    clipMetaEl.textContent = `${metaText} — loading clip...`;
    clipVideoEl.onerror = null;
    clipVideoEl.onloadeddata = null;
    clipVideoEl.onloadedmetadata = null;
    clipVideoEl.ontimeupdate = null;

    let fallbackStage = 0;
    clipVideoEl.onerror = () => {
        if (videoUrl && fallbackStage === 0) {
            fallbackStage = 1;
            clipMetaEl.textContent = `${metaText} — loading full video segment...`;
            clipVideoEl.src = videoUrl;
            clipVideoEl.load();
            return;
        }
        clipMetaEl.textContent = `${metaText} — clip still generating. Try again in a moment.`;
    };
    clipVideoEl.onloadeddata = () => {
        clipMetaEl.textContent = metaText;
    };
    clipVideoEl.onloadedmetadata = () => {
        if (videoUrl && Number.isFinite(clipStart)) {
            clipVideoEl.currentTime = clipStart;
            clipVideoEl.play().catch(() => {});
        }
    };
    clipVideoEl.ontimeupdate = () => {
        if (videoUrl && Number.isFinite(clipEnd) && clipVideoEl.currentTime >= clipEnd) {
            clipVideoEl.pause();
        }
    };

    if (videoUrl && Number.isFinite(clipStart)) {
        clipVideoEl.src = videoUrl;
    } else if (clipUrl) {
        clipVideoEl.src = clipUrl;
    }
    clipVideoEl.load();
}

function hideClipViewer() {
    clipViewerEl.classList.add('hidden');
    clipVideoEl.removeAttribute('src');
    clipMetaEl.textContent = 'Select a shot to view the clip.';
}

function syncCanvasToImage(imageEl, canvasEl) {
    const rect = imageEl.getBoundingClientRect();
    canvasEl.width = Math.max(1, Math.round(rect.width));
    canvasEl.height = Math.max(1, Math.round(rect.height));
}

function handleCourtCalibration(data) {
    const calibration = data.calibration || {};
    const courtCal = calibration.court;
    const needsCourt = Boolean(calibration.court_required && courtCal && courtCal.court_frame);
    if (!needsCourt) {
        hideCourtCalibration();
        if (courtScrollHintEl) {
            courtScrollHintEl.classList.add('hidden');
        }
        return;
    }
    showCalibrationUI(courtCal.court_frame, 'court', data.auto_calibration || null);
}

function hideCourtCalibration() {
    courtCalibrationEl.classList.add('hidden');
    courtCalibImage.removeAttribute('src');
    const ctx = courtCalibCanvas.getContext('2d');
    ctx.clearRect(0, 0, courtCalibCanvas.width || 1, courtCalibCanvas.height || 1);
}

function drawCourtMarkers() {
    const ctx = courtCalibCanvas.getContext('2d');
    ctx.clearRect(0, 0, courtCalibCanvas.width, courtCalibCanvas.height);
    if (!courtSelection.length) return;

    ctx.strokeStyle = '#ff6b3d';
    ctx.fillStyle = '#ff6b3d';
    ctx.lineWidth = 3;

    // Draw connecting lines in click order to help the user see the polygon.
    ctx.beginPath();
    courtSelection.forEach((pt, idx) => {
        const x = pt.x_norm * courtCalibCanvas.width;
        const y = pt.y_norm * courtCalibCanvas.height;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Draw numbered markers for each point.
    courtSelection.forEach((pt, idx) => {
        const x = pt.x_norm * courtCalibCanvas.width;
        const y = pt.y_norm * courtCalibCanvas.height;
        ctx.beginPath();
        ctx.arc(x, y, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#121212';
        ctx.font = '12px Space Grotesk, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(idx + 1), x, y + 0.5);
        ctx.fillStyle = '#ff6b3d';
    });
}

function handleNetZoneCalibration(data) {
    const calibration = data.calibration || {};
    const netZoneCal = calibration.net_zone || calibration.rim || {};
    const fallbackFrame = calibration.court && calibration.court.court_frame ? calibration.court.court_frame : null;
    const netZoneFrame = netZoneCal.net_zone_frame || netZoneCal.rim_frame || fallbackFrame;
    const netZoneMissing = data.analysis_skipped === 'net_zone_missing' ||
        data.analysis_skipped === 'rim_missing' ||
        (data.debug && data.debug.net_zone && data.debug.net_zone.available === false);
    const needsNetZone = Boolean((calibration.net_zone_required || netZoneMissing) && netZoneFrame);
    if (!needsNetZone) {
        hideNetZoneCalibration();
        if (rimScrollHintEl) {
            rimScrollHintEl.classList.add('hidden');
        }
        return;
    }
    if (rimScrollHintEl) {
        rimScrollHintEl.classList.remove('hidden');
    }
    netZoneCalibrationMeta = {
        ...netZoneCal,
        net_zone_frame: netZoneFrame,
        width: netZoneCal.width || (calibration.court ? calibration.court.width : undefined),
        height: netZoneCal.height || (calibration.court ? calibration.court.height : undefined)
    };
    netZoneSelection = {
        step: 1,
        topLeft: null,
        bottomRight: null
    };
    netZoneConfirmBtn.disabled = true;
    setNetZoneHint('Click the TOP-LEFT corner at rim height (left edge of the net).');
    netZoneCalibImage.src = `data:image/jpeg;base64,${netZoneFrame}`;
    netZoneCalibImage.onload = () => {
        syncCanvasToImage(netZoneCalibImage, netZoneCalibCanvas);
        drawNetZoneMarker();
    };
    netZoneCalibrationEl.classList.remove('hidden');
}

function hideNetZoneCalibration() {
    netZoneCalibrationEl.classList.add('hidden');
    netZoneCalibImage.removeAttribute('src');
    const ctx = netZoneCalibCanvas.getContext('2d');
    ctx.clearRect(0, 0, netZoneCalibCanvas.width || 1, netZoneCalibCanvas.height || 1);
}

function setNetZoneHint(message) {
    if (netZoneHintEl) {
        netZoneHintEl.textContent = message;
    }
}

function isNetZoneReady() {
    return Boolean(netZoneSelection && netZoneSelection.x1_norm !== undefined);
}

function drawNetZoneMarker() {
    const ctx = netZoneCalibCanvas.getContext('2d');
    ctx.clearRect(0, 0, netZoneCalibCanvas.width, netZoneCalibCanvas.height);
    if (!netZoneSelection || !netZoneSelection.topLeft) return;

    const tlx = netZoneSelection.topLeft.x_norm * netZoneCalibCanvas.width;
    const tly = netZoneSelection.topLeft.y_norm * netZoneCalibCanvas.height;
    ctx.fillStyle = '#ff6b3d';
    ctx.strokeStyle = '#ff6b3d';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(tlx, tly, 6, 0, Math.PI * 2);
    ctx.fill();

    if (!netZoneSelection.bottomRight) return;
    const brx = netZoneSelection.bottomRight.x_norm * netZoneCalibCanvas.width;
    const bry = netZoneSelection.bottomRight.y_norm * netZoneCalibCanvas.height;
    const x1 = Math.min(tlx, brx);
    const y1 = Math.min(tly, bry);
    const x2 = Math.max(tlx, brx);
    const y2 = Math.max(tly, bry);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    ctx.fillStyle = '#ff6b3d';
    ctx.font = '14px Space Grotesk, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('RIM', x1 + 6, y1 - 6);
    ctx.textBaseline = 'top';
    ctx.textAlign = 'right';
    ctx.fillText('NET', x2 - 6, y2 + 6);
}

netZoneCalibCanvas.addEventListener('click', (event) => {
    if (!netZoneCalibrationMeta) return;
    const rect = netZoneCalibCanvas.getBoundingClientRect();
    const x = Math.min(Math.max(0, event.clientX - rect.left), rect.width);
    const y = Math.min(Math.max(0, event.clientY - rect.top), rect.height);
    const point = {
        x_norm: rect.width > 0 ? x / rect.width : 0.5,
        y_norm: rect.height > 0 ? y / rect.height : 0.5
    };

    if (!netZoneSelection || netZoneSelection.step >= 3) {
        netZoneSelection = { step: 1, topLeft: null, bottomRight: null };
    }

    if (netZoneSelection.step === 1) {
        netZoneSelection.topLeft = point;
        netZoneSelection.bottomRight = null;
        netZoneSelection.step = 2;
        setNetZoneHint('Now click the BOTTOM-RIGHT corner at net bottom (right edge).');
    } else if (netZoneSelection.step === 2) {
        netZoneSelection.bottomRight = point;
        const x1 = Math.min(netZoneSelection.topLeft.x_norm, point.x_norm);
        const y1 = Math.min(netZoneSelection.topLeft.y_norm, point.y_norm);
        const x2 = Math.max(netZoneSelection.topLeft.x_norm, point.x_norm);
        const y2 = Math.max(netZoneSelection.topLeft.y_norm, point.y_norm);
        netZoneSelection.x1_norm = x1;
        netZoneSelection.y1_norm = y1;
        netZoneSelection.x2_norm = x2;
        netZoneSelection.y2_norm = y2;
        netZoneSelection.step = 3;
        setNetZoneHint('Net zone marked. Click "Re-run with Net Zone" to continue.');
        netZoneConfirmBtn.disabled = false;
    }

    drawNetZoneMarker();
});

netZoneConfirmBtn.addEventListener('click', () => {
    if (!isNetZoneReady()) return;
    runAnalysis(netZoneSelection);
});

netZoneDismissBtn.addEventListener('click', () => {
    netZoneSelection = null;
    netZoneConfirmBtn.disabled = true;
    hideNetZoneCalibration();
});

courtCalibCanvas.addEventListener('click', (event) => {
    if (!courtCalibrationMeta) return;
    const rect = courtCalibCanvas.getBoundingClientRect();
    const x = Math.min(Math.max(0, event.clientX - rect.left), rect.width);
    const y = Math.min(Math.max(0, event.clientY - rect.top), rect.height);
    const point = {
        x_norm: rect.width > 0 ? x / rect.width : 0.5,
        y_norm: rect.height > 0 ? y / rect.height : 0.5
    };
    if (courtSelection.length >= 4) {
        courtSelection = [point];
    } else {
        courtSelection.push(point);
    }
    drawCourtMarkers();
    courtConfirmBtn.disabled = courtSelection.length !== 4;
});

courtConfirmBtn.addEventListener('click', () => {
    if (courtSelection.length !== 4) return;
    runAnalysis();
});

courtResetBtn.addEventListener('click', () => {
    courtSelection = [];
    courtConfirmBtn.disabled = true;
    drawCourtMarkers();
});

courtDismissBtn.addEventListener('click', () => {
    courtSelection = [];
    courtConfirmBtn.disabled = true;
    hideCourtCalibration();
});

window.addEventListener('resize', () => {
    if (!courtCalibrationEl.classList.contains('hidden')) {
        syncCanvasToImage(courtCalibImage, courtCalibCanvas);
        drawCourtMarkers();
    }
    if (!netZoneCalibrationEl.classList.contains('hidden')) {
        syncCanvasToImage(netZoneCalibImage, netZoneCalibCanvas);
        drawNetZoneMarker();
    }
});

function renderHeatmap(zoneStats) {
    const zones = document.querySelectorAll('.heatmap [data-zone]');
    zones.forEach((shape) => {
        const zone = shape.dataset.zone;
        const stats = zoneStats[zone];
        let fill = '#1c1c1c';
        let titleText = `${ZONE_LABELS[zone] || zone}: no data`;

        if (stats && stats.attempts > 0) {
            const pct = stats.percentage || 0;
            const hue = Math.max(0, Math.min(120, (pct / 100) * 120));
            fill = `hsl(${hue}, 65%, 45%)`;
            titleText = `${ZONE_LABELS[zone] || zone}: ${pct.toFixed(1)}% (${stats.makes}/${stats.attempts})`;
        }

        shape.style.fill = fill;
        let title = shape.querySelector('title');
        if (!title) {
            title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
            shape.appendChild(title);
        }
        title.textContent = titleText;
    });
}
