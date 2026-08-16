// Global state
let allImagesData = [];
let activeImageIndex = 0;
let currentCells = [];
let activeCell = null;
let currentFilter = 'all';
let currentViewMode = 'overlay';
let imageScaleX = 1;
let imageScaleY = 1;

// DOM Elements
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const dropZone = document.getElementById('dropZone');
const fileNameHint = document.getElementById('fileNameHint');
const sampleSelect = document.getElementById('sampleSelect');
const loadSampleBtn = document.getElementById('loadSampleBtn');
const runAllSamplesBtn = document.getElementById('runAllSamplesBtn');
const DEFAULT_DEVICE_CHOICE = 'auto';
const modelStatus = document.getElementById('modelStatus');

const filterBar = document.getElementById('filterBar');
const emptyState = document.getElementById('emptyState');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingSubtext = document.getElementById('loadingSubtext');
const imageWrapper = document.getElementById('imageWrapper');
const mainImage = document.getElementById('mainImage');
const bboxOverlay = document.getElementById('bboxOverlay');
const tooltip = document.getElementById('tooltip');
const gallerySection = document.getElementById('gallerySection');
const galleryStrip = document.getElementById('galleryStrip');
const galleryCount = document.getElementById('galleryCount');

const panelEmpty = document.getElementById('panelEmpty');
const panelContent = document.getElementById('panelContent');
const cellIdBadge = document.getElementById('cellIdBadge');
const diagCard = document.getElementById('diagCard');
const diagTitle = document.getElementById('diagTitle');
const cellViewImg = document.getElementById('cellViewImg');
const viewerCaption = document.getElementById('viewerCaption');

// Colors by stage
const STAGE_COLORS = {
    'Healthy': '#10b981',
    'Ring': '#f59e0b',
    'Trophozoite': '#f97316',
    'Schizont': '#ef4444',
    'Gametocyte': '#8b5cf6'
};

// --- Initialization ---
document.addEventListener('DOMContentLoaded', () => {
    fetchSystemInfo();
    fetchSampleImages();
    setupEventListeners();
});

async function fetchSystemInfo() {
    try {
        const res = await fetch('/api/system-info');
        const data = await res.json();
        if (data.cuda_available) {
            modelStatus.innerHTML = `⚡ GPU Ready (${data.gpu_name})`;
            modelStatus.style.borderColor = 'rgba(16, 185, 129, 0.6)';
        } else {
            modelStatus.innerHTML = `🖥️ CPU Mode (Host CPU)`;
            modelStatus.style.borderColor = 'rgba(245, 158, 11, 0.6)';
            modelStatus.style.color = '#f59e0b';
        }
    } catch (err) {
        console.error('Error fetching system info:', err);
    }
}

function setupEventListeners() {
    // Upload Button & File Input
    uploadBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleMultipleFileUpload(e.target.files);
        }
    });

    // Drag and Drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.style.opacity = '0.7';
    });
    dropZone.addEventListener('dragleave', () => {
        dropZone.style.opacity = '1';
    });
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.style.opacity = '1';
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleMultipleFileUpload(e.dataTransfer.files);
        }
    });

    // Sample Selector
    sampleSelect.addEventListener('change', (e) => {
        loadSampleBtn.disabled = !e.target.value;
    });
    loadSampleBtn.addEventListener('click', () => {
        const filename = sampleSelect.value;
        if (filename) {
            loadSampleImagesList([filename]);
        }
    });
    runAllSamplesBtn.addEventListener('click', async () => {
        const options = Array.from(sampleSelect.options).map(o => o.value).filter(v => v !== "");
        if (options.length > 0) {
            loadSampleImagesList(options);
        } else {
            alert('No sample images available in folder.');
        }
    });

    // Filter Buttons
    document.querySelectorAll('.filter-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
            const target = e.currentTarget;
            target.classList.add('active');
            currentFilter = target.getAttribute('data-filter');
            applyFilter();
        });
    });

    // Viewer Tabs (Overlay / Crop / Mask)
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            const target = e.currentTarget;
            target.classList.add('active');
            currentViewMode = target.getAttribute('data-view');
            updateCellViewer();
        });
    });

    // Window Resize -> Recalculate BBoxes
    window.addEventListener('resize', () => {
        if (currentCells.length > 0 && mainImage.src) {
            renderBoundingBoxes();
        }
    });
}

// --- Fetch Sample Images ---
async function fetchSampleImages() {
    try {
        const response = await fetch('/api/sample-images');
        const data = await response.json();
        if (data.samples && data.samples.length > 0) {
            sampleSelect.innerHTML = '<option value="">-- Select available sample(s) --</option>' +
                data.samples.map(s => `<option value="${s}">${s}</option>`).join('');
        }
    } catch (err) {
        console.error('Error fetching sample images:', err);
    }
}

function showLoadingState(count, message) {
    mainImage.onload = null;
    emptyState.style.display = 'none';
    imageWrapper.style.display = 'none';
    filterBar.style.display = 'none';
    gallerySection.style.display = 'none';
    loadingOverlay.style.display = 'flex';
    loadingSubtext.textContent = message || `Running batched inference on ${count} slide(s) using CUDA...`;

    panelEmpty.style.display = 'flex';
    panelContent.style.display = 'none';
    cellIdBadge.style.display = 'none';
    activeCell = null;
}
// --- Handle Multiple File Upload & Sample Loading ---
async function handleMultipleFileUpload(files) {
    fileNameHint.textContent = `Selected ${files.length} image(s)`;
    const formData = new FormData();
    for (let i = 0; i < files.length; i++) {
        formData.append('files', files[i]);
    }
    formData.append('device_choice', DEFAULT_DEVICE_CHOICE);

    // If only 1 file, preview immediately
    if (files.length === 1) {
        mainImage.src = URL.createObjectURL(files[0]);
    }

    sendInferenceRequest(formData, files.length);
}

async function loadSampleImagesList(filenames) {
    fileNameHint.textContent = `Selected ${filenames.length} sample image(s)`;
    showLoadingState(filenames.length, 'Loading ' + filenames.length + ' sample image(s)...');
    const formData = new FormData();
    formData.append('device_choice', DEFAULT_DEVICE_CHOICE);

    try {
        for (const filename of filenames) {
            const sampleUrl = `/api/sample-images/${filename}`;
            const res = await fetch(sampleUrl);
            const blob = await res.blob();
            formData.append('files', blob, filename);
        }
        sendInferenceRequest(formData, filenames.length);
    } catch (err) {
        alert('Error loading demo samples: ' + err.message);
    }
}

// --- Send API Request ---
async function sendInferenceRequest(formData, count) {
    showLoadingState(count);

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Unknown error from AI server.');
        }

        // Process results
        allImagesData = data.results || [];
        if (allImagesData.length === 0) {
            throw new Error('No detection results returned.');
        }

        // Update Gallery
        renderGallery();
        switchActiveImage(0);

    } catch (err) {
        loadingOverlay.style.display = 'none';
        emptyState.style.display = 'block';
        alert('⚠️ AI Inference Error:\n' + err.message);
    }
}

// --- Render Gallery Panel ---
function renderGallery() {
    galleryStrip.innerHTML = '';
    galleryCount.textContent = allImagesData.length;

    if (allImagesData.length <= 1) {
        gallerySection.style.display = 'none';
        return;
    }

    gallerySection.style.display = 'flex';
    allImagesData.forEach((imgData, idx) => {
        const thumb = document.createElement('div');
        thumb.className = `gallery-thumb ${idx === activeImageIndex ? 'active' : ''}`;
        thumb.innerHTML = `
            <img src="data:image/png;base64,${imgData.image_base64}" alt="${imgData.filename}">
            <span class="thumb-badge">${imgData.stats.total_cells} cells</span>
            <div class="gallery-thumb-label">${imgData.filename}</div>
        `;
        thumb.addEventListener('click', () => {
            switchActiveImage(idx);
        });
        galleryStrip.appendChild(thumb);
    });
}

// --- Switch Active Image ---
function switchActiveImage(idx) {
    activeImageIndex = idx;
    const imgData = allImagesData[idx];
    currentCells = imgData.cells || [];

    // Highlight thumbnail
    document.querySelectorAll('.gallery-thumb').forEach((t, i) => {
        t.classList.toggle('active', i === idx);
    });

    // Reset detail panel
    panelEmpty.style.display = 'flex';
    panelContent.style.display = 'none';
    cellIdBadge.style.display = 'none';
    activeCell = null;

    // Update stats bar
    updateStatsBar(imgData.stats);

    // Render Image
    mainImage.onload = () => {
        loadingOverlay.style.display = 'none';
        imageWrapper.style.display = 'inline-block';
        filterBar.style.display = 'block';
        renderBoundingBoxes();
    };
    mainImage.src = 'data:image/png;base64,' + imgData.image_base64;

    if (mainImage.complete) {
        loadingOverlay.style.display = 'none';
        imageWrapper.style.display = 'inline-block';
        filterBar.style.display = 'block';
        renderBoundingBoxes();
    }
}

// --- Update Stats Bar ---
function updateStatsBar(stats) {
    document.getElementById('cntAll').textContent = stats.total_cells || 0;
    document.getElementById('cntHealthy').textContent = stats.healthy || 0;
    document.getElementById('cntRing').textContent = stats.ring || 0;
    document.getElementById('cntTrophozoite').textContent = stats.trophozoite || 0;
    document.getElementById('cntSchizont').textContent = stats.schizont || 0;
    document.getElementById('cntGametocyte').textContent = stats.gametocyte || 0;
}

// --- Render Bounding Boxes on SVG ---
function renderBoundingBoxes() {
    bboxOverlay.innerHTML = '';
    
    const naturalW = mainImage.naturalWidth;
    const naturalH = mainImage.naturalHeight;
    const clientW = mainImage.clientWidth;
    const clientH = mainImage.clientHeight;

    if (!naturalW || !naturalH) return;

    imageScaleX = clientW / naturalW;
    imageScaleY = clientH / naturalH;

    bboxOverlay.setAttribute('width', clientW);
    bboxOverlay.setAttribute('height', clientH);

    currentCells.forEach(cell => {
        const [xmin, ymin, xmax, ymax] = cell.bbox;
        const x = xmin * imageScaleX;
        const y = ymin * imageScaleY;
        const w = (xmax - xmin) * imageScaleX;
        const h = (ymax - ymin) * imageScaleY;

        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x);
        rect.setAttribute('y', y);
        rect.setAttribute('width', Math.max(w, 4));
        rect.setAttribute('height', Math.max(h, 4));
        rect.setAttribute('rx', 4);
        rect.setAttribute('class', 'bbox-rect');
        rect.setAttribute('data-id', cell.id);
        rect.setAttribute('data-stage', cell.final_pred);
        rect.style.stroke = STAGE_COLORS[cell.final_pred] || '#3b82f6';

        rect.addEventListener('mouseenter', (e) => {
            showTooltip(e, cell);
        });
        rect.addEventListener('mouseleave', () => {
            tooltip.style.display = 'none';
        });

        rect.addEventListener('click', (e) => {
            e.stopPropagation();
            selectCell(cell);
        });

        bboxOverlay.appendChild(rect);
    });

    applyFilter();
}

// --- Tooltip ---
function formatYoloBox(cell) {
    const imageData = allImagesData[activeImageIndex] || {};
    const imageWidth = Number(imageData.image_width || mainImage.naturalWidth || 0);
    const imageHeight = Number(imageData.image_height || mainImage.naturalHeight || 0);
    const [xmin, ymin, xmax, ymax] = cell.bbox.map(Number);

    if (!imageWidth || !imageHeight) {
        return '0.000000 0.000000 0.000000 0.000000';
    }

    const xCenter = ((xmin + xmax) / 2) / imageWidth;
    const yCenter = ((ymin + ymax) / 2) / imageHeight;
    const boxWidth = (xmax - xmin) / imageWidth;
    const boxHeight = (ymax - ymin) / imageHeight;

    return [xCenter, yCenter, boxWidth, boxHeight]
        .map(value => Math.max(0, Math.min(1, value)).toFixed(6))
        .join(' ');
}
function showTooltip(e, cell) {
    const stage = cell.final_pred;
    tooltip.innerHTML = `<strong>#${cell.id} ${stage}</strong>`;
    tooltip.style.display = 'block';
    
    const rect = e.target.getBoundingClientRect();
    const wrapperRect = imageWrapper.getBoundingClientRect();
    
    tooltip.style.left = (rect.left - wrapperRect.left + rect.width / 2) + 'px';
    tooltip.style.top = (rect.top - wrapperRect.top) + 'px';
}

// --- Filter Bounding Boxes ---
function applyFilter() {
    const rects = bboxOverlay.querySelectorAll('.bbox-rect');
    rects.forEach(rect => {
        const stage = rect.getAttribute('data-stage');
        if (currentFilter === 'all' || stage === currentFilter) {
            rect.style.display = 'block';
        } else {
            rect.style.display = 'none';
        }
    });
}

// --- Select & Display Cell Details ---
function selectCell(cell) {
    activeCell = cell;

    bboxOverlay.querySelectorAll('.bbox-rect').forEach(r => r.classList.remove('selected'));
    const targetRect = bboxOverlay.querySelector(`.bbox-rect[data-id="${cell.id}"]`);
    if (targetRect) {
        targetRect.classList.add('selected');
    }

    panelEmpty.style.display = 'none';
    panelContent.style.display = 'flex';
    cellIdBadge.style.display = 'inline-block';
    cellIdBadge.textContent = `#${cell.id}`;

    diagTitle.textContent = cell.final_pred === 'Healthy' ? 'Healthy RBC' : `${cell.final_pred} Stage`;
    diagCard.style.borderLeftColor = STAGE_COLORS[cell.final_pred] || '#3b82f6';

    updateCellViewer();

    const probs = cell.phase2_probs || [0, 0, 0, 0];
    const stages = ['Ring', 'Troph', 'Schiz', 'Game'];
    stages.forEach((st, i) => {
        const val = (probs[i] * 100).toFixed(1);
        document.getElementById(`val${st}`).textContent = `${val}%`;
        document.getElementById(`bar${st}`).style.width = `${val}%`;
    });

    document.getElementById('valHealthyP1').textContent = `Healthy: ${(cell.phase1_prob_healthy * 100).toFixed(1)}%`;
    document.getElementById('valInfectedP1').textContent = `Infected: ${(cell.phase1_prob_infected * 100).toFixed(1)}%`;
    document.getElementById('bboxCoordsText').textContent = formatYoloBox(cell);
    document.getElementById('yoloConfText').textContent = (cell.det_conf * 100).toFixed(1) + '%';
}

// --- Update Viewer based on Active Tab ---
function updateCellViewer() {
    if (!activeCell) return;

    if (currentViewMode === 'overlay') {
        cellViewImg.src = 'data:image/png;base64,' + activeCell.overlay_base64;
        viewerCaption.textContent = `U-Net++ segmentation mask overlay (${activeCell.final_pred}) on cell`;
    } else if (currentViewMode === 'crop') {
        cellViewImg.src = 'data:image/png;base64,' + activeCell.crop_base64;
        viewerCaption.textContent = 'Raw RGB crop from YOLO11n bounding box';
    } else if (currentViewMode === 'mask') {
        cellViewImg.src = 'data:image/png;base64,' + activeCell.mask_base64;
        viewerCaption.textContent = 'Binary segmentation mask (U-Net++)';
    }
}
