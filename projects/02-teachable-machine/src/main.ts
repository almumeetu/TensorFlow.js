/**
 * Teachable Machine - Custom Image Classifier
 * TensorFlow.js Project 2
 *
 * This project demonstrates TRANSFER LEARNING in the browser:
 * 1. Load MobileNet (pre-trained on ImageNet - 1000 classes)
 * 2. Use it as a FEATURE EXTRACTOR (remove final classification layer)
 * 3. Collect custom training samples from webcam
 * 4. Train a NEW classifier head on YOUR classes
 * 5. Export the complete model for use anywhere
 *
 * Key Concept: Transfer Learning
 * - MobileNet learns GENERAL visual features (edges, textures, shapes, objects)
 * - We reuse those features for OUR specific task
 * - Training takes SECONDS not hours because we only train the last layer
 */

// ============================================================================
// IMPORTS & TYPE DEFINITIONS
// ============================================================================

import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';

// Types
interface ClassInfo {
  id: string;
  name: string;
  color: string;
  samples: tf.Tensor[];  // Feature vectors (bottleneck features)
}

interface TrainingSample {
  features: tf.Tensor;  // 1024-d vector from MobileNet
  label: number;        // Class index
}

interface ModelMetadata {
  version: string;
  timestamp: number;
  classes: string[];
  sampleCounts: number[];
  trainingTime: number;
  modelSize: number;
}

// ============================================================================
// DOM ELEMENTS
// ============================================================================

const video = document.getElementById('video') as HTMLVideoElement;
const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const ctx = canvas.getContext('2d')!;

// Controls
const startCameraBtn = document.getElementById('startCameraBtn') as HTMLButtonElement;
const captureBtn = document.getElementById('captureBtn') as HTMLButtonElement;
const clearDataBtn = document.getElementById('clearDataBtn') as HTMLButtonElement;
const addClassBtn = document.getElementById('addClassBtn') as HTMLButtonElement;
const trainBtn = document.getElementById('trainBtn') as HTMLButtonElement;
const exportBtn = document.getElementById('exportBtn') as HTMLButtonElement;
const saveProjectBtn = document.getElementById('saveProjectBtn') as HTMLButtonElement;
const totalSamplesEl = document.getElementById('totalSamples') as HTMLSpanElement;

// Panels
const classManager = document.getElementById('classManager') as HTMLDivElement;
const quickSelect = document.getElementById('quickSelect') as HTMLDivElement;
const trainingProgress = document.getElementById('trainingProgress') as HTMLDivElement;
const progressFill = document.getElementById('progressFill') as HTMLDivElement;
const progressText = document.getElementById('progressText') as HTMLSpanElement;
const progressPercent = document.getElementById('progressPercent') as HTMLSpanElement;

// Prediction
const predLabel = document.getElementById('predLabel') as HTMLDivElement;
const predConfidence = document.getElementById('predConfidence') as HTMLDivElement;
const confidenceBars = document.getElementById('confidenceBars') as HTMLDivElement;

// Model Info
const modelStatus = document.getElementById('modelStatus') as HTMLSpanElement;
const modelClasses = document.getElementById('modelClasses') as HTMLSpanElement;
const modelSamples = document.getElementById('modelSamples') as HTMLSpanElement;
const modelTrainTime = document.getElementById('modelTrainTime') as HTMLSpanElement;
const modelSize = document.getElementById('modelSize') as HTMLSpanElement;
const tfBackendEl = document.getElementById('tfBackend') as HTMLSpanElement;
const tfMemoryEl = document.getElementById('tfMemory') as HTMLSpanElement;

// Steps
const stepElements = document.querySelectorAll<HTMLDivElement>('.step');

// ============================================================================
// STATE
// ============================================================================

let mobilenetModel: mobilenet.MobileNet | null = null;
let classifierModel: tf.Sequential | null = null;
let isCameraRunning = false;
let currentClassId: string | null = null;
let animationFrameId: number | null = null;
let predictionLoopId: number | null = null;

// Classes and data
const classes: Map<string, ClassInfo> = new Map();
let nextClassIndex = 0;

// Colors for classes
const CLASS_COLORS = [
  '#22d3ee', '#a855f7', '#f472b6', '#4ade80',
  '#fbbf24', '#fb923c', '#60a5fa', '#f87171',
];

// Training config
const TRAINING_CONFIG = {
  epochs: 20,
  batchSize: 32,
  learningRate: 0.001,
  validationSplit: 0.15,
};

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

function generateId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function formatTime(ms: number): string {
  if (ms < 1000) return `${ms.toFixed(0)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function updateStepUI(step: number) {
  stepElements.forEach((el, i) => {
    const stepNum = i + 1;
    el.classList.remove('active', 'completed');
    if (stepNum < step) el.classList.add('completed');
    else if (stepNum === step) el.classList.add('active');
  });
}

function setButtonLoading(btn: HTMLButtonElement, loading: boolean, text?: string) {
  btn.disabled = loading;
  if (text) btn.innerHTML = text;
}

function updateTotalSamples() {
  let total = 0;
  classes.forEach(c => total += c.samples.length);
  totalSamplesEl.textContent = `Total samples: ${total}`;
}

function updateModelInfo() {
  let totalSamples = 0;
  classes.forEach(c => totalSamples += c.samples.length);

  modelClasses.textContent = String(classes.size);
  modelSamples.textContent = String(totalSamples);
  tfBackendEl.textContent = tf.getBackend() || '—';
  tfMemoryEl.textContent = tf.memory().numBytes > 0
    ? formatBytes(tf.memory().numBytes)
    : '—';
}

// ============================================================================
// CLASS MANAGEMENT
// ============================================================================

function createClassElement(classInfo: ClassInfo): HTMLDivElement {
  const row = document.createElement('div');
  row.className = 'class-row';
  row.dataset.classId = classInfo.id;
  row.setAttribute('role', 'listitem');

  const colorDot = document.createElement('div');
  colorDot.className = 'class-color';
  colorDot.style.background = classInfo.color;

  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'class-input';
  input.value = classInfo.name;
  input.placeholder = `Class ${classes.size}`;
  input.addEventListener('input', () => {
    classInfo.name = input.value || `Class ${classes.size}`;
    updateQuickSelect();
    updateConfidenceBars();
  });

  const count = document.createElement('span');
  count.className = 'sample-count';
  count.textContent = `${classInfo.samples.length} samples`;

  const recordBtn = document.createElement('button');
  recordBtn.className = 'record-btn';
  recordBtn.innerHTML = '●';
  recordBtn.title = 'Record samples for this class (hold SPACE)';
  recordBtn.addEventListener('click', () => startRecording(classInfo.id));

  const deleteBtn = document.createElement('button');
  deleteBtn.className = 'record-btn';
  deleteBtn.style.color = 'var(--danger)';
  deleteBtn.innerHTML = '×';
  deleteBtn.title = 'Delete class';
  deleteBtn.addEventListener('click', () => deleteClass(classInfo.id));

  row.append(colorDot, input, count, recordBtn, deleteBtn);
  return row;
}

function updateClassElement(classInfo: ClassInfo) {
  const row = classManager.querySelector(`[data-class-id="${classInfo.id}"]`);
  if (row) {
    const count = row.querySelector('.sample-count');
    if (count) count.textContent = `${classInfo.samples.length} samples`;
    row.classList.toggle('active', classInfo.id === currentClassId);
  }
}

function addClass() {
  const color = CLASS_COLORS[classes.size % CLASS_COLORS.length];
  const classInfo: ClassInfo = {
    id: generateId(),
    name: `Class ${classes.size + 1}`,
    color,
    samples: [],
  };

  classes.set(classInfo.id, classInfo);

  const element = createClassElement(classInfo);
  classManager.appendChild(element);

  updateQuickSelect();
  updateConfidenceBars();
  updateTotalSamples();
  updateModelInfo();
  trainBtn.disabled = classes.size < 2;

  // Select new class
  selectClass(classInfo.id);
}

function selectClass(classId: string) {
  currentClassId = classId;
  document.querySelectorAll('.class-row').forEach(row => {
    const el = row as HTMLElement;
    el.classList.toggle('active', el.dataset.classId === classId);
  });
  document.querySelectorAll('.quick-class-btn').forEach(btn => {
    const el = btn as HTMLElement;
    el.classList.toggle('active', el.dataset.classId === classId);
  });
  captureBtn.disabled = false;
}

function deleteClass(classId: string) {
  const classInfo = classes.get(classId);
  if (!classInfo) return;

  // Dispose tensors
  classInfo.samples.forEach(t => t.dispose());
  classes.delete(classId);

  // Remove UI
  const row = classManager.querySelector(`[data-class-id="${classId}"]`);
  row?.remove();

  // Update quick select
  updateQuickSelect();
  updateConfidenceBars();

  // Reset selection
  if (currentClassId === classId) {
    currentClassId = classes.keys().next().value || null;
    selectClass(currentClassId!);
  }

  updateTotalSamples();
  updateModelInfo();
  trainBtn.disabled = classes.size < 2;
}

function clearAllData() {
  classes.forEach(c => c.samples.forEach(t => t.dispose()));
  classes.clear();
  classManager.innerHTML = '';
  quickSelect.innerHTML = '';
  confidenceBars.innerHTML = '';
  currentClassId = null;
  captureBtn.disabled = true;
  trainBtn.disabled = true;
  updateTotalSamples();
  updateModelInfo();
  resetModel();
}

function updateQuickSelect() {
  quickSelect.innerHTML = '';
  classes.forEach((info, id) => {
    const btn = document.createElement('button');
    btn.className = `btn quick-class-btn ${id === currentClassId ? 'active' : ''}`;
    btn.dataset.classId = id;
    btn.style.borderColor = info.color;
    btn.style.color = info.color;
    btn.textContent = info.name;
    btn.addEventListener('click', () => selectClass(id));
    quickSelect.appendChild(btn);
  });
}

function updateConfidenceBars() {
  confidenceBars.innerHTML = '';
  classes.forEach((info, id) => {
    const row = document.createElement('div');
    row.className = 'confidence-bar-row';
    row.style.borderLeftColor = info.color;

    const label = document.createElement('span');
    label.className = 'confidence-bar-label';
    label.textContent = info.name;

    const track = document.createElement('div');
    track.className = 'confidence-bar-track';

    const fill = document.createElement('div');
    fill.className = 'confidence-bar-fill';
    fill.style.background = info.color;
    fill.style.width = '0%';
    fill.dataset.classId = id;
    track.appendChild(fill);

    const value = document.createElement('span');
    value.className = 'confidence-bar-value';
    value.textContent = '0%';
    value.dataset.classId = id;

    row.append(label, track, value);
    confidenceBars.appendChild(row);
  });
}

// ============================================================================
// CAMERA & FEATURE EXTRACTION
// ============================================================================

async function startCamera(): Promise<void> {
  if (isCameraRunning) return;

  try {
    setButtonLoading(startCameraBtn, true, '<span>⏳</span> Starting...');

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30 },
      },
      audio: false,
    });

    video.srcObject = stream;

    await new Promise<void>((resolve) => {
      video.onloadeddata = () => {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        resolve();
      };
    });

    await video.play();
    isCameraRunning = true;

    startCameraBtn.innerHTML = '<span>✅</span> Camera Active';
    startCameraBtn.classList.add('btn-success');
    startCameraBtn.classList.remove('btn-primary');
    captureBtn.disabled = !currentClassId;
    clearDataBtn.disabled = false;

    // Load MobileNet if not loaded
    if (!mobilenetModel) {
      await loadMobileNet();
    }

    // Start prediction loop
    startPredictionLoop();
  } catch (error) {
    console.error('Camera error:', error);
    startCameraBtn.innerHTML = '<span>📷</span> Start Camera';
    setButtonLoading(startCameraBtn, false);
    alert('Camera access denied. Please allow camera permissions.');
  }
}

async function loadMobileNet(): Promise<void> {
  setButtonLoading(startCameraBtn, true, '<span>🧠</span> Loading MobileNet...');

  try {
    // Load MobileNet - this downloads ~16MB model on first visit
    mobilenetModel = await mobilenet.load({
      version: 2,      // MobileNet V2 (faster, more accurate)
      alpha: 1.0,      // Width multiplier (1.0 = full size)
    });

    console.log('MobileNet loaded:', mobilenetModel);

    // Warm up
    const dummy = tf.zeros([1, 224, 224, 3]);
    mobilenetModel.infer(dummy, true);
    dummy.dispose();

    startCameraBtn.innerHTML = '<span>✅</span> Ready!';
  } catch (error) {
    console.error('MobileNet load error:', error);
    alert('Failed to load MobileNet. Check console.');
  }
}

/**
 * Extract bottleneck features from MobileNet
 * This is the KEY to transfer learning!
 *
 * MobileNet architecture:
 * Input (224×224×3) → [Conv layers] → [Global Avg Pool] → [1000-class Dense]
 *                                                         ↑
 *                                                    We remove this!
 *                                                    Features = 1280-d vector
 *
 * Actually, TF.js MobileNet returns 1000 logits by default.
 * We need to access the layer BEFORE the final classification.
 */
function extractFeatures(imageTensor: tf.Tensor3D): tf.Tensor1D {
  if (!mobilenetModel) throw new Error('MobileNet not loaded');

  // MobileNet model in TF.js exposes .infer() which can return embeddings
  // The 'true' flag returns the embedding (pre-logits) instead of predictions
  const embeddings = mobilenetModel.infer(imageTensor, true) as tf.Tensor2D;
  // Shape: [1, 1000] for logits OR [1, 1280] for embeddings (depends on version)

  // For TF.js MobileNet v2, infer(..., true) returns 1000-d logits
  // We need to get the layer before the final dense
  // Let's use a different approach: get the model and slice it

  return tf.tidy(() => {
    // The embeddings are already a 2D tensor [batch, features]
    // Squeeze to 1D [features]
    return embeddings.squeeze() as tf.Tensor1D;
  });
}

// Alternative: Build a feature extractor model
function createFeatureExtractor(): tf.GraphModel | tf.LayersModel {
  if (!mobilenetModel) throw new Error('MobileNet not loaded');

  // Get the underlying TF.js model
  const baseModel = (mobilenetModel as any).model as tf.LayersModel;

  // Find the layer before predictions (usually 'global_average_pooling2d' or similar)
  // For MobileNet V2 in TF.js, the embedding layer is typically the 2nd to last
  const layerNames = baseModel.layers.map(l => l.name);
  console.log('MobileNet layers:', layerNames);

  // Use the layer before the final dense (logits)
  // Usually 'global_average_pooling2d_1' or similar
  const embeddingLayerName = layerNames.find(
    n => n.includes('global_average_pooling') || n.includes('reshape')
  ) || layerNames[layerNames.length - 2];

  return tf.model({
    inputs: baseModel.inputs,
    outputs: baseModel.getLayer(embeddingLayerName).output,
  });
}

let featureExtractor: tf.LayersModel | null = null;

function getFeatureExtractor(): tf.LayersModel {
  if (!featureExtractor && mobilenetModel) {
    featureExtractor = createFeatureExtractor() as tf.LayersModel;
  }
  if (!featureExtractor) throw new Error('Feature extractor not ready');
  return featureExtractor;
}

function extractFeaturesV2(imageTensor: tf.Tensor3D): tf.Tensor1D {
  const extractor = getFeatureExtractor();
  const batch = imageTensor.expandDims(0); // [1, 224, 224, 3]
  const features = extractor.predict(batch) as tf.Tensor;
  return tf.tidy(() => features.squeeze() as tf.Tensor1D);
}

// ============================================================================
// DATA COLLECTION
// ============================================================================

let recordingInterval: number | null = null;
const RECORD_INTERVAL_MS = 100; // Capture every 100ms while recording

function startRecording(classId: string): void {
  if (!isCameraRunning || !mobilenetModel) return;

  const classInfo = classes.get(classId);
  if (!classInfo) return;

  // Visual feedback
  const btn = document.querySelector(`[data-class-id="${classId}"] .record-btn`) as HTMLButtonElement;
  btn.classList.add('recording');
  btn.innerHTML = '■';

  recordingInterval = window.setInterval(() => {
    captureSample(classId);
  }, RECORD_INTERVAL_MS);
}

function stopRecording(): void {
  if (recordingInterval) {
    clearInterval(recordingInterval);
    recordingInterval = null;
  }

  document.querySelectorAll('.record-btn.recording').forEach(btn => {
    btn.classList.remove('recording');
    btn.innerHTML = '●';
  });
}

function captureSample(classId?: string): void {
  const targetClassId = classId || currentClassId;
  if (!targetClassId || !isCameraRunning || !mobilenetModel) return;

  const classInfo = classes.get(targetClassId);
  if (!classInfo) return;

  tf.tidy(() => {
    // Preprocess video frame for MobileNet
    // MobileNet expects 224x224, normalized to [-1, 1]
    const videoTensor = tf.browser.fromPixels(video)
      .resizeBilinear([224, 224])
      .toFloat()
      .div(tf.scalar(127.5))
      .sub(tf.scalar(1)) as tf.Tensor3D; // Normalize to [-1, 1]

    // Extract features (bottleneck)
    const features = extractFeaturesV2(videoTensor);

    // Store feature vector (clone to keep after tidy)
    classInfo.samples.push(features.clone());

    // Update UI
    updateClassElement(classInfo);
    updateTotalSamples();
    updateModelInfo();
  });
}

// Keyboard support for capturing
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && isCameraRunning && currentClassId && !e.repeat) {
    e.preventDefault();
    startRecording(currentClassId);
  }
});

document.addEventListener('keyup', (e) => {
  if (e.code === 'Space') {
    stopRecording();
  }
});

// ============================================================================
// MODEL TRAINING (Transfer Learning)
// ============================================================================

function buildClassifierHead(numClasses: number): tf.Sequential {
  const model = tf.sequential();

  // Input: 1280-d (or 1000-d) feature vector from MobileNet
  const featureDim = 1000; // TF.js MobileNet infer(..., true) returns 1000

  model.add(tf.layers.dense({
    inputShape: [featureDim],
    units: 128,
    activation: 'relu',
    kernelInitializer: 'varianceScaling',
    name: 'dense_1',
  }));

  model.add(tf.layers.dropout({ rate: 0.5, name: 'dropout_1' }));

  model.add(tf.layers.dense({
    units: 64,
    activation: 'relu',
    kernelInitializer: 'varianceScaling',
    name: 'dense_2',
  }));

  model.add(tf.layers.dropout({ rate: 0.3, name: 'dropout_2' }));

  // Output: numClasses with softmax
  model.add(tf.layers.dense({
    units: numClasses,
    activation: 'softmax',
    kernelInitializer: 'varianceScaling',
    name: 'predictions',
  }));

  return model;
}

async function trainModel(): Promise<void> {
  if (classes.size < 2) {
    alert('Need at least 2 classes to train!');
    return;
  }

  // Check minimum samples
  const minSamples = Math.min(...Array.from(classes.values()).map(c => c.samples.length));
  if (minSamples < 10) {
    if (!confirm(`Some classes have fewer than 10 samples. Train anyway?`)) return;
  }

  const startTime = performance.now();

  try {
    // Show progress UI
    trainingProgress.classList.add('visible');
    trainBtn.disabled = true;
    setButtonLoading(trainBtn, true, '<span>⏳</span> Preparing data...');

    // Prepare training data
    const { xs, ys, classNames } = prepareTrainingData();

    progressText.textContent = 'Building model...';
    progressPercent.textContent = '10%';
    progressFill.style.width = '10%';

    // Build classifier
    classifierModel = buildClassifierHead(classNames.length);

    classifierModel.compile({
      optimizer: tf.train.adam(TRAINING_CONFIG.learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    console.log('Model summary:');
    classifierModel.summary();

    progressText.textContent = 'Training...';
    progressPercent.textContent = '20%';
    progressFill.style.width = '20%';

    // Train!
    const history = await classifierModel.fit(xs, ys, {
      epochs: TRAINING_CONFIG.epochs,
      batchSize: TRAINING_CONFIG.batchSize,
      validationSplit: TRAINING_CONFIG.validationSplit,
      shuffle: true,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          const progress = 20 + (epoch + 1) / TRAINING_CONFIG.epochs * 75;
          progressFill.style.width = `${progress}%`;
          progressPercent.textContent = `${Math.round(progress)}%`;
          const acc = logs?.acc ?? logs?.accuracy ?? 0;
          progressText.textContent = `Epoch ${epoch + 1}/${TRAINING_CONFIG.epochs} - Loss: ${logs?.loss?.toFixed(4)} - Acc: ${(acc * 100).toFixed(1)}%`;
        },
      },
    });

    progressText.textContent = 'Finalizing...';
    progressPercent.textContent = '95%';
    progressFill.style.width = '95%';

    // Dispose training tensors
    xs.dispose();
    ys.dispose();

    const trainingTime = performance.now() - startTime;

    // Update UI
    progressText.textContent = 'Training complete!';
    progressPercent.textContent = '100%';
    progressFill.style.width = '100%';

    modelStatus.textContent = 'Trained ✓';
    modelStatus.style.color = 'var(--success)';
    modelTrainTime.textContent = formatTime(trainingTime);

    // Calculate model size (approximate)
    let paramCount = 0;
    classifierModel.layers.forEach(l => {
      if ('countParams' in l) paramCount += l.countParams();
    });
    modelSize.textContent = formatBytes(paramCount * 4); // ~4 bytes per param (float32)

    // Enable export buttons
    exportBtn.disabled = false;
    saveProjectBtn.disabled = false;

    // Start live prediction
    startPredictionLoop();

    console.log('Training history:', history.history);
    console.log(`Training completed in ${formatTime(trainingTime)}`);
  } catch (error) {
    console.error('Training error:', error);
    progressText.textContent = 'Training failed!';
    progressPercent.textContent = '0%';
    progressFill.style.width = '0%';
    alert('Training failed. Check console for details.');
  } finally {
    setButtonLoading(trainBtn, false, '<span>🚀</span> Train Model');
    trainBtn.disabled = false;
  }
}

function prepareTrainingData(): { xs: tf.Tensor2D; ys: tf.Tensor2D; classNames: string[] } {
  const classNames: string[] = [];
  const allFeatures: tf.Tensor1D[] = [];
  const allLabels: number[] = [];

  classes.forEach((info, id) => {
    const classIndex = classNames.length;
    classNames.push(info.name);

    info.samples.forEach((feature: tf.Tensor) => {
      allFeatures.push(feature as tf.Tensor1D);
      allLabels.push(classIndex);
    });
  });

  // Stack features into 2D tensor [numSamples, featureDim]
  const xs = tf.stack(allFeatures) as tf.Tensor2D;
// Note: tf.stack returns Tensor<Rank> but we cast to Tensor2D since we know features are 1D vectors

  // One-hot encode labels
  const ys = tf.oneHot(tf.tensor1d(allLabels, 'int32'), classNames.length) as tf.Tensor2D;

  console.log(`Training data: ${xs.shape[0]} samples, ${xs.shape[1]} features, ${classNames.length} classes`);

  return { xs, ys, classNames };
}

function resetModel(): void {
  if (classifierModel) {
    classifierModel.dispose();
    classifierModel = null;
  }
  modelStatus.textContent = 'Not trained';
  modelStatus.style.color = '';
  modelTrainTime.textContent = '—';
  modelSize.textContent = '—';
  exportBtn.disabled = true;
  saveProjectBtn.disabled = true;
  predLabel.textContent = '—';
  predConfidence.textContent = '—%';
  updateConfidenceBars();
  trainingProgress.classList.remove('visible');
  progressFill.style.width = '0%';
}

// ============================================================================
// PREDICTION / INFERENCE
// ============================================================================

async function predictLive(): Promise<void> {
  if (!isCameraRunning || !classifierModel || !mobilenetModel) return;

  tf.tidy(() => {
    // Preprocess
    const videoTensor = tf.browser.fromPixels(video)
      .resizeBilinear([224, 224])
      .toFloat()
      .div(tf.scalar(127.5))
      .sub(tf.scalar(1)) as tf.Tensor3D;

    // Extract features
    const features = extractFeaturesV2(videoTensor).expandDims(0); // [1, featureDim]

    // Predict - classifierModel is checked above but TS needs explicit check
    const model = classifierModel!;
    const predictions = model.predict(features) as tf.Tensor2D;
    const probs = predictions.dataSync() as Float32Array;

    // Update UI
    updatePredictionUI(probs);
  });
}

function updatePredictionUI(probs: Float32Array): void {
  const classNames = Array.from(classes.values()).map(c => c.name);

  // Find top prediction
  let maxIdx = 0;
  let maxProb = 0;
  probs.forEach((p, i) => {
    if (p > maxProb) {
      maxProb = p;
      maxIdx = i;
    }
  });

  // Update main prediction
  const topClass = classes.get(Array.from(classes.keys())[maxIdx]);
  if (topClass) {
    predLabel.textContent = topClass.name;
    predLabel.style.color = topClass.color;
    predConfidence.textContent = `${(maxProb * 100).toFixed(1)}%`;
    predConfidence.style.color = topClass.color;
  }

  // Update confidence bars
  probs.forEach((p, i) => {
    const fill = confidenceBars.querySelector(`[data-class-id="${Array.from(classes.keys())[i]}"]`) as HTMLDivElement;
    const value = confidenceBars.querySelector(`.confidence-bar-value[data-class-id="${Array.from(classes.keys())[i]}"]`) as HTMLSpanElement;
    if (fill) fill.style.width = `${p * 100}%`;
    if (value) value.textContent = `${(p * 100).toFixed(1)}%`;
  });
}

function startPredictionLoop(): void {
  if (predictionLoopId) return;

  const loop = async () => {
    await predictLive();
    predictionLoopId = requestAnimationFrame(loop);
  };
  predictionLoopId = requestAnimationFrame(loop);
}

function stopPredictionLoop(): void {
  if (predictionLoopId) {
    cancelAnimationFrame(predictionLoopId);
    predictionLoopId = null;
  }
}

// ============================================================================
// MODEL EXPORT / SAVE
// ============================================================================

async function exportModel(): Promise<void> {
  if (!classifierModel || !mobilenetModel) return;

  try {
    setButtonLoading(exportBtn, true, '<span>⏳</span> Exporting...');

    // Create a complete model that includes MobileNet + classifier
    // This is the "GraphModel" format for deployment

    const extractor = getFeatureExtractor();

    // Combine: Input → MobileNet (feature extractor) → Classifier
    const combinedModel = tf.model({
      inputs: extractor.inputs,
      outputs: classifierModel.apply(extractor.outputs[0]) as tf.SymbolicTensor,
    });

    // Save as TensorFlow.js Layers model (JSON + weights)
    const saveResult = await combinedModel.save('downloads://teachable-machine-model');

    console.log('Model exported:', saveResult);

    setButtonLoading(exportBtn, false, '<span>💾</span> Export Model');
    alert('Model downloaded! Check your downloads folder.');
  } catch (error) {
    console.error('Export error:', error);
    setButtonLoading(exportBtn, false, '<span>💾</span> Export Model');
    alert('Export failed. Check console.');
  }
}

async function saveProject(): Promise<void> {
  if (!classifierModel) return;

  try {
    setButtonLoading(saveProjectBtn, true, '<span>⏳</span> Saving...');

    // Save project data (class names, samples, model) to localStorage
    // Note: Large samples may exceed localStorage quota
    // For production, use IndexedDB or file download

    const projectData: ModelMetadata = {
      version: '1.0',
      timestamp: Date.now(),
      classes: Array.from(classes.values()).map(c => c.name),
      sampleCounts: Array.from(classes.values()).map(c => c.samples.length),
      trainingTime: parseFloat(modelTrainTime.textContent || '0'),
      modelSize: 0,
    };

    // Save metadata
    localStorage.setItem('tm-project-metadata', JSON.stringify(projectData));

    // Save model to IndexedDB
    await classifierModel.save('indexeddb://teachable-machine-model');

    // Save class samples (just metadata, not tensors - too large)
    const sampleMeta = Array.from(classes.entries()).map(([id, info]) => ({
      id,
      name: info.name,
      color: info.color,
      count: info.samples.length,
    }));
    localStorage.setItem('tm-classes', JSON.stringify(sampleMeta));

    setButtonLoading(saveProjectBtn, false, '<span>📁</span> Save Project');
    alert('Project saved to browser storage!');
  } catch (error) {
    console.error('Save error:', error);
    setButtonLoading(saveProjectBtn, false, '<span>📁</span> Save Project');
    alert('Save failed. Check console.');
  }
}

// ============================================================================
// EVENT HANDLERS
// ============================================================================

startCameraBtn.addEventListener('click', startCamera);
captureBtn.addEventListener('click', () => captureSample());
clearDataBtn.addEventListener('click', () => {
  if (confirm('Clear ALL training data? This cannot be undone.')) {
    clearAllData();
  }
});
addClassBtn.addEventListener('click', addClass);
trainBtn.addEventListener('click', trainModel);
exportBtn.addEventListener('click', exportModel);
saveProjectBtn.addEventListener('click', saveProject);

// Cleanup on unload
window.addEventListener('beforeunload', () => {
  stopPredictionLoop();
  stopRecording();
  if (animationFrameId) cancelAnimationFrame(animationFrameId);

  // Dispose tensors
  classes.forEach(c => c.samples.forEach(t => t.dispose()));
  if (classifierModel) classifierModel.dispose();
  if (featureExtractor) featureExtractor.dispose();
  if (mobilenetModel) (mobilenetModel as any).model?.dispose();

  // Stop camera
  const stream = video.srcObject as MediaStream;
  stream?.getTracks().forEach(t => t.stop());

  tf.disposeVariables();
});

// Handle visibility change
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopPredictionLoop();
    stopRecording();
  } else if (isCameraRunning && classifierModel) {
    startPredictionLoop();
  }
});

// ============================================================================
// INITIALIZATION
// ============================================================================

// Add initial classes
addClass();
addClass();

console.log('🧠 Teachable Machine initialized');
console.log('Ready to train custom classifiers in the browser!');