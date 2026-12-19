/**
 * Gesture Racer - TensorFlow.js hand-tracking racing game
 */

// ============================================================================
// IMPORTS & TYPE DEFINITIONS
// ============================================================================

import * as tf from '@tensorflow/tfjs';
import * as handpose from '@tensorflow-models/handpose';

// Type definitions for our application state
// Using Handpose library's AnnotatedPrediction type
interface HandKeypoints {
  landmarks: number[][];
  handedness?: number; // 0 = right, 1 = left (MediaPipe convention)
}

// ============================================================================
// DOM ELEMENT REFERENCES
// ============================================================================

const video = document.getElementById('video') as HTMLVideoElement;
const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const ctx = canvas.getContext('2d')!;

// UI Elements
const statusDot = document.getElementById('statusDot') as HTMLSpanElement;
const statusText = document.getElementById('statusText') as HTMLSpanElement;
const gestureIcon = document.getElementById('gestureIcon') as HTMLDivElement;
const gestureName = document.getElementById('gestureName') as HTMLHeadingElement;
const gestureConfidence = document.getElementById('gestureConfidence') as HTMLParagraphElement;
const fpsCounter = document.getElementById('fpsCounter') as HTMLDivElement;

// Debug Elements
const keypointElements = {
  thumb: document.getElementById('kpThumb')!,
  index: document.getElementById('kpIndex')!,
  middle: document.getElementById('kpMiddle')!,
  ring: document.getElementById('kpRing')!,
  pinky: document.getElementById('kpPinky')!,
  wrist: document.getElementById('kpWrist')!,
  confidence: document.getElementById('kpConfidence')!,
  handedness: document.getElementById('kpHandedness')!,
};

const tfBackend = document.getElementById('tfBackend')!;
const tfMemory = document.getElementById('tfMemory')!;
const modelLoadedEl = document.getElementById('modelLoaded')!;
const inferenceTimeEl = document.getElementById('inferenceTime')!;
const confidenceBar = document.getElementById('confidenceBar') as HTMLDivElement;
const racingCanvas = document.getElementById('racingCanvas') as HTMLCanvasElement;
const racingCtx = racingCanvas.getContext('2d')!;
const raceDistanceEl = document.getElementById('raceDistance') as HTMLElement;
const raceSpeedEl = document.getElementById('raceSpeed') as HTMLElement;
const raceBestEl = document.getElementById('raceBest') as HTMLElement;
const raceLivesEl = document.getElementById('raceLives') as HTMLElement;
const raceMessage = document.getElementById('raceMessage') as HTMLDivElement;
const raceStartBtn = document.getElementById('raceStartBtn') as HTMLButtonElement;
const steeringStatus = document.getElementById('steeringStatus') as HTMLParagraphElement;

// Tutorial Elements
const tutorialOverlay = document.getElementById('tutorialOverlay') as HTMLDivElement;
const tutorialSteps = document.querySelectorAll<HTMLDivElement>('.tutorial-step');

// ============================================================================
// APPLICATION STATE
// ============================================================================

let model: handpose.HandPose | null = null;
let animationFrameId: number | null = null;
let lastFrameTime = 0;
let fps = 0;

// Tutorial state
let currentTutorialStep = 0;
let hasSeenTutorial = false;

interface TrafficCar {
  lane: number;
  depth: number;
  color: string;
  checked: boolean;
}

let handSteering = 0;
let handDetected = false;
let keyboardSteering = 0;
let carPosition = 0;
let raceRunning = false;
let raceFrameId: number | null = null;
let lastRaceFrame = 0;
let raceDistance = 0;
let raceLives = 3;
let trafficSpawnTimer = 0;
let trafficCars: TrafficCar[] = [];
let bestRaceDistance = 0;

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

/**
 * Format a 3D coordinate for display
 */
function formatPoint(point: number[] | undefined): string {
  if (!point) return 'x: --, y: --, z: --';
  return `x: ${point[0].toFixed(1)}, y: ${point[1].toFixed(1)}, z: ${point[2].toFixed(2)}`;
}

/**
 * Clear keypoint debug display
 */
function clearKeypointDebug() {
  Object.values(keypointElements).forEach((el) => {
    el.textContent = '--';
  });
  confidenceBar.style.width = '0%';
  gestureIcon.classList.remove('detected');
}

// Tutorial functions
function showTutorial(): void {
  tutorialOverlay.style.display = 'flex';
  currentTutorialStep = 0;
  updateTutorialStep();
}

function updateTutorialStep(): void {
  tutorialSteps.forEach((step, i) => {
    step.classList.toggle('active', i === currentTutorialStep);
    step.querySelectorAll<HTMLDivElement>('.tutorial-dot').forEach((dot) => {
      dot.classList.toggle('active', dot.dataset.step === String(currentTutorialStep + 1));
    });
  });
}

function closeTutorial(): void {
  tutorialOverlay.style.display = 'none';
  hasSeenTutorial = true;
  localStorage.setItem('handGestureTutorial', 'true');
}

/**
 * Update debug keypoint display
 */
function updateKeypointDebug(keypoints: HandKeypoints) {
  const landmarks = keypoints.landmarks;

  // Landmark indices (MediaPipe hand model)
  // 0: wrist, 4: thumb tip, 8: index tip, 12: middle tip, 16: ring tip, 20: pinky tip
  keypointElements.wrist.textContent = formatPoint(landmarks[0]);
  keypointElements.thumb.textContent = formatPoint(landmarks[4]);
  keypointElements.index.textContent = formatPoint(landmarks[8]);
  keypointElements.middle.textContent = formatPoint(landmarks[12]);
  keypointElements.ring.textContent = formatPoint(landmarks[16]);
  keypointElements.pinky.textContent = formatPoint(landmarks[20]);

  // Handedness: 0 = Right, 1 = Left (MediaPipe convention)
  keypointElements.handedness.textContent = keypoints.handedness === 0 ? 'Right' : 'Left';
}

/**
 * Update TensorFlow.js performance metrics
 */
function updateTFMetrics(inferenceTime: number) {
  tfBackend.textContent = tf.getBackend();
  tfMemory.textContent = (tf.memory().numBytes / 1024 / 1024).toFixed(1);
  inferenceTimeEl.textContent = `${inferenceTime.toFixed(1)} ms`;
  modelLoadedEl.textContent = model ? 'Yes' : 'No';
}

/**
 * Set loading status
 */
function setStatus(state: 'idle' | 'loading' | 'ready' | 'error', message: string) {
  statusDot.className = 'status-dot';
  statusText.textContent = message;

  switch (state) {
    case 'loading':
      statusDot.classList.add('loading');
      break;
    case 'ready':
      statusDot.classList.add('active');
      break;
    case 'error':
      statusDot.classList.add('error');
      statusDot.style.background = 'var(--danger)';
      break;
  }
}

function updateSteeringFromHand(hand: HandKeypoints | null, inferenceTime: number): void {
  handDetected = hand !== null;

  if (hand) {
    const palmX = [0, 5, 9, 13, 17].reduce((sum, index) => sum + hand.landmarks[index][0], 0) / 5;
    handSteering = Math.max(-1, Math.min(1, (palmX / video.videoWidth - 0.5) * 2));
    const steeringPercent = Math.round((handSteering + 1) * 50);
    gestureIcon.textContent = '🏎️';
    gestureIcon.classList.add('detected');
    gestureName.textContent = handSteering < -0.12 ? 'Steering left' :
      handSteering > 0.12 ? 'Steering right' : 'Driving straight';
    gestureConfidence.textContent = `Hand tracked · ${inferenceTime.toFixed(0)} ms`;
    keypointElements.confidence.textContent = `${Math.round(handSteering * 100)}%`;
    confidenceBar.style.width = `${steeringPercent}%`;
    confidenceBar.parentElement?.setAttribute('aria-valuenow', String(steeringPercent));
    steeringStatus.textContent = 'Hand detected — move it left or right to steer';
  } else {
    gestureIcon.textContent = '✋';
    gestureIcon.classList.remove('detected');
    gestureName.textContent = 'Waiting for hand...';
    gestureConfidence.textContent = 'Move your hand left or right to steer';
    keypointElements.confidence.textContent = '--';
    confidenceBar.style.width = '0%';
    confidenceBar.parentElement?.setAttribute('aria-valuenow', '0');
    steeringStatus.textContent = 'Show your hand to the camera, or use ← → keys';
  }
}

function resizeRacingCanvas(): void {
  const { width, height } = racingCanvas.getBoundingClientRect();
  if (!width || !height) return;

  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  racingCanvas.width = Math.round(width * pixelRatio);
  racingCanvas.height = Math.round(height * pixelRatio);
  racingCtx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  drawRacingScene();
}

function drawRoadCar(x: number, y: number, width: number, height: number, color: string, player = false): void {
  racingCtx.save();
  racingCtx.translate(x, y);
  racingCtx.fillStyle = 'rgba(0, 0, 0, 0.38)';
  racingCtx.beginPath();
  racingCtx.ellipse(0, height * 0.28, width * 0.62, height * 0.55, 0, 0, Math.PI * 2);
  racingCtx.fill();

  racingCtx.fillStyle = '#111827';
  racingCtx.fillRect(-width * 0.56, -height * 0.3, width * 0.2, height * 0.42);
  racingCtx.fillRect(width * 0.36, -height * 0.3, width * 0.2, height * 0.42);
  racingCtx.fillRect(-width * 0.56, height * 0.06, width * 0.2, height * 0.42);
  racingCtx.fillRect(width * 0.36, height * 0.06, width * 0.2, height * 0.42);

  racingCtx.fillStyle = color;
  racingCtx.beginPath();
  racingCtx.moveTo(-width * 0.4, height * 0.48);
  racingCtx.lineTo(-width * 0.5, -height * 0.12);
  racingCtx.lineTo(-width * 0.28, -height * 0.48);
  racingCtx.lineTo(width * 0.28, -height * 0.48);
  racingCtx.lineTo(width * 0.5, -height * 0.12);
  racingCtx.lineTo(width * 0.4, height * 0.48);
  racingCtx.closePath();
  racingCtx.fill();

  racingCtx.fillStyle = player ? '#fed7aa' : 'rgba(219, 234, 254, 0.9)';
  racingCtx.beginPath();
  racingCtx.moveTo(-width * 0.29, -height * 0.12);
  racingCtx.lineTo(-width * 0.19, -height * 0.38);
  racingCtx.lineTo(width * 0.19, -height * 0.38);
  racingCtx.lineTo(width * 0.29, -height * 0.12);
  racingCtx.closePath();
  racingCtx.fill();

  racingCtx.fillStyle = player ? '#fff7ed' : '#fecaca';
  racingCtx.fillRect(-width * 0.32, height * 0.31, width * 0.16, height * 0.08);
  racingCtx.fillRect(width * 0.16, height * 0.31, width * 0.16, height * 0.08);
  if (player) {
    racingCtx.shadowColor = '#fb923c';
    racingCtx.shadowBlur = 22;
    racingCtx.fillStyle = '#fdba74';
    racingCtx.fillRect(-width * 0.05, -height * 0.48, width * 0.1, height * 0.1);
  }
  racingCtx.restore();
}

function drawRacingScene(): void {
  const width = racingCanvas.clientWidth;
  const height = racingCanvas.clientHeight;
  if (!width || !height) return;

  const skyGradient = racingCtx.createLinearGradient(0, 0, 0, height * 0.45);
  skyGradient.addColorStop(0, '#172554');
  skyGradient.addColorStop(1, '#7c2d12');
  racingCtx.fillStyle = skyGradient;
  racingCtx.fillRect(0, 0, width, height);

  const horizon = height * 0.24;
  const roadCenter = width / 2 + Math.sin(raceDistance / 95) * width * 0.035;
  const topHalf = width * 0.11;
  const bottomHalf = width * 0.49;

  racingCtx.fillStyle = '#17251c';
  racingCtx.fillRect(0, horizon, width, height - horizon);
  racingCtx.fillStyle = '#334155';
  racingCtx.beginPath();
  racingCtx.moveTo(roadCenter - topHalf, horizon);
  racingCtx.lineTo(roadCenter + topHalf, horizon);
  racingCtx.lineTo(roadCenter + bottomHalf, height);
  racingCtx.lineTo(roadCenter - bottomHalf, height);
  racingCtx.closePath();
  racingCtx.fill();

  racingCtx.strokeStyle = '#fdba74';
  racingCtx.lineWidth = 3;
  racingCtx.beginPath();
  racingCtx.moveTo(roadCenter - topHalf, horizon);
  racingCtx.lineTo(roadCenter - bottomHalf, height);
  racingCtx.moveTo(roadCenter + topHalf, horizon);
  racingCtx.lineTo(roadCenter + bottomHalf, height);
  racingCtx.stroke();

  for (let lane = -1; lane <= 1; lane += 2) {
    for (let marker = 0; marker < 12; marker++) {
      const progress = ((marker / 12 + raceDistance / 95) % 1);
      const y = horizon + Math.pow(progress, 1.65) * (height - horizon);
      const halfWidth = topHalf + progress * (bottomHalf - topHalf);
      const x = roadCenter + lane * halfWidth / 3;
      const markerHeight = 5 + progress * 15;
      racingCtx.fillStyle = 'rgba(255, 247, 237, 0.76)';
      racingCtx.fillRect(x - 1.5 - progress, y, 3 + progress * 3, markerHeight);
    }
  }

  trafficCars.forEach((trafficCar) => {
    const depth = Math.min(trafficCar.depth, 1);
    const progress = Math.pow(depth, 1.6);
    const y = horizon + progress * (height - horizon * 1.12);
    const roadHalf = topHalf + depth * (bottomHalf - topHalf);
    const x = roadCenter + trafficCar.lane * roadHalf * 0.67;
    const scale = 0.34 + depth * 0.78;
    drawRoadCar(x, y, 37 * scale, 60 * scale, trafficCar.color);
  });

  const playerX = roadCenter + carPosition * bottomHalf * 0.68;
  drawRoadCar(playerX, height * 0.82, 48, 76, '#f97316', true);
}

function updateRaceStats(): void {
  raceDistanceEl.textContent = `${Math.floor(raceDistance)} m`;
  raceSpeedEl.textContent = raceRunning ? `${Math.floor(105 + raceDistance / 35)} km/h` : '0 km/h';
  raceBestEl.textContent = `${Math.floor(bestRaceDistance)} m`;
  raceLivesEl.textContent = `${'♥'.repeat(raceLives)}${'♡'.repeat(3 - raceLives)}`;
}

function startRace(): void {
  if (raceFrameId !== null) cancelAnimationFrame(raceFrameId);
  raceDistance = 0;
  raceLives = 3;
  trafficSpawnTimer = 0;
  trafficCars = [];
  carPosition = 0;
  raceRunning = true;
  lastRaceFrame = performance.now();
  raceMessage.classList.add('hidden');
  raceStartBtn.textContent = 'Restart Race';
  updateRaceStats();
  raceFrameId = requestAnimationFrame(runRaceFrame);
}

function finishRace(): void {
  raceRunning = false;
  if (raceFrameId !== null) cancelAnimationFrame(raceFrameId);
  raceFrameId = null;
  if (raceDistance > bestRaceDistance) {
    bestRaceDistance = raceDistance;
    localStorage.setItem('gestureRacerBest', String(Math.floor(bestRaceDistance)));
  }
  raceMessage.querySelector('.race-message-icon')!.textContent = '🏁';
  raceMessage.querySelector('strong')!.textContent = 'Race over!';
  raceMessage.querySelector('span:last-child')!.textContent = `You drove ${Math.floor(raceDistance)} m. Try again to beat your best!`;
  raceMessage.classList.remove('hidden');
  raceStartBtn.textContent = 'Race Again';
  updateRaceStats();
  drawRacingScene();
}

function runRaceFrame(now: number): void {
  if (!raceRunning) return;
  const delta = Math.min((now - lastRaceFrame) / 1000, 0.05);
  lastRaceFrame = now;

  const targetPosition = handDetected ? handSteering : keyboardSteering;
  carPosition += (targetPosition - carPosition) * Math.min(delta * 6, 1);
  const scrollSpeed = 0.34 + Math.min(raceDistance / 5000, 0.4);
  raceDistance += delta * 48;
  trafficSpawnTimer += delta;

  if (trafficSpawnTimer >= Math.max(0.7, 1.15 - raceDistance / 8000)) {
    trafficSpawnTimer = 0;
    const lanes = [-0.62, 0, 0.62];
    const colors = ['#38bdf8', '#a78bfa', '#f43f5e', '#4ade80', '#facc15'];
    trafficCars.push({
      lane: lanes[Math.floor(Math.random() * lanes.length)],
      depth: 0,
      color: colors[Math.floor(Math.random() * colors.length)],
      checked: false,
    });
  }

  trafficCars = trafficCars.filter((trafficCar) => {
    trafficCar.depth += delta * scrollSpeed;
    if (trafficCar.depth >= 0.82 && !trafficCar.checked) {
      trafficCar.checked = true;
      if (Math.abs(carPosition - trafficCar.lane) < 0.25) {
        raceLives -= 1;
        if (raceLives <= 0) {
          updateRaceStats();
          finishRace();
          return false;
        }
      }
    }
    return trafficCar.depth < 1;
  });

  updateRaceStats();
  drawRacingScene();
  if (raceRunning) raceFrameId = requestAnimationFrame(runRaceFrame);
}

// ============================================================================
// CORE TENSORFLOW.JS FUNCTIONS
// ============================================================================

/**
 * Initialize TensorFlow.js and load the Handpose model
 *
 * Key Concepts:
 * - tf.setBackend(): Choose computation backend (WebGL, WASM, CPU)
 * - tf.ready(): Wait for backend initialization
 * - handpose.load(): Load pre-trained model from TF Hub
 * - Model loads ~3MB weights, cached in IndexedDB after first load
 */
async function initializeTensorFlow(): Promise<void> {
  setStatus('loading', 'Initializing TensorFlow.js...');

  try {
    // Prefer WebGL, but keep the app usable on browsers without WebGL support.
    const webglAvailable = await tf.setBackend('webgl').catch(() => false);
    if (!webglAvailable) {
      setStatus('loading', 'Using CPU mode — this may take a little longer...');
      const cpuAvailable = await tf.setBackend('cpu');
      if (!cpuAvailable) throw new Error('No supported TensorFlow.js backend is available.');
    }
    await tf.ready();

    setStatus('loading', 'Loading Handpose model...');

    // Load the Handpose model from TensorFlow Hub
    // This downloads ~3MB of model weights on first visit
    // Subsequent visits use browser cache (IndexedDB)
    model = await handpose.load({
      // Model configuration options
      maxContinuousChecks: 10, // How many frames to track before re-detecting
      detectionConfidence: 0.7, // Minimum confidence for hand detection
      iouThreshold: 0.3, // Non-maximum suppression threshold
      scoreThreshold: 0.75, // Minimum score for keypoint detection
    });

    setStatus('ready', 'Model loaded — move your hand to steer.');
    modelLoadedEl.textContent = 'Yes';
  } catch (error) {
    console.error('Failed to initialize TensorFlow.js:', error);
    setStatus('error', 'Model unavailable — manual play is still available.');
    throw error;
  }
}

/**
 * Initialize webcam video stream
 *
 * Key Concepts:
 * - navigator.mediaDevices.getUserMedia(): Request camera access
 * - facingMode: 'user' for front camera, 'environment' for back
 * - Video must be playing before we can read frames
 */
async function initializeWebcam(): Promise<void> {
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera access is not available. Open this page on localhost or HTTPS.');
    }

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

    // Wait for video to be ready
    await new Promise<void>((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        cleanup();
        reject(new Error('The camera did not start in time.'));
      }, 10000);
      const cleanup = () => {
        window.clearTimeout(timeoutId);
        video.removeEventListener('loadeddata', onLoadedData);
        video.removeEventListener('error', onVideoError);
      };
      const onLoadedData = () => {
        cleanup();
        // Set canvas size to match video
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        resolve();
      };
      const onVideoError = () => {
        cleanup();
        reject(new Error('The browser could not read the camera video.'));
      };
      video.addEventListener('loadeddata', onLoadedData, { once: true });
      video.addEventListener('error', onVideoError, { once: true });
    });

    // Play video (required for readPixels to work)
    await video.play();
  } catch (error) {
    console.error('Webcam access denied:', error);
    const stream = video.srcObject as MediaStream | null;
    stream?.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    const errorName = error instanceof Error ? error.name : '';
    const errorMessage = error instanceof Error ? error.message : '';
    if (errorName === 'NotAllowedError' || errorName === 'SecurityError') {
      setStatus('error', 'Camera permission blocked — allow access and reload.');
    } else if (errorName === 'NotFoundError' || errorName === 'OverconstrainedError') {
      setStatus('error', 'No compatible camera found — manual play is available.');
    } else if (errorMessage.includes('localhost or HTTPS')) {
      setStatus('error', 'Open on localhost or HTTPS to use the camera.');
    } else {
      setStatus('error', 'Camera unavailable — manual play is still available.');
    }
    throw error;
  }
}

/**
 * Main inference loop - runs at ~30 FPS
 *
 * Key Concepts:
 * - requestAnimationFrame: Browser-optimized animation loop
 * - model.estimateHands(): Runs inference on video frame
 * - Tensor disposal: CRITICAL for memory management
 * - tf.tidy(): Auto-disposes intermediate tensors
 */
async function runInference(): Promise<void> {
  if (!model || video.readyState !== video.HAVE_ENOUGH_DATA) {
    animationFrameId = requestAnimationFrame(runInference);
    return;
  }

  const startTime = performance.now();

  try {
    // Run hand detection on current video frame
    // This internally:
    // 1. Converts video frame to tensor (WebGL texture upload)
    // 2. Runs palm detection model
    // 3. Runs hand landmark model on detected regions
    // 4. Returns keypoints in original image coordinates
    const predictions = await model.estimateHands(video, true); // flipHorizontal = true

    const inferenceTime = performance.now() - startTime;

    // Process predictions
    if (predictions.length > 0) {
      const hand = predictions[0] as unknown as HandKeypoints;

      updateSteeringFromHand(hand, inferenceTime);
      updateKeypointDebug(hand);
      drawHandSkeleton(hand);
    } else {
      // No hand detected
      updateSteeringFromHand(null, inferenceTime);
      clearKeypointDebug();
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    updateTFMetrics(inferenceTime);
  } catch (error) {
    console.error('Inference error:', error);
  }

  // Calculate FPS
  const now = performance.now();
  fps = Math.round(1000 / (now - lastFrameTime));
  lastFrameTime = now;
  fpsCounter.textContent = `FPS: ${fps}`;

  // Schedule next frame
  animationFrameId = requestAnimationFrame(runInference);
}

// ============================================================================
// CANVAS RENDERING (Optional: Draw hand skeleton)
// ============================================================================

/**
 * Draw hand keypoints and connections on canvas
 * This visualizes what the model "sees"
 */
function drawHandSkeleton(keypoints: HandKeypoints): void {
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const landmarks = keypoints.landmarks;

  // Hand connection pairs (MediaPipe hand topology)
  const connections = [
    // Thumb
    [0, 1], [1, 2], [2, 3], [3, 4],
    // Index
    [0, 5], [5, 6], [6, 7], [7, 8],
    // Middle
    [0, 9], [9, 10], [10, 11], [11, 12],
    // Ring
    [0, 13], [13, 14], [14, 15], [15, 16],
    // Pinky
    [0, 17], [17, 18], [18, 19], [19, 20],
    // Palm connections
    [5, 9], [9, 13], [13, 17],
  ];

  // Draw connections with cyberpunk style
  const gradient = ctx.createLinearGradient(0, 0, canvas.width, canvas.height);
  gradient.addColorStop(0, '#06b6d4');
  gradient.addColorStop(0.5, '#a855f7');
  gradient.addColorStop(1, '#fbbf24');

  ctx.strokeStyle = gradient;
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.shadowColor = '#06b6d4';
  ctx.shadowBlur = 10;

  ctx.beginPath();
  connections.forEach(([from, to]) => {
    const p1 = landmarks[from];
    const p2 = landmarks[to];
    if (p1 && p2) {
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
    }
  });
  ctx.stroke();
  ctx.shadowBlur = 0;

  // Draw keypoints
  landmarks.forEach((point, i) => {
    const isJoint = [0, 4, 8, 12, 16, 20].includes(i);
    ctx.fillStyle = isJoint ? '#fbbf24' : '#06b6d4';
    ctx.shadowColor = isJoint ? '#fbbf24' : '#06b6d4';
    ctx.shadowBlur = isJoint ? 15 : 8;
    ctx.beginPath();
    ctx.arc(point[0], point[1], isJoint ? 8 : 5, 0, Math.PI * 2);
    ctx.fill();

    // Draw landmark index for debugging
    ctx.fillStyle = 'rgba(255,255,255,0.8)';
    ctx.font = '11px JetBrains Mono';
    ctx.fillText(String(i), point[0] + 10, point[1] - 10);
    ctx.shadowBlur = 0;
  });
}

// ============================================================================
// EVENT HANDLERS
// ============================================================================

/**
 * Keyboard steering provides a fallback when a camera is unavailable.
 */
raceStartBtn.addEventListener('click', startRace);

window.addEventListener('keydown', (event) => {
  if (event.key === 'ArrowLeft' || event.key.toLowerCase() === 'a') {
    keyboardSteering = -1;
    event.preventDefault();
  } else if (event.key === 'ArrowRight' || event.key.toLowerCase() === 'd') {
    keyboardSteering = 1;
    event.preventDefault();
  }
});

window.addEventListener('keyup', (event) => {
  if (['ArrowLeft', 'ArrowRight', 'a', 'd'].includes(event.key)) keyboardSteering = 0;
});

tutorialOverlay.addEventListener('click', (event) => {
  if (!(event.target instanceof Element)) return;
  const button = event.target.closest<HTMLButtonElement>('.tutorial-btn');
  if (!button) return;

  if (button.dataset.complete === 'true') {
    closeTutorial();
    return;
  }

  const step = Number(button.dataset.next ?? button.dataset.prev);
  if (Number.isInteger(step) && step >= 1 && step <= tutorialSteps.length) {
    currentTutorialStep = step - 1;
    updateTutorialStep();
  }
});

/**
 * Handle window resize
 */
window.addEventListener('resize', () => {
  resizeRacingCanvas();
  if (video.videoWidth && video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
});

/**
 * Handle page visibility change (pause when tab hidden)
 */
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    if (animationFrameId) {
      cancelAnimationFrame(animationFrameId);
      animationFrameId = null;
    }
    if (raceFrameId !== null) {
      cancelAnimationFrame(raceFrameId);
      raceFrameId = null;
    }
  } else {
    if (!animationFrameId) {
      animationFrameId = requestAnimationFrame(runInference);
    }
    if (raceRunning && raceFrameId === null) {
      lastRaceFrame = performance.now();
      raceFrameId = requestAnimationFrame(runRaceFrame);
    }
  }
});

/**
 * Cleanup on page unload
 */
window.addEventListener('beforeunload', () => {
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
  }
  if (raceFrameId !== null) {
    cancelAnimationFrame(raceFrameId);
  }
  // Stop video stream
  const stream = video.srcObject as MediaStream;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  // Dispose TensorFlow.js memory
  tf.disposeVariables();
});

// ============================================================================
// APPLICATION ENTRY POINT
// ============================================================================

/**
 * Main initialization function
 * Runs all setup in sequence with proper error handling
 */
async function main(): Promise<void> {
  console.log('🚀 Starting Hand Gesture Controller...');
  console.log('TensorFlow.js version:', tf.version.tfjs);

  hasSeenTutorial = localStorage.getItem('handGestureTutorial') === 'true';
  bestRaceDistance = Number(localStorage.getItem('gestureRacerBest')) || 0;
  updateRaceStats();
  resizeRacingCanvas();

  try {
    // Step 1: Initialize TensorFlow.js and load model
    await initializeTensorFlow();

    // Step 2: Initialize webcam
    setStatus('loading', 'Waiting for camera permission...');
    await initializeWebcam();
    setStatus('ready', 'Camera ready — move your hand to steer.');

    // Step 3: Start inference loop
    animationFrameId = requestAnimationFrame(runInference);

    // Show tutorial on first visit
    if (!hasSeenTutorial) {
      setTimeout(showTutorial, 1000);
    }

    console.log('✅ Application ready!');
  } catch (error) {
    console.error('❌ Initialization failed:', error);
    if (!statusDot.classList.contains('error')) {
      setStatus('error', 'Setup failed — manual play is still available.');
    }
    // Still show tutorial even if camera fails
    if (!hasSeenTutorial) {
      setTimeout(showTutorial, 1000);
    }
  }
}

// Start the application
main();