/**
 * Hand Gesture Game Controller - TensorFlow.js Project 1
 *
 * This project demonstrates:
 * 1. Loading a pre-trained model from TensorFlow Hub
 * 2. Accessing webcam video stream
 * 3. Real-time inference at 30+ FPS
 * 4. Hand keypoint detection and gesture classification
 * 5. TensorFlow.js memory management
 * 6. WebGL-accelerated computation
 *
 * Model: Handpose (MediaPipe-based hand tracking)
 * - Detects 21 3D hand keypoints
 * - Runs entirely in browser via WebGL
 * - ~10-15ms inference on modern GPUs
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
  annotations: {
    thumb: number[][];
    indexFinger: number[][];
    middleFinger: number[][];
    ringFinger: number[][];
    pinky: number[][];
    palmBase: number[][];
  };
  handedness?: number; // 0 = right, 1 = left (MediaPipe convention)
}

interface GestureResult {
  name: 'rock' | 'paper' | 'scissors' | 'unknown';
  confidence: number;
  keypoints: HandKeypoints | null;
}

type GameChoice = 'rock' | 'paper' | 'scissors';
type GameResult = 'win' | 'lose' | 'draw';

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

// Game Elements
const scoreYouValue = document.getElementById('scoreYouValue') as HTMLDivElement;
const scoreAIValue = document.getElementById('scoreAIValue') as HTMLDivElement;
const resultText = document.getElementById('resultText') as HTMLDivElement;
const resultDetail = document.getElementById('resultDetail') as HTMLDivElement;
const choiceBtns = document.querySelectorAll<HTMLButtonElement>('.choice-btn');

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

// ============================================================================
// APPLICATION STATE
// ============================================================================

let model: handpose.HandPose | null = null;
let isModelLoading = false;
let animationFrameId: number | null = null;
let lastFrameTime = 0;
let fps = 0;

// Game state
let playerScore = 0;
let aiScore = 0;
let currentGesture: GameChoice | null = null;
let lastGameTime = 0;
const GAME_COOLDOWN = 1500; // ms between games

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
 * Calculate Euclidean distance between two 3D points
 */
function distance3D(a: number[], b: number[]): number {
  return Math.sqrt(
    Math.pow(a[0] - b[0], 2) +
    Math.pow(a[1] - b[1], 2) +
    Math.pow(a[2] - b[2], 2)
  );
}

/**
 * Determine if fingers are extended (for gesture recognition)
 * Uses distance from fingertip to palm base vs finger MCP joint
 */
function isFingerExtended(keypoints: HandKeypoints, fingerName: keyof HandKeypoints['annotations']): boolean {
  const finger = keypoints.annotations[fingerName];
  if (!finger || finger.length < 4) return false;

  // Tip is last joint, MCP is first joint (where finger meets palm)
  const tip = finger[3];
  const mcp = finger[0];
  const palmBase = keypoints.annotations.palmBase[0];

  // Distance from tip to palm vs MCP to palm
  const tipToPalm = distance3D(tip, palmBase);
  const mcpToPalm = distance3D(mcp, palmBase);

  // Finger is extended if tip is significantly further from palm than MCP
  return tipToPalm > mcpToPalm * 1.3;
}

/**
 * Classify hand gesture based on finger extension pattern
 * This is a simple rule-based classifier - production would use a trained model
 */
function classifyGesture(keypoints: HandKeypoints): GestureResult {
  const fingers = {
    thumb: isFingerExtended(keypoints, 'thumb'),
    index: isFingerExtended(keypoints, 'indexFinger'),
    middle: isFingerExtended(keypoints, 'middleFinger'),
    ring: isFingerExtended(keypoints, 'ringFinger'),
    pinky: isFingerExtended(keypoints, 'pinky'),
  };

  const extendedCount = Object.values(fingers).filter(Boolean).length;

  // Rock: No fingers extended (fist)
  if (extendedCount === 0) {
    return { name: 'rock', confidence: 0.9, keypoints };
  }

  // Paper: All fingers extended
  if (extendedCount >= 4) {
    return { name: 'paper', confidence: 0.85, keypoints };
  }

  // Scissors: Only index and middle extended
  if (fingers.index && fingers.middle && !fingers.ring && !fingers.pinky) {
    return { name: 'scissors', confidence: 0.88, keypoints };
  }

  // Unknown gesture
  return { name: 'unknown', confidence: 0.3, keypoints };
}

/**
 * Determine game winner
 */
function determineWinner(player: GameChoice, ai: GameChoice): GameResult {
  if (player === ai) return 'draw';

  const wins: Record<GameChoice, GameChoice> = {
    rock: 'scissors',
    paper: 'rock',
    scissors: 'paper',
  };

  return wins[player] === ai ? 'win' : 'lose';
}

/**
 * Get random AI choice
 */
function getAIChoice(): GameChoice {
  const choices: GameChoice[] = ['rock', 'paper', 'scissors'];
  return choices[Math.floor(Math.random() * choices.length)];
}

/**
 * Update game UI with result
 */
function updateGameUI(playerChoice: GameChoice, aiChoice: GameChoice, result: GameResult) {
  // Update scores
  if (result === 'win') playerScore++;
  else if (result === 'lose') aiScore++;

  scoreYouValue.textContent = String(playerScore);
  scoreAIValue.textContent = String(aiScore);

  // Highlight winner
  document.getElementById('scoreYou')?.classList.toggle('winner', result === 'win');
  document.getElementById('scoreAI')?.classList.toggle('winner', result === 'lose');

  // Update result text
  const choiceEmoji: Record<GameChoice, string> = {
    rock: '✊',
    paper: '✋',
    scissors: '✌️',
  };

  const resultMessages: Record<GameResult, { text: string; detail: string; class: string }> = {
    win: {
      text: 'You Win! 🎉',
      detail: `Your ${choiceEmoji[playerChoice]} beats AI's ${choiceEmoji[aiChoice]}`,
      class: 'win',
    },
    lose: {
      text: 'AI Wins 😢',
      detail: `AI's ${choiceEmoji[aiChoice]} beats your ${choiceEmoji[playerChoice]}`,
      class: 'lose',
    },
    draw: {
      text: 'Draw! 🤝',
      detail: `Both chose ${choiceEmoji[playerChoice]}`,
      class: 'draw',
    },
  };

  const msg = resultMessages[result];
  resultText.textContent = msg.text;
  resultText.className = `result-text ${msg.class}`;
  resultDetail.textContent = msg.detail;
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
      statusDot.style.background = 'var(--danger)';
      break;
  }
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
    // Set WebGL backend for GPU acceleration
    // Falls back to WASM/CPU if WebGL unavailable
    await tf.setBackend('webgl');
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

    setStatus('ready', 'Model loaded - Show your hand!');
    modelLoadedEl.textContent = 'Yes';

    // Warm up the model with a dummy prediction
    // First inference is slower due to shader compilation
    const dummyTensor = tf.zeros([1, 256, 256, 3]);
    await model.estimateHands(dummyTensor as any);
    dummyTensor.dispose(); // CRITICAL: Clean up tensors to prevent memory leaks
  } catch (error) {
    console.error('Failed to initialize TensorFlow.js:', error);
    setStatus('error', 'Failed to load model. See console for details.');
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
    await new Promise<void>((resolve) => {
      video.onloadeddata = () => {
        // Set canvas size to match video
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        resolve();
      };
    });

    // Play video (required for readPixels to work)
    await video.play();
  } catch (error) {
    console.error('Webcam access denied:', error);
    setStatus('error', 'Camera access required. Please allow permissions.');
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
      const gesture = classifyGesture(hand);

      // Update UI with detection
      updateGestureUI(gesture, inferenceTime);
      updateKeypointDebug(hand);

      // Handle game logic
      handleGameLogic(gesture);
    } else {
      // No hand detected
      updateGestureUI({ name: 'unknown', confidence: 0, keypoints: null }, inferenceTime);
      clearKeypointDebug();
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

/**
 * Update gesture display UI
 */
function updateGestureUI(gesture: GestureResult, inferenceTime: number) {
  const emojiMap: Record<string, string> = {
    rock: '✊',
    paper: '✋',
    scissors: '✌️',
    unknown: '✋',
  };

  const nameMap: Record<string, string> = {
    rock: 'Rock (Fist)',
    paper: 'Paper (Open Hand)',
    scissors: 'Scissors (Two Fingers)',
    unknown: 'Unknown Gesture',
  };

  gestureIcon.textContent = emojiMap[gesture.name] || '✋';
  gestureName.textContent = nameMap[gesture.name] || 'Unknown';
  gestureConfidence.textContent = `Confidence: ${(gesture.confidence * 100).toFixed(0)}% | Inference: ${inferenceTime.toFixed(1)}ms`;

  // Visual feedback for detected gestures
  if (gesture.name !== 'unknown') {
    gestureIcon.classList.add('detected');
    confidenceBar.style.width = `${gesture.confidence * 100}%`;
  } else {
    gestureIcon.classList.remove('detected');
    confidenceBar.style.width = '0%';
  }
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

/**
 * Handle game logic with cooldown
 */
function handleGameLogic(gesture: GestureResult) {
  const now = Date.now();

  // Only process new gestures after cooldown
  if (now - lastGameTime < GAME_COOLDOWN) return;
  if (gesture.name === 'unknown' || gesture.confidence < 0.7) return;
  if (gesture.name === currentGesture) return; // Same gesture, wait for change

  currentGesture = gesture.name;
  lastGameTime = now;

  // Play round
  const aiChoice = getAIChoice();
  const result = determineWinner(gesture.name, aiChoice);
  updateGameUI(gesture.name, aiChoice, result);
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

  // Draw connections
  ctx.strokeStyle = 'rgba(34, 211, 238, 0.8)';
  ctx.lineWidth = 2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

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

  // Draw keypoints
  ctx.fillStyle = '#22d3ee';
  landmarks.forEach((point, i) => {
    ctx.beginPath();
    ctx.arc(point[0], point[1], i === 0 ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();

    // Draw landmark index for debugging
    ctx.fillStyle = 'rgba(255,255,255,0.7)';
    ctx.font = '10px JetBrains Mono';
    ctx.fillText(String(i), point[0] + 8, point[1] - 8);
    ctx.fillStyle = '#22d3ee';
  });
}

// ============================================================================
// EVENT HANDLERS
// ============================================================================

/**
 * Handle manual choice buttons (for testing without camera)
 */
choiceBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const choice = btn.dataset.gesture as GameChoice;
    if (!choice) return;

    const aiChoice = getAIChoice();
    const result = determineWinner(choice, aiChoice);
    updateGameUI(choice, aiChoice, result);
  });
});

/**
 * Handle window resize
 */
window.addEventListener('resize', () => {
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
  } else {
    if (!animationFrameId) {
      animationFrameId = requestAnimationFrame(runInference);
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

  try {
    // Step 1: Initialize TensorFlow.js and load model
    await initializeTensorFlow();

    // Step 2: Initialize webcam
    await initializeWebcam();

    // Step 3: Start inference loop
    animationFrameId = requestAnimationFrame(runInference);

    console.log('✅ Application ready!');
  } catch (error) {
    console.error('❌ Initialization failed:', error);
    setStatus('error', 'Failed to initialize. Check console for details.');
  }
}

// Start the application
main();