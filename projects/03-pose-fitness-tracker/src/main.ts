/**
 * Pose Fitness Tracker - Real-time Exercise Analysis
 * TensorFlow.js Project 3
 *
 * This project demonstrates REAL-TIME POSE ESTIMATION in the browser:
 * 1. Load MoveNet (lightning-fast pose detection model)
 * 2. Detect 17 body keypoints at 30+ FPS
 * 3. Calculate joint angles from keypoints
 * 4. Classify exercise phases (up/down) using state machines
 * 5. Count reps and analyze form quality
 * 6. Provide real-time visual/audio feedback
 *
 * Key Concepts:
 * - MoveNet: Single-person pose estimation (17 keypoints)
 * - Keypoint confidence scoring
 * - Angle calculation from 2D coordinates
 * - State machine for rep counting
 * - Temporal smoothing for stability
 * - Form analysis rules per exercise
 */

// ============================================================================
// IMPORTS & TYPE DEFINITIONS
// ============================================================================

import * as tf from '@tensorflow/tfjs';
import * as poseDetection from '@tensorflow-models/pose-detection';

// Types - aligned with @tensorflow-models/pose-detection library types
interface Keypoint {
  x: number;
  y: number;
  score?: number;
  name?: string; // Library uses optional name
}

interface Pose {
  keypoints: Keypoint[];
  score: number;
}

interface AngleInfo {
  name: string;
  value: number;
  target: { min: number; max: number };
  joints: [string, string, string]; // [joint1, joint2 (vertex), joint3]
}

interface ExerciseConfig {
  id: string;
  name: string;
  icon: string;
  desc: string;
  angles: AngleInfo[];
  phaseLogic: (angles: Map<string, number>) => 'up' | 'down' | 'transition';
  formChecks: (angles: Map<string, number>, phase: string) => FormFeedback[];
}

interface FormFeedback {
  id: string;
  text: string;
  status: 'good' | 'warn' | 'bad';
}

interface RepRecord {
  id: number;
  exercise: string;
  timestamp: number;
  duration: number;
  formScore: number;
  phase: string;
}

interface ExerciseState {
  currentPhase: 'up' | 'down' | 'transition';
  repCount: number;
  phaseStartTime: number;
  lastRepTime: number;
  formScores: number[];
  smoothedAngles: Map<string, number>;
}

// ============================================================================
// DOM ELEMENTS
// ============================================================================

const video = document.getElementById('video') as HTMLVideoElement;
const overlay = document.getElementById('overlay') as HTMLCanvasElement;
const ctx = overlay.getContext('2d')!;
const noCameraMessage = document.getElementById('noCameraMessage') as HTMLDivElement;

const startCameraBtn = document.getElementById('startCameraBtn') as HTMLButtonElement;
const calibrateBtn = document.getElementById('calibrateBtn') as HTMLButtonElement;
const calibrationOverlay = document.getElementById('calibrationOverlay') as HTMLDivElement;
const calibrationNext = document.getElementById('calibrationNext') as HTMLButtonElement;

const exerciseSelector = document.getElementById('exerciseSelector') as HTMLDivElement;
const repCountEl = document.getElementById('repCount') as HTMLDivElement;
const currentPhaseEl = document.getElementById('currentPhase') as HTMLDivElement;
const formScoreEl = document.getElementById('formScore') as HTMLDivElement;
const sessionTimeEl = document.getElementById('sessionTime') as HTMLDivElement;

const angleVisualizer = document.getElementById('angleVisualizer') as HTMLDivElement;
const repHistory = document.getElementById('repHistory') as HTMLDivElement;
const clearHistoryBtn = document.getElementById('clearHistoryBtn') as HTMLButtonElement;

// Form indicators
const indicatorElements = {
  back: document.getElementById('indicator-back') as HTMLDivElement,
  knees: document.getElementById('indicator-knees') as HTMLDivElement,
  depth: document.getElementById('indicator-depth') as HTMLDivElement,
  tempo: document.getElementById('indicator-tempo') as HTMLDivElement,
};
const feedbackElements = {
  back: document.getElementById('feedback-back') as HTMLSpanElement,
  knees: document.getElementById('feedback-knees') as HTMLSpanElement,
  depth: document.getElementById('feedback-depth') as HTMLSpanElement,
  tempo: document.getElementById('feedback-tempo') as HTMLSpanElement,
};

// Model info
const modelBackendEl = document.getElementById('modelBackend') as HTMLSpanElement;
const tfMemoryEl = document.getElementById('tfMemory') as HTMLSpanElement;
const fpsEl = document.getElementById('fps') as HTMLSpanElement;

// ============================================================================
// STATE
// ============================================================================

let detector: poseDetection.PoseDetector | null = null;
let isCameraRunning = false;
let animationFrameId: number | null = null;
let sessionStartTime = 0;
let sessionTimerId: number | null = null;

// Exercise system
let currentExercise: ExerciseConfig | null = null;
let exerciseState: ExerciseState = {
  currentPhase: 'up',
  repCount: 0,
  phaseStartTime: 0,
  lastRepTime: 0,
  formScores: [],
  smoothedAngles: new Map(),
};

const repHistoryData: RepRecord[] = [];
let repIdCounter = 0;

// Keypoint indices (MoveNet 17 keypoints)
const KEYPOINT_NAMES = [
  'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
  'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
  'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
];

const KEYPOINT_INDEX: Record<string, number> = {};
KEYPOINT_NAMES.forEach((name, i) => KEYPOINT_INDEX[name] = i);

// Smoothing factor for angles (0-1, higher = more smoothing)
const SMOOTHING_ALPHA = 0.3;
const MIN_KEYPOINT_SCORE = 0.3;

// ============================================================================
// EXERCISE DEFINITIONS
// ============================================================================

const EXERCISES: ExerciseConfig[] = [
  {
    id: 'squat',
    name: 'Squats',
    icon: '🏋️',
    desc: 'Legs & glutes',
    angles: [
      {
        name: 'Left Knee',
        value: 0,
        target: { min: 70, max: 170 },
        joints: ['left_hip', 'left_knee', 'left_ankle']
      },
      {
        name: 'Right Knee',
        value: 0,
        target: { min: 70, max: 170 },
        joints: ['right_hip', 'right_knee', 'right_ankle']
      },
      {
        name: 'Hip Angle',
        value: 0,
        target: { min: 45, max: 180 },
        joints: ['left_shoulder', 'left_hip', 'left_knee']
      },
    ],
    phaseLogic: (angles) => {
      const leftKnee = angles.get('Left Knee') ?? 0;
      const rightKnee = angles.get('Right Knee') ?? 0;
      const kneeAngle = (leftKnee + rightKnee) / 2;
      if (kneeAngle < 100) return 'down';
      if (kneeAngle > 150) return 'up';
      return 'transition';
    },
    formChecks: (angles, phase) => {
      const feedback: FormFeedback[] = [];
      const kneeAngle = (angles.get('Left Knee')! + angles.get('Right Knee')!) / 2;
      const hipAngle = angles.get('Hip Angle')!;

      // Back straight (hip angle)
      if (hipAngle < 60) {
        feedback.push({ id: 'back', text: 'Keep chest up, back straight', status: 'bad' });
      } else if (hipAngle < 80) {
        feedback.push({ id: 'back', text: 'Slightly lean forward', status: 'warn' });
      } else {
        feedback.push({ id: 'back', text: 'Good posture', status: 'good' });
      }

      // Knees aligned (don't cave in)
      const kneeDiff = Math.abs(angles.get('Left Knee')! - angles.get('Right Knee')!);
      if (kneeDiff > 20) {
        feedback.push({ id: 'knees', text: 'Knees caving - push out', status: 'bad' });
      } else if (kneeDiff > 10) {
        feedback.push({ id: 'knees', text: 'Slight knee imbalance', status: 'warn' });
      } else {
        feedback.push({ id: 'knees', text: 'Knees tracking well', status: 'good' });
      }

      // Depth
      if (phase === 'down') {
        if (kneeAngle < 80) {
          feedback.push({ id: 'depth', text: 'Excellent depth!', status: 'good' });
        } else if (kneeAngle < 110) {
          feedback.push({ id: 'depth', text: 'Good depth', status: 'good' });
        } else {
          feedback.push({ id: 'depth', text: 'Go deeper', status: 'warn' });
        }
      } else {
        feedback.push({ id: 'depth', text: 'Depth: ' + Math.round(kneeAngle) + '°', status: 'good' });
      }

      // Tempo
      const phaseDuration = performance.now() - exerciseState.phaseStartTime;
      if (phase === 'down' && phaseDuration < 800) {
        feedback.push({ id: 'tempo', text: 'Slow down!', status: 'warn' });
      } else if (phase === 'down' && phaseDuration < 500) {
        feedback.push({ id: 'tempo', text: 'Too fast - control it', status: 'bad' });
      } else {
        feedback.push({ id: 'tempo', text: 'Controlled tempo', status: 'good' });
      }

      return feedback;
    }
  },
  {
    id: 'pushup',
    name: 'Push-ups',
    icon: '💪',
    desc: 'Chest & triceps',
    angles: [
      {
        name: 'Left Elbow',
        value: 0,
        target: { min: 45, max: 170 },
        joints: ['left_shoulder', 'left_elbow', 'left_wrist']
      },
      {
        name: 'Right Elbow',
        value: 0,
        target: { min: 45, max: 170 },
        joints: ['right_shoulder', 'right_elbow', 'right_wrist']
      },
      {
        name: 'Body Line',
        value: 0,
        target: { min: 160, max: 180 },
        joints: ['left_shoulder', 'left_hip', 'left_ankle']
      },
    ],
    phaseLogic: (angles) => {
      const elbowAngle = (angles.get('Left Elbow')! + angles.get('Right Elbow')!) / 2;
      if (elbowAngle < 80) return 'down';
      if (elbowAngle > 150) return 'up';
      return 'transition';
    },
    formChecks: (angles, phase) => {
      const feedback: FormFeedback[] = [];
      const elbowAngle = (angles.get('Left Elbow')! + angles.get('Right Elbow')!) / 2;
      const bodyLine = angles.get('Body Line')!;

      // Body line (plank position)
      if (bodyLine < 150) {
        feedback.push({ id: 'back', text: 'Sagging hips - engage core', status: 'bad' });
      } else if (bodyLine < 165) {
        feedback.push({ id: 'back', text: 'Slight hip drop', status: 'warn' });
      } else {
        feedback.push({ id: 'back', text: 'Perfect plank position', status: 'good' });
      }

      // Elbow symmetry
      const elbowDiff = Math.abs(angles.get('Left Elbow')! - angles.get('Right Elbow')!);
      if (elbowDiff > 15) {
        feedback.push({ id: 'knees', text: 'Uneven elbows', status: 'warn' });
      } else {
        feedback.push({ id: 'knees', text: 'Elbows symmetric', status: 'good' });
      }

      // Depth
      if (phase === 'down') {
        if (elbowAngle < 60) {
          feedback.push({ id: 'depth', text: 'Great depth!', status: 'good' });
        } else if (elbowAngle < 90) {
          feedback.push({ id: 'depth', text: 'Good depth', status: 'good' });
        } else {
          feedback.push({ id: 'depth', text: 'Lower more', status: 'warn' });
        }
      } else {
        feedback.push({ id: 'depth', text: 'Elbow angle: ' + Math.round(elbowAngle) + '°', status: 'good' });
      }

      // Tempo
      const phaseDuration = performance.now() - exerciseState.phaseStartTime;
      if (phase === 'down' && phaseDuration < 600) {
        feedback.push({ id: 'tempo', text: 'Control the descent', status: 'warn' });
      } else {
        feedback.push({ id: 'tempo', text: 'Good tempo', status: 'good' });
      }

      return feedback;
    }
  },
  {
    id: 'lunge',
    name: 'Lunges',
    icon: '🦵',
    desc: 'Legs & balance',
    angles: [
      {
        name: 'Front Knee',
        value: 0,
        target: { min: 70, max: 170 },
        joints: ['left_hip', 'left_knee', 'left_ankle']
      },
      {
        name: 'Back Knee',
        value: 0,
        target: { min: 70, max: 170 },
        joints: ['right_hip', 'right_knee', 'right_ankle']
      },
      {
        name: 'Torso Angle',
        value: 0,
        target: { min: 80, max: 100 },
        joints: ['left_shoulder', 'left_hip', 'left_knee']
      },
    ],
    phaseLogic: (angles) => {
      const frontKnee = angles.get('Front Knee')!;
      if (frontKnee < 100) return 'down';
      if (frontKnee > 150) return 'up';
      return 'transition';
    },
    formChecks: (angles, phase) => {
      const feedback: FormFeedback[] = [];
      const frontKnee = angles.get('Front Knee')!;
      const backKnee = angles.get('Back Knee')!;
      const torso = angles.get('Torso Angle')!;

      // Torso upright
      if (torso < 70 || torso > 110) {
        feedback.push({ id: 'back', text: 'Keep torso upright', status: 'bad' });
      } else if (torso < 80 || torso > 100) {
        feedback.push({ id: 'back', text: 'Slight lean', status: 'warn' });
      } else {
        feedback.push({ id: 'back', text: 'Upright posture', status: 'good' });
      }

      // Knee alignment (front knee over ankle)
      if (phase === 'down' && frontKnee < 90) {
        feedback.push({ id: 'knees', text: 'Knee past toes', status: 'warn' });
      } else {
        feedback.push({ id: 'knees', text: 'Knee aligned', status: 'good' });
      }

      // Depth
      if (phase === 'down') {
        if (frontKnee < 80 && backKnee < 80) {
          feedback.push({ id: 'depth', text: 'Perfect depth!', status: 'good' });
        } else if (frontKnee < 110) {
          feedback.push({ id: 'depth', text: 'Good depth', status: 'good' });
        } else {
          feedback.push({ id: 'depth', text: 'Drop back knee', status: 'warn' });
        }
      } else {
        feedback.push({ id: 'depth', text: 'Front knee: ' + Math.round(frontKnee) + '°', status: 'good' });
      }

      feedback.push({ id: 'tempo', text: 'Steady pace', status: 'good' });
      return feedback;
    }
  },
  {
    id: 'plank',
    name: 'Plank Hold',
    icon: '🧘',
    desc: 'Core stability',
    angles: [
      {
        name: 'Body Line',
        value: 0,
        target: { min: 170, max: 180 },
        joints: ['left_shoulder', 'left_hip', 'left_ankle']
      },
      {
        name: 'Hip Angle',
        value: 0,
        target: { min: 170, max: 180 },
        joints: ['left_shoulder', 'left_hip', 'left_knee']
      },
    ],
    phaseLogic: () => 'up', // Static hold
    formChecks: (angles) => {
      const feedback: FormFeedback[] = [];
      const bodyLine = angles.get('Body Line')!;
      const hipAngle = angles.get('Hip Angle')!;

      if (bodyLine < 150) {
        feedback.push({ id: 'back', text: 'Hips sagging - engage core!', status: 'bad' });
      } else if (bodyLine < 165) {
        feedback.push({ id: 'back', text: 'Slight hip drop', status: 'warn' });
      } else {
        feedback.push({ id: 'back', text: 'Perfect alignment', status: 'good' });
      }

      if (hipAngle < 160) {
        feedback.push({ id: 'knees', text: 'Hips too high', status: 'warn' });
      } else {
        feedback.push({ id: 'knees', text: 'Hip level good', status: 'good' });
      }

      feedback.push({ id: 'depth', text: 'Hold steady', status: 'good' });
      feedback.push({ id: 'tempo', text: 'Breathe normally', status: 'good' });
      return feedback;
    }
  },
];

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

function calculateAngle(p1: Keypoint, p2: Keypoint, p3: Keypoint): number {
  // Angle at p2 (vertex) between p1-p2-p3
  const v1 = { x: p1.x - p2.x, y: p1.y - p2.y };
  const v2 = { x: p3.x - p2.x, y: p3.y - p2.y };

  const dot = v1.x * v2.x + v1.y * v2.y;
  const mag1 = Math.hypot(v1.x, v1.y);
  const mag2 = Math.hypot(v2.x, v2.y);

  if (mag1 === 0 || mag2 === 0) return 0;

  const cosAngle = Math.max(-1, Math.min(1, dot / (mag1 * mag2)));
  return Math.acos(cosAngle) * (180 / Math.PI);
}

function getKeypoint(pose: Pose, name: string): Keypoint | null {
  const idx = KEYPOINT_INDEX[name];
  if (idx === undefined) return null;
  const kp = pose.keypoints[idx];
  if (kp.score === undefined || kp.score < MIN_KEYPOINT_SCORE) return null;
  return kp;
}

function calculateAllAngles(pose: Pose): Map<string, number> {
  const angles = new Map<string, number>();

  if (!currentExercise) return angles;

  for (const angleInfo of currentExercise.angles) {
    const [j1, j2, j3] = angleInfo.joints;
    const kp1 = getKeypoint(pose, j1);
    const kp2 = getKeypoint(pose, j2);
    const kp3 = getKeypoint(pose, j3);

    if (kp1 && kp2 && kp3) {
      const angle = calculateAngle(kp1, kp2, kp3);

      // Smooth angle
      const prevAngle = exerciseState.smoothedAngles.get(angleInfo.name) || angle;
      const smoothed = prevAngle * (1 - SMOOTHING_ALPHA) + angle * SMOOTHING_ALPHA;
      exerciseState.smoothedAngles.set(angleInfo.name, smoothed);
      angles.set(angleInfo.name, smoothed);
    }
  }

  return angles;
}

// ============================================================================
// RENDERING
// ============================================================================

function drawPose(pose: Pose): void {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const keypoints = pose.keypoints;
  const scaleX = overlay.width / video.videoWidth;
  const scaleY = overlay.height / video.videoHeight;

  // Draw connections (skeleton)
  const connections = [
    ['nose', 'left_eye'], ['nose', 'right_eye'],
    ['left_eye', 'left_ear'], ['right_eye', 'right_ear'],
    ['nose', 'left_shoulder'], ['nose', 'right_shoulder'],
    ['left_shoulder', 'right_shoulder'],
    ['left_shoulder', 'left_elbow'], ['right_shoulder', 'right_elbow'],
    ['left_elbow', 'left_wrist'], ['right_elbow', 'right_wrist'],
    ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
    ['left_hip', 'right_hip'],
    ['left_hip', 'left_knee'], ['right_hip', 'right_knee'],
    ['left_knee', 'left_ankle'], ['right_knee', 'right_ankle'],
  ];

  ctx.strokeStyle = 'rgba(34, 211, 232, 0.8)';
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';

  for (const [from, to] of connections) {
    const kp1 = getKeypoint(pose, from);
    const kp2 = getKeypoint(pose, to);
    if (kp1 && kp2) {
      ctx.beginPath();
      ctx.moveTo(kp1.x * scaleX, kp1.y * scaleY);
      ctx.lineTo(kp2.x * scaleX, kp2.y * scaleY);
      ctx.stroke();
    }
  }

  // Draw keypoints
  for (const kp of keypoints) {
    if (kp.score === undefined || kp.score < MIN_KEYPOINT_SCORE) continue;

    const x = kp.x * scaleX;
    const y = kp.y * scaleY;

    // Outer ring
    ctx.fillStyle = 'rgba(34, 211, 232, 0.3)';
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fill();

    // Inner dot
    ctx.fillStyle = '#22d3ee';
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Draw angle indicators for current exercise
  if (currentExercise) {
    drawAngleIndicators(pose, scaleX, scaleY);
  }
}

function drawAngleIndicators(pose: Pose, scaleX: number, scaleY: number): void {
  if (!currentExercise) return;

  for (const angleInfo of currentExercise.angles) {
    const [j1, j2, j3] = angleInfo.joints;
    const kp1 = getKeypoint(pose, j1);
    const kp2 = getKeypoint(pose, j2);
    const kp3 = getKeypoint(pose, j3);

    if (!kp1 || !kp2 || !kp3) continue;

    const x2 = kp2.x * scaleX;
    const y2 = kp2.y * scaleY;

    // Draw angle arc
    const angle = exerciseState.smoothedAngles.get(angleInfo.name);
    if (angle === undefined) continue;

    const isGood = angle >= angleInfo.target.min && angle <= angleInfo.target.max;
    ctx.strokeStyle = isGood ? 'rgba(34, 197, 94, 0.8)' : 'rgba(239, 68, 68, 0.8)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(x2, y2, 40, -Math.PI / 2, -Math.PI / 2 + (angle / 180) * Math.PI);
    ctx.stroke();

    // Angle label
    ctx.fillStyle = isGood ? '#22c55e' : '#ef4444';
    ctx.font = 'bold 14px system-ui';
    ctx.fillText(`${Math.round(angle)}°`, x2 + 45, y2 - 45);
  }
}

function renderAngleMeters(): void {
  if (!currentExercise) {
    angleVisualizer.innerHTML = '<p class="empty-state">Select an exercise</p>';
    return;
  }

  angleVisualizer.innerHTML = '';

  for (const angleInfo of currentExercise.angles) {
    const angle = exerciseState.smoothedAngles.get(angleInfo.name) || 0;
    const percentage = Math.min(1, Math.max(0, (angle - angleInfo.target.min) / (angleInfo.target.max - angleInfo.target.min)));
    const isGood = angle >= angleInfo.target.min && angle <= angleInfo.target.max;
    const circumference = 2 * Math.PI * 40; // r=40
    const offset = circumference * (1 - percentage);

    const div = document.createElement('div');
    div.className = 'angle-meter';
    div.innerHTML = `
      <h5>${angleInfo.name}</h5>
      <div class="angle-circle">
        <svg viewBox="0 0 100 100">
          <circle class="bg" cx="50" cy="50" r="40" />
          <circle class="progress" cx="50" cy="50" r="40"
            stroke-dasharray="${circumference}"
            stroke-dashoffset="${offset}"
            style="stroke: ${isGood ? 'var(--success)' : 'var(--danger)'}" />
        </svg>
      </div>
      <div class="angle-value">${Math.round(angle)}°</div>
      <div style="font-size:0.7rem;color:var(--muted);text-align:center;margin-top:4px;">
        Target: ${angleInfo.target.min}°-${angleInfo.target.max}°
      </div>
    `;
    angleVisualizer.appendChild(div);
  }
}

function updateFormFeedback(feedback: FormFeedback[]): void {
  for (const fb of feedback) {
    const indicator = indicatorElements[fb.id as keyof typeof indicatorElements];
    const textEl = feedbackElements[fb.id as keyof typeof feedbackElements];
    if (indicator && textEl) {
      indicator.className = `feedback-indicator ${fb.status}`;
      textEl.textContent = fb.text;
    }
  }
}

function addRepToHistory(exercise: string, duration: number, formScore: number, phase: string): void {
  repIdCounter++;
  const record: RepRecord = {
    id: repIdCounter,
    exercise,
    timestamp: Date.now(),
    duration,
    formScore,
    phase,
  };
  repHistoryData.unshift(record);

  // Keep last 50 reps
  if (repHistoryData.length > 50) repHistoryData.pop();

  renderRepHistory();
}

function renderRepHistory(): void {
  if (repHistoryData.length === 0) {
    repHistory.innerHTML = '<p class="empty-state">No reps recorded yet</p>';
    return;
  }

  repHistory.innerHTML = '';
  for (const rep of repHistoryData) {
    const time = new Date(rep.timestamp).toLocaleTimeString();
    const quality = rep.formScore >= 80 ? 'good' : rep.formScore >= 60 ? 'warn' : 'bad';
    const div = document.createElement('div');
    div.className = `rep-entry ${quality}`;
    div.innerHTML = `
      <span>#${rep.id} ${rep.exercise} - ${rep.duration.toFixed(1)}s</span>
      <span>${Math.round(rep.formScore)}% • ${time}</span>
    `;
    repHistory.appendChild(div);
  }
}

function formatTime(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, '0')}`;
}

// ============================================================================
// CAMERA & MODEL
// ============================================================================

async function startCamera(): Promise<void> {
  if (isCameraRunning) return;

  try {
    startCameraBtn.disabled = true;
    startCameraBtn.innerHTML = '<span>⏳</span> Starting...';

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
    await new Promise<void>(resolve => { video.onloadeddata = () => resolve(); });
    await video.play();

    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;

    isCameraRunning = true;
    noCameraMessage.style.display = 'none';
    startCameraBtn.innerHTML = '<span>✅</span> Camera Active';
    startCameraBtn.classList.add('btn-success');
    startCameraBtn.classList.remove('btn-primary');
    calibrateBtn.disabled = false;

    // Load model if needed
    if (!detector) {
      await loadModel();
    }

    // Start session timer
    sessionStartTime = performance.now();
    sessionTimerId = window.setInterval(updateSessionTime, 1000);

    // Start detection loop
    startDetectionLoop();
  } catch (error) {
    console.error('Camera error:', error);
    startCameraBtn.disabled = false;
    startCameraBtn.innerHTML = '<span>📷</span> Start Camera';
    alert('Camera access denied. Please allow permissions.');
  }
}

async function loadModel(): Promise<void> {
  startCameraBtn.innerHTML = '<span>🧠</span> Loading MoveNet...';

  try {
    // MoveNet: Lightning (fast) or Thunder (accurate)
    detector = await poseDetection.createDetector(
      poseDetection.SupportedModels.MoveNet,
      {
        modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
        enableSmoothing: true,
        minPoseScore: 0.25,
      }
    );

    console.log('MoveNet loaded');
    modelBackendEl.textContent = tf.getBackend() || '—';
    startCameraBtn.innerHTML = '<span>✅</span> Ready!';
  } catch (error) {
    console.error('Model load error:', error);
    alert('Failed to load MoveNet');
  }
}

let lastFrameTime = 0;
let fps = 0;

async function detectionLoop(): Promise<void> {
  if (!isCameraRunning || !detector) return;

  const now = performance.now();
  fps = 1000 / (now - lastFrameTime);
  lastFrameTime = now;
  fpsEl.textContent = `${Math.round(fps)} FPS`;

  // Run pose detection (outside tf.tidy since it returns a promise)
  try {
    const poses = await detector!.estimatePoses(video, { flipHorizontal: true });
    if (poses.length > 0) {
      // Convert library pose to our local type
      const libPose = poses[0];
      const pose: Pose = {
        keypoints: libPose.keypoints.map(kp => ({
          x: kp.x,
          y: kp.y,
          score: kp.score,
          name: kp.name,
        })),
        score: libPose.score ?? 0,
      };
      tf.tidy(() => {
        drawPose(pose);
        processPose(pose);
      });
    }
  } catch (err) {
    console.error('Detection error:', err);
  }

  tfMemoryEl.textContent = tf.memory().numBytes > 0
    ? `${(tf.memory().numBytes / 1024 / 1024).toFixed(1)} MB`
    : '—';

  animationFrameId = requestAnimationFrame(detectionLoop);
}

function startDetectionLoop(): void {
  lastFrameTime = performance.now();
  animationFrameId = requestAnimationFrame(detectionLoop);
}

function stopDetectionLoop(): void {
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }
  if (sessionTimerId) {
    clearInterval(sessionTimerId);
    sessionTimerId = null;
  }
}

function updateSessionTime(): void {
  sessionTimeEl.textContent = formatTime(performance.now() - sessionStartTime);
}

// ============================================================================
// POSE PROCESSING & REP COUNTING
// ============================================================================

function processPose(pose: Pose): void {
  if (!currentExercise) return;

  // Calculate angles
  const angles = calculateAllAngles(pose);
  renderAngleMeters();

  // Determine phase
  const newPhase = currentExercise.phaseLogic(angles);

  // Handle phase transitions for rep counting
  handlePhaseTransition(newPhase, angles);

  // Form feedback
  const feedback = currentExercise.formChecks(angles, newPhase);
  updateFormFeedback(feedback);

  // Update UI
  updateStatsUI(newPhase, feedback);
}

function handlePhaseTransition(newPhase: 'up' | 'down' | 'transition', angles: Map<string, number>): void {
  const prevPhase = exerciseState.currentPhase;

  if (newPhase !== prevPhase && newPhase !== 'transition') {
    const now = performance.now();
    const phaseDuration = now - exerciseState.phaseStartTime;

    // Count rep on up->down->up cycle (complete rep)
    if (prevPhase === 'down' && newPhase === 'up') {
      exerciseState.repCount++;
      repCountEl.textContent = String(exerciseState.repCount);

      // Calculate form score for this rep
      const formScore = calculateFormScore(angles);
      exerciseState.formScores.push(formScore);

      addRepToHistory(
        currentExercise!.name,
        phaseDuration / 1000,
        formScore,
        'complete'
      );
    }

    exerciseState.currentPhase = newPhase;
    exerciseState.phaseStartTime = now;
  }
}

function calculateFormScore(angles: Map<string, number>): number {
  if (!currentExercise) return 100;

  let totalScore = 0;
  let checks = 0;

  for (const angleInfo of currentExercise.angles) {
    const angle = angles.get(angleInfo.name) || 0;
    // Score based on how close to target range
    if (angle >= angleInfo.target.min && angle <= angleInfo.target.max) {
      totalScore += 100;
    } else {
      // Partial score based on distance from range
      const dist = Math.min(
        Math.abs(angle - angleInfo.target.min),
        Math.abs(angle - angleInfo.target.max)
      );
      totalScore += Math.max(0, 100 - dist * 2);
    }
    checks++;
  }

  return checks > 0 ? totalScore / checks : 100;
}

function updateStatsUI(phase: string, feedback: FormFeedback[]): void {
  currentPhaseEl.textContent = phase.charAt(0).toUpperCase() + phase.slice(1);
  currentPhaseEl.style.color =
    phase === 'up' ? 'var(--success)' :
    phase === 'down' ? 'var(--warning)' : 'var(--muted)';

  // Average form score
  const avgScore = exerciseState.formScores.length > 0
    ? exerciseState.formScores.reduce((a, b) => a + b, 0) / exerciseState.formScores.length
    : 100;
  formScoreEl.textContent = `${Math.round(avgScore)}%`;
  formScoreEl.style.color =
    avgScore >= 80 ? 'var(--success)' :
    avgScore >= 60 ? 'var(--warning)' : 'var(--danger)';
}

// ============================================================================
// EXERCISE SELECTION
// ============================================================================

function renderExerciseSelector(): void {
  exerciseSelector.innerHTML = '';

  for (const exercise of EXERCISES) {
    const btn = document.createElement('button');
    btn.className = `exercise-btn ${exercise.id === currentExercise?.id ? 'active' : ''}`;
    btn.dataset.exerciseId = exercise.id;
    btn.innerHTML = `
      <div class="icon">${exercise.icon}</div>
      <div class="name">${exercise.name}</div>
      <div class="desc">${exercise.desc}</div>
    `;
    btn.addEventListener('click', () => selectExercise(exercise.id));
    exerciseSelector.appendChild(btn);
  }
}

function selectExercise(exerciseId: string): void {
  const exercise = EXERCISES.find(e => e.id === exerciseId);
  if (!exercise) return;

  currentExercise = exercise;
  exerciseState = {
    currentPhase: 'up',
    repCount: 0,
    phaseStartTime: performance.now(),
    lastRepTime: 0,
    formScores: [],
    smoothedAngles: new Map(),
  };

  repCountEl.textContent = '0';
  formScoreEl.textContent = '100%';
  formScoreEl.style.color = 'var(--success)';
  currentPhaseEl.textContent = '—';

  // Update UI
  document.querySelectorAll<HTMLButtonElement>('.exercise-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.exerciseId === exerciseId);
  });

  renderAngleMeters();
  updateFormFeedback([
    { id: 'back', text: 'Ready to start', status: 'good' },
    { id: 'knees', text: 'Ready to start', status: 'good' },
    { id: 'depth', text: 'Ready to start', status: 'good' },
    { id: 'tempo', text: 'Ready to start', status: 'good' },
  ]);
}

// ============================================================================
// CALIBRATION
// ============================================================================

calibrationNext.addEventListener('click', () => {
  calibrationOverlay.classList.add('hidden');
});

calibrateBtn.addEventListener('click', () => {
  calibrationOverlay.classList.remove('hidden');
});

// ============================================================================
// EVENT HANDLERS
// ============================================================================

startCameraBtn.addEventListener('click', startCamera);
clearHistoryBtn.addEventListener('click', () => {
  repHistoryData.length = 0;
  repIdCounter = 0;
  renderRepHistory();
});

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && isCameraRunning) {
    e.preventDefault();
    // Quick rep reset
    if (e.shiftKey) {
      exerciseState.repCount = 0;
      exerciseState.formScores = [];
      repCountEl.textContent = '0';
      formScoreEl.textContent = '100%';
    }
  }
  if (e.key === 'r' && isCameraRunning) {
    exerciseState.repCount = 0;
    exerciseState.formScores = [];
    repCountEl.textContent = '0';
    formScoreEl.textContent = '100%';
  }
});

// Cleanup
window.addEventListener('beforeunload', () => {
  stopDetectionLoop();

  const stream = video.srcObject as MediaStream;
  stream?.getTracks().forEach(t => t.stop());

  detector?.dispose();
  tf.disposeVariables();
});

// ============================================================================
// INITIALIZATION
// ============================================================================

renderExerciseSelector();
selectExercise('squat'); // Default

console.log('🏋️ Pose Fitness Tracker initialized');
console.log('Exercises:', EXERCISES.map(e => e.name).join(', '));