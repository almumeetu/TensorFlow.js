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
type GameMode = 'classic' | 'tournament' | 'speedrun' | 'ai-vs-ai';

// Game mode configurations
interface GameModeConfig {
  name: string;
  description: string;
  icon: string;
  color: string;
}

const GAME_MODES: Record<GameMode, GameModeConfig> = {
  classic: {
    name: 'Classic',
    description: 'Play at your own pace. First to 5 wins!',
    icon: '🎮',
    color: '#06b6d4',
  },
  tournament: {
    name: 'Tournament',
    description: 'Best of 5 rounds. Win 3 to claim victory!',
    icon: '🏆',
    color: '#fbbf24',
  },
  speedrun: {
    name: 'Speed Run',
    description: '30 seconds. Maximum wins wins!',
    icon: '⚡',
    color: '#ef4444',
  },
  'ai-vs-ai': {
    name: 'AI vs AI',
    description: 'Watch two AIs battle it out!',
    icon: '🤖',
    color: '#a855f7',
  },
};

// Achievement types
interface Achievement {
  id: string;
  name: string;
  description: string;
  icon: string;
  unlocked: boolean;
  unlockedAt?: number;
}

const ACHIEVEMENTS: Achievement[] = [
  { id: 'first_win', name: 'First Blood', description: 'Win your first game', icon: '⚔️', unlocked: false },
  { id: 'streak_3', name: 'Hot Streak', description: 'Win 3 games in a row', icon: '🔥', unlocked: false },
  { id: 'streak_5', name: 'Unstoppable', description: 'Win 5 games in a row', icon: '💥', unlocked: false },
  { id: 'streak_10', name: 'Legendary', description: 'Win 10 games in a row', icon: '⭐', unlocked: false },
  { id: 'perfect_tournament', name: 'Flawless Victory', description: 'Win a tournament 3-0', icon: '💎', unlocked: false },
  { id: 'speed_demon', name: 'Speed Demon', description: 'Score 10+ wins in Speed Run', icon: '⚡', unlocked: false },
  { id: 'paper_cuts', name: 'Paper Cuts', description: 'Win 5 times with Paper', icon: '📄', unlocked: false },
  { id: 'rock_solid', name: 'Rock Solid', description: 'Win 5 times with Rock', icon: '🪨', unlocked: false },
  { id: 'sharp_scissors', name: 'Sharp Scissors', description: 'Win 5 times with Scissors', icon: '✂️', unlocked: false },
  { id: 'centurion', name: 'Centurion', description: 'Win 100 total games', icon: '💯', unlocked: false },
];

// Statistics tracking
interface GameStats {
  totalWins: number;
  totalLosses: number;
  totalDraws: number;
  currentStreak: number;
  bestStreak: number;
  winsByGesture: Record<GameChoice, number>;
  accuracy: number;
  speedRunBest: number;
  tournamentWins: number;
  tournamentLosses: number;
}

const DEFAULT_STATS: GameStats = {
  totalWins: 0,
  totalLosses: 0,
  totalDraws: 0,
  currentStreak: 0,
  bestStreak: 0,
  winsByGesture: { rock: 0, paper: 0, scissors: 0 },
  accuracy: 0,
  speedRunBest: 0,
  tournamentWins: 0,
  tournamentLosses: 0,
};

// Tournament state
interface TournamentState {
  round: number;
  playerWins: number;
  aiWins: number;
  isActive: boolean;
}

// Speed Run state
interface SpeedRunState {
  timeLeft: number;
  wins: number;
  isActive: boolean;
  startTime: number;
}

// AI vs AI state
interface AIVsAIState {
  ai1Wins: number;
  ai2Wins: number;
  isActive: boolean;
  round: number;
  intervalId: number | null;
}

// Particle system
interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  color: string;
  size: number;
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

// Stats Bar Elements
const statWins = document.getElementById('statWins') as HTMLSpanElement;
const statStreak = document.getElementById('statStreak') as HTMLSpanElement;
const statAccuracy = document.getElementById('statAccuracy') as HTMLSpanElement;
const statBest = document.getElementById('statBest') as HTMLSpanElement;

// Game Elements
const scoreYouValue = document.getElementById('scoreYouValue') as HTMLDivElement;
const scoreAIValue = document.getElementById('scoreAIValue') as HTMLDivElement;
const resultText = document.getElementById('resultText') as HTMLDivElement;
const resultDetail = document.getElementById('resultDetail') as HTMLDivElement;
const choiceBtns = document.querySelectorAll<HTMLButtonElement>('.choice-btn');

// Game Mode Elements
const modeBtns = document.querySelectorAll<HTMLButtonElement>('.mode-btn');
const tournamentInfo = document.getElementById('tournamentInfo') as HTMLDivElement;
const tournamentProgress = document.getElementById('tournamentProgress') as HTMLDivElement;
const tournamentScore = document.getElementById('tournamentScore') as HTMLSpanElement;
const speedrunInfo = document.getElementById('speedrunInfo') as HTMLDivElement;
const speedrunTimer = document.getElementById('speedrunTimer') as HTMLSpanElement;
const speedrunWins = document.getElementById('speedrunWins') as HTMLSpanElement;
const aiVsAIInfo = document.getElementById('aiVsAIInfo') as HTMLDivElement;
const aiVsAIScore = document.getElementById('aiVsAIScore') as HTMLSpanElement;
const aiVsAIRound = document.getElementById('aiVsAIRound') as HTMLSpanElement;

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

// Tutorial Elements
const tutorialOverlay = document.getElementById('tutorialOverlay') as HTMLDivElement;
const tutorialSteps = document.querySelectorAll<HTMLDivElement>('.tutorial-step');
const tutorialNext = document.getElementById('tutorialNext') as HTMLButtonElement;
const tutorialSkip = document.getElementById('tutorialSkip') as HTMLButtonElement;
const tutorialProgress = document.getElementById('tutorialProgress') as HTMLDivElement;

// Achievements
const achievementsContainer = document.getElementById('achievementsContainer') as HTMLDivElement;

// Particle canvas
const particleCanvas = document.getElementById('particleCanvas') as HTMLCanvasElement;
const particleCtx = particleCanvas.getContext('2d')!;

// ============================================================================
// APPLICATION STATE
// ============================================================================

let model: handpose.HandPose | null = null;
let animationFrameId: number | null = null;
let lastFrameTime = 0;
let fps = 0;

// Game state
let playerScore = 0;
let aiScore = 0;
let currentGesture: GameChoice | null = null;
let lastGameTime = 0;
const GAME_COOLDOWN = 1500; // ms between games

// Current game mode
let currentMode: GameMode = 'classic';

// Statistics
let stats: GameStats = { ...DEFAULT_STATS };

// Game mode states
let tournamentState: TournamentState = { round: 1, playerWins: 0, aiWins: 0, isActive: false };
let speedRunState: SpeedRunState = { timeLeft: 30, wins: 0, isActive: false, startTime: 0 };
let aiVsAIState: AIVsAIState = { ai1Wins: 0, ai2Wins: 0, isActive: false, round: 0, intervalId: null };

// Particle system
let particles: Particle[] = [];
let particleAnimationId: number | null = null;

// Tutorial state
let currentTutorialStep = 0;
let hasSeenTutorial = false;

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
 * Save stats to localStorage
 */
function saveStats(): void {
  localStorage.setItem('handGestureStats', JSON.stringify(stats));
  localStorage.setItem('handGestureAchievements', JSON.stringify(ACHIEVEMENTS.map(a => ({ id: a.id, unlocked: a.unlocked, unlockedAt: a.unlockedAt }))));
}

/**
 * Load stats from localStorage
 */
function loadStats(): void {
  const savedStats = localStorage.getItem('handGestureStats');
  if (savedStats) {
    stats = { ...DEFAULT_STATS, ...JSON.parse(savedStats) };
  }

  const savedAchievements = localStorage.getItem('handGestureAchievements');
  if (savedAchievements) {
    const parsed = JSON.parse(savedAchievements);
    parsed.forEach((saved: { id: string; unlocked: boolean; unlockedAt?: number }) => {
      const ach = ACHIEVEMENTS.find(a => a.id === saved.id);
      if (ach) {
        ach.unlocked = saved.unlocked;
        ach.unlockedAt = saved.unlockedAt;
      }
    });
  }

  hasSeenTutorial = localStorage.getItem('handGestureTutorial') === 'true';
  updateStatsUI();
  renderAchievements();
}

/**
 * Check and unlock achievements
 */
function checkAchievements(playerChoice: GameChoice, result: GameResult): void {
  if (result !== 'win') return;

  // First win
  if (stats.totalWins === 1 && !ACHIEVEMENTS.find(a => a.id === 'first_win')?.unlocked) {
    unlockAchievement('first_win');
  }

  // Streak achievements
  if (stats.currentStreak === 3) unlockAchievement('streak_3');
  if (stats.currentStreak === 5) unlockAchievement('streak_5');
  if (stats.currentStreak === 10) unlockAchievement('streak_10');

  // Gesture-specific wins
  stats.winsByGesture[playerChoice]++;
  if (stats.winsByGesture.rock >= 5) unlockAchievement('rock_solid');
  if (stats.winsByGesture.paper >= 5) unlockAchievement('paper_cuts');
  if (stats.winsByGesture.scissors >= 5) unlockAchievement('sharp_scissors');

  // Centurion
  if (stats.totalWins >= 100) unlockAchievement('centurion');

  // Tournament perfect
  if (currentMode === 'tournament' && tournamentState.playerWins === 3 && tournamentState.aiWins === 0) {
    unlockAchievement('perfect_tournament');
  }

  // Speed demon
  if (currentMode === 'speedrun' && speedRunState.wins >= 10) {
    unlockAchievement('speed_demon');
  }
}

/**
 * Unlock an achievement and show toast
 */
function unlockAchievement(id: string): void {
  const ach = ACHIEVEMENTS.find(a => a.id === id);
  if (!ach || ach.unlocked) return;

  ach.unlocked = true;
  ach.unlockedAt = Date.now();
  saveStats();
  showAchievementToast(ach);
  renderAchievements();
}

/**
 * Show achievement toast notification
 */
function showAchievementToast(ach: Achievement): void {
  const toast = document.createElement('div');
  toast.className = 'achievement-toast';
  toast.innerHTML = `
    <span class="toast-icon">${ach.icon}</span>
    <div class="toast-content">
      <span class="toast-title">Achievement Unlocked!</span>
      <span class="toast-name">${ach.name}</span>
    </div>
  `;
  achievementsContainer.appendChild(toast);

  // Animate in
  requestAnimationFrame(() => {
    toast.classList.add('show');
  });

  // Remove after 4 seconds
  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 500);
  }, 4000);
}

/**
 * Render achievements panel
 */
function renderAchievements(): void {
  // Re-render all achievements (static ones in HTML are updated via classes)
  ACHIEVEMENTS.forEach(ach => {
    const el = document.querySelector(`[data-achievement="${ach.id}"]`);
    if (el) {
      el.classList.toggle('unlocked', ach.unlocked);
    }
  });
}

/**
 * Create particle burst effect
 */
function createParticleBurst(x: number, y: number, color: string): void {
  const particleCount = 30;
  for (let i = 0; i < particleCount; i++) {
    const angle = (Math.PI * 2 * i) / particleCount + Math.random() * 0.5;
    const speed = 2 + Math.random() * 4;
    particles.push({
      x,
      y,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed - 2,
      life: 1,
      maxLife: 60 + Math.random() * 40,
      color,
      size: 4 + Math.random() * 6,
    });
  }
  if (!particleAnimationId) {
    particleAnimationId = requestAnimationFrame(animateParticles);
  }
}

/**
 * Animate particles
 */
function animateParticles(): void {
  particleCtx.clearRect(0, 0, particleCanvas.width, particleCanvas.height);

  particles = particles.filter(p => {
    p.life--;
    if (p.life <= 0) return false;

    p.x += p.vx;
    p.y += p.vy;
    p.vy += 0.1; // gravity
    p.vx *= 0.99; // air resistance

    const alpha = p.life / p.maxLife;
    particleCtx.globalAlpha = alpha;
    particleCtx.fillStyle = p.color;
    particleCtx.beginPath();
    particleCtx.arc(p.x, p.y, p.size * alpha, 0, Math.PI * 2);
    particleCtx.fill();

    return true;
  });

  particleCtx.globalAlpha = 1;

  if (particles.length > 0) {
    particleAnimationId = requestAnimationFrame(animateParticles);
  } else {
    particleAnimationId = null;
  }
}

/**
 * Update stats UI
 */
function updateStatsUI(): void {
  statWins.textContent = String(stats.totalWins);
  statStreak.textContent = String(stats.currentStreak);
  statBest.textContent = String(stats.bestStreak);

  const totalGames = stats.totalWins + stats.totalLosses + stats.totalDraws;
  stats.accuracy = totalGames > 0 ? Math.round((stats.totalWins / totalGames) * 100) : 0;
  statAccuracy.textContent = `${stats.accuracy}%`;
}

/**
 * Update game mode UI
 */
function updateGameModeUI(): void {
  const mode = GAME_MODES[currentMode];

  // Update mode buttons
  modeBtns.forEach(btn => {
    const isActive = btn.dataset.mode === currentMode;
    btn.classList.toggle('active', isActive);
    if (isActive) {
      btn.style.borderColor = mode.color;
      btn.style.boxShadow = `0 0 20px ${mode.color}40`;
    } else {
      btn.style.borderColor = '';
      btn.style.boxShadow = '';
    }
  });

  // Show/hide mode-specific panels
  tournamentInfo.style.display = currentMode === 'tournament' ? 'flex' : 'none';
  speedrunInfo.style.display = currentMode === 'speedrun' ? 'flex' : 'none';
  aiVsAIInfo.style.display = currentMode === 'ai-vs-ai' ? 'flex' : 'none';

  // Update tournament UI
  if (currentMode === 'tournament') {
    tournamentProgress.textContent = `Round ${tournamentState.round} of 5`;
    tournamentScore.textContent = `${tournamentState.playerWins} - ${tournamentState.aiWins}`;
  }

  // Update speedrun UI
  if (currentMode === 'speedrun') {
    speedrunTimer.textContent = `${speedRunState.timeLeft}s`;
    speedrunWins.textContent = String(speedRunState.wins);
  }

  // Update AI vs AI UI
  if (currentMode === 'ai-vs-ai') {
    aiVsAIScore.textContent = `${aiVsAIState.ai1Wins} - ${aiVsAIState.ai2Wins}`;
    aiVsAIRound.textContent = String(aiVsAIState.round);
  }
}

/**
 * Update game UI with result
 */
function updateGameUI(playerChoice: GameChoice, aiChoice: GameChoice, result: GameResult) {
  // Update scores based on mode
  if (currentMode === 'tournament' && tournamentState.isActive) {
    if (result === 'win') tournamentState.playerWins++;
    else if (result === 'lose') tournamentState.aiWins++;
  } else if (currentMode === 'speedrun' && speedRunState.isActive) {
    if (result === 'win') speedRunState.wins++;
  } else if (currentMode === 'ai-vs-ai' && aiVsAIState.isActive) {
    // AI vs AI handled separately
  } else {
    // Classic mode
    if (result === 'win') playerScore++;
    else if (result === 'lose') aiScore++;
  }

  scoreYouValue.textContent = currentMode === 'tournament' ? String(tournamentState.playerWins) :
                              currentMode === 'speedrun' ? String(speedRunState.wins) :
                              currentMode === 'ai-vs-ai' ? String(aiVsAIState.ai1Wins) :
                              String(playerScore);
  scoreAIValue.textContent = currentMode === 'tournament' ? String(tournamentState.aiWins) :
                             currentMode === 'speedrun' ? 'AI' :
                             currentMode === 'ai-vs-ai' ? String(aiVsAIState.ai2Wins) :
                             String(aiScore);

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

  // Update stats for classic mode
  if (currentMode === 'classic') {
    if (result === 'win') {
      stats.totalWins++;
      stats.currentStreak++;
      stats.bestStreak = Math.max(stats.bestStreak, stats.currentStreak);
    } else if (result === 'lose') {
      stats.totalLosses++;
      stats.currentStreak = 0;
    } else {
      stats.totalDraws++;
    }
    updateStatsUI();
    checkAchievements(playerChoice, result);
    saveStats();

    // Particle burst on win
    if (result === 'win') {
      const rect = resultText.getBoundingClientRect();
      const canvasRect = particleCanvas.getBoundingClientRect();
      createParticleBurst(
        rect.left + rect.width / 2 - canvasRect.left,
        rect.top - canvasRect.top,
        '#00ff88'
      );
    }
  }

  // Check tournament win/loss
  if (currentMode === 'tournament' && tournamentState.isActive) {
    if (tournamentState.playerWins >= 3 || tournamentState.aiWins >= 3) {
      endTournament();
    }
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

  if (gesture.name === 'unknown' || gesture.confidence < 0.7) {
    if (gesture.name === 'unknown') currentGesture = null;
    return;
  }

  // Only process new gestures after cooldown
  if (now - lastGameTime < GAME_COOLDOWN) return;
  if (gesture.name === currentGesture) return; // Same gesture, wait for change

  currentGesture = gesture.name;
  lastGameTime = now;

  // Play round based on mode
  if (currentMode === 'classic' || currentMode === 'tournament') {
    const aiChoice = getAIChoice();
    const result = determineWinner(gesture.name, aiChoice);
    updateGameUI(gesture.name, aiChoice, result);
  } else if (currentMode === 'speedrun' && speedRunState.isActive) {
    const aiChoice = getAIChoice();
    const result = determineWinner(gesture.name, aiChoice);
    updateGameUI(gesture.name, aiChoice, result);
  }
  // AI vs AI doesn't use player gestures
}

/**
 * Start tournament mode
 */
function startTournament(): void {
  tournamentState = { round: 1, playerWins: 0, aiWins: 0, isActive: true };
  scoreYouValue.textContent = '0';
  scoreAIValue.textContent = '0';
  resultText.textContent = 'Tournament Started!';
  resultText.className = 'result-text';
  resultDetail.textContent = 'Best of 5 - First to 3 wins';
  updateGameModeUI();
}

/**
 * End tournament mode
 */
function endTournament(): void {
  tournamentState.isActive = false;
  const playerWon = tournamentState.playerWins > tournamentState.aiWins;

  if (playerWon) {
    stats.tournamentWins++;
    resultText.textContent = '🏆 Tournament Champion!';
    resultText.className = 'result-text win';
    resultDetail.textContent = `You won ${tournamentState.playerWins}-${tournamentState.aiWins}!`;
    createParticleBurst(particleCanvas.width / 2, particleCanvas.height / 2, '#fbbf24');
  } else {
    stats.tournamentLosses++;
    resultText.textContent = '😢 Tournament Lost';
    resultText.className = 'result-text lose';
    resultDetail.textContent = `AI won ${tournamentState.aiWins}-${tournamentState.playerWins}`;
  }
  saveStats();
  updateGameModeUI();

  // Auto-restart after 3 seconds
  setTimeout(() => {
    if (currentMode === 'tournament') startTournament();
  }, 3000);
}

/**
 * Start speed run mode
 */
function startSpeedRun(): void {
  speedRunState = { timeLeft: 30, wins: 0, isActive: true, startTime: Date.now() };
  scoreYouValue.textContent = '0';
  scoreAIValue.textContent = 'AI';
  resultText.textContent = '⚡ Speed Run Started!';
  resultText.className = 'result-text';
  resultDetail.textContent = '30 seconds - Get as many wins as you can!';
  updateGameModeUI();

  // Countdown timer
  const timerInterval = setInterval(() => {
    if (!speedRunState.isActive) {
      clearInterval(timerInterval);
      return;
    }
    speedRunState.timeLeft--;
    speedrunTimer.textContent = `${speedRunState.timeLeft}s`;

    if (speedRunState.timeLeft <= 0) {
      clearInterval(timerInterval);
      endSpeedRun();
    }
  }, 1000);
}

/**
 * End speed run mode
 */
function endSpeedRun(): void {
  speedRunState.isActive = false;
  stats.speedRunBest = Math.max(stats.speedRunBest, speedRunState.wins);
  saveStats();

  resultText.textContent = '⏱️ Time\'s Up!';
  resultText.className = speedRunState.wins > 5 ? 'result-text win' : 'result-text';
  resultDetail.textContent = `You scored ${speedRunState.wins} wins! Best: ${stats.speedRunBest}`;
  updateGameModeUI();

  if (speedRunState.wins >= 10) {
    createParticleBurst(particleCanvas.width / 2, particleCanvas.height / 2, '#ef4444');
  }

  // Auto-restart after 3 seconds
  setTimeout(() => {
    if (currentMode === 'speedrun') startSpeedRun();
  }, 3000);
}

/**
 * Start AI vs AI mode
 */
function startAIVsAI(): void {
  aiVsAIState = { ai1Wins: 0, ai2Wins: 0, isActive: true, round: 0, intervalId: null };
  scoreYouValue.textContent = '0';
  scoreAIValue.textContent = '0';
  resultText.textContent = '🤖 AI vs AI Battle!';
  resultText.className = 'result-text';
  resultDetail.textContent = 'Watching two AIs compete...';
  updateGameModeUI();

  // Play rounds every 1.5 seconds
  aiVsAIState.intervalId = window.setInterval(() => {
    if (!aiVsAIState.isActive) {
      clearInterval(aiVsAIState.intervalId!);
      return;
    }

    aiVsAIState.round++;
    const ai1Choice = getAIChoice();
    const ai2Choice = getAIChoice();
    const result = determineWinner(ai1Choice, ai2Choice);

    const choiceEmoji: Record<GameChoice, string> = { rock: '✊', paper: '✋', scissors: '✌️' };

    if (result === 'win') {
      aiVsAIState.ai1Wins++;
      resultText.textContent = `Round ${aiVsAIState.round}: AI 1 Wins!`;
      resultDetail.textContent = `AI 1: ${choiceEmoji[ai1Choice]} beats AI 2: ${choiceEmoji[ai2Choice]}`;
    } else if (result === 'lose') {
      aiVsAIState.ai2Wins++;
      resultText.textContent = `Round ${aiVsAIState.round}: AI 2 Wins!`;
      resultDetail.textContent = `AI 2: ${choiceEmoji[ai2Choice]} beats AI 1: ${choiceEmoji[ai1Choice]}`;
    } else {
      resultText.textContent = `Round ${aiVsAIState.round}: Draw!`;
      resultDetail.textContent = `Both chose ${choiceEmoji[ai1Choice]}`;
    }

    updateGameModeUI();

    // End after 20 rounds
    if (aiVsAIState.round >= 20) {
      endAIVsAI();
    }
  }, 1500);
}

/**
 * End AI vs AI mode
 */
function endAIVsAI(): void {
  aiVsAIState.isActive = false;
  if (aiVsAIState.intervalId) {
    clearInterval(aiVsAIState.intervalId);
    aiVsAIState.intervalId = null;
  }

  const winner = aiVsAIState.ai1Wins > aiVsAIState.ai2Wins ? 'AI 1' : aiVsAIState.ai2Wins > aiVsAIState.ai1Wins ? 'AI 2' : 'Tie';
  resultText.textContent = `🏁 Battle Complete: ${winner} Wins!`;
  resultText.className = 'result-text';
  resultDetail.textContent = `Final Score: ${aiVsAIState.ai1Wins} - ${aiVsAIState.ai2Wins}`;

  // Restart after 5 seconds
  setTimeout(() => {
    if (currentMode === 'ai-vs-ai') startAIVsAI();
  }, 5000);
}

/**
 * Switch game mode
 */
function switchMode(mode: GameMode): void {
  currentMode = mode;

  // Reset classic scores
  if (mode === 'classic') {
    playerScore = 0;
    aiScore = 0;
    scoreYouValue.textContent = '0';
    scoreAIValue.textContent = '0';
    resultText.textContent = 'Classic Mode - Play at your own pace!';
    resultText.className = 'result-text';
    resultDetail.textContent = 'First to 5 wins, or play forever!';
  }

  // Clean up previous mode
  tournamentState.isActive = false;
  speedRunState.isActive = false;
  aiVsAIState.isActive = false;
  if (aiVsAIState.intervalId) {
    clearInterval(aiVsAIState.intervalId);
    aiVsAIState.intervalId = null;
  }

  // Start new mode
  if (mode === 'tournament') startTournament();
  else if (mode === 'speedrun') startSpeedRun();
  else if (mode === 'ai-vs-ai') startAIVsAI();

  updateGameModeUI();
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
  });
  tutorialProgress.textContent = `${currentTutorialStep + 1} / ${tutorialSteps.length}`;
  tutorialNext.textContent = currentTutorialStep === tutorialSteps.length - 1 ? 'Get Started!' : 'Next';
}

function nextTutorialStep(): void {
  if (currentTutorialStep < tutorialSteps.length - 1) {
    currentTutorialStep++;
    updateTutorialStep();
  } else {
    closeTutorial();
  }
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

    setStatus('ready', 'Model loaded - Show your hand!');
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
        particleCanvas.width = video.videoWidth;
        particleCanvas.height = video.videoHeight;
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
      const gesture = classifyGesture(hand);

      // Update UI with detection
      updateGestureUI(gesture, inferenceTime);
      updateKeypointDebug(hand);
      drawHandSkeleton(hand);

      // Handle game logic
      handleGameLogic(gesture);
    } else {
      // No hand detected
      updateGestureUI({ name: 'unknown', confidence: 0, keypoints: null }, inferenceTime);
      clearKeypointDebug();
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      handleGameLogic({ name: 'unknown', confidence: 0, keypoints: null });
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
 * Handle manual choice buttons (for testing without camera)
 */
choiceBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const choice = btn.dataset.gesture as GameChoice;
    if (!choice) return;

    // Only work in classic and tournament modes
    if (currentMode === 'classic' || currentMode === 'tournament') {
      const aiChoice = getAIChoice();
      const result = determineWinner(choice, aiChoice);
      updateGameUI(choice, aiChoice, result);
    } else if (currentMode === 'speedrun' && speedRunState.isActive) {
      const aiChoice = getAIChoice();
      const result = determineWinner(choice, aiChoice);
      updateGameUI(choice, aiChoice, result);
    }
  });
});

/**
 * Handle game mode buttons
 */
modeBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.mode as GameMode;
    if (mode) switchMode(mode);
  });
});

/**
 * Handle tutorial buttons
 */
tutorialNext.addEventListener('click', nextTutorialStep);
tutorialSkip.addEventListener('click', closeTutorial);

/**
 * Handle window resize
 */
window.addEventListener('resize', () => {
  if (video.videoWidth && video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    particleCanvas.width = video.videoWidth;
    particleCanvas.height = video.videoHeight;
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
    if (particleAnimationId) {
      cancelAnimationFrame(particleAnimationId);
      particleAnimationId = null;
    }
    if (aiVsAIState.intervalId) {
      clearInterval(aiVsAIState.intervalId);
      aiVsAIState.intervalId = null;
    }
  } else {
    if (!animationFrameId) {
      animationFrameId = requestAnimationFrame(runInference);
    }
    if (currentMode === 'ai-vs-ai' && aiVsAIState.isActive && !aiVsAIState.intervalId) {
      startAIVsAI();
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
  if (particleAnimationId) {
    cancelAnimationFrame(particleAnimationId);
  }
  if (aiVsAIState.intervalId) {
    clearInterval(aiVsAIState.intervalId);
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

  // Load saved stats
  loadStats();

  try {
    // Step 1: Initialize TensorFlow.js and load model
    await initializeTensorFlow();

    // Step 2: Initialize webcam
    setStatus('loading', 'Waiting for camera permission...');
    await initializeWebcam();
    setStatus('ready', 'Camera ready — show Rock, Paper, or Scissors.');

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