# 🎮 Project 1: Real-time Hand Gesture Game Controller

> **Build a Rock-Paper-Scissors game controlled entirely by your hand gestures — no keyboard, no mouse, just your webcam and TensorFlow.js!**

---

## 🎯 What You'll Build

A fully functional browser game where you play Rock-Paper-Scissors against an AI by showing hand gestures to your webcam. The game runs entirely in your browser — no server, no cloud, complete privacy.

| Feature | Implementation |
|---------|---------------|
| **Hand Detection** | MediaPipe Handpose (21 3D keypoints) |
| **Gesture Classification** | Rule-based finger extension analysis |
| **Game Logic** | Classic RPS with score tracking |
| **Performance** | 30+ FPS on modern devices |
| **Privacy** | 100% client-side, no data leaves browser |

---

## 📚 What You'll Learn

| Concept | Description | File Location |
|---------|-------------|---------------|
| **Tensors** | Multi-dimensional arrays — the core data structure | `src/main.ts:15-25` |
| **Model Loading** | Fetching pre-trained models from TF Hub | `src/main.ts:100-130` |
| **Webcam Input** | `getUserMedia` API for video capture | `src/main.ts:135-160` |
| **Inference Loop** | `requestAnimationFrame` + `model.estimateHands()` | `src/main.ts:165-210` |
| **Memory Management** | `tf.tidy()`, `.dispose()`, variable cleanup | `src/main.ts:125, 290` |
| **WebGL Backend** | GPU-accelerated computation | `src/main.ts:105` |

---

## 🛠️ Prerequisites

- **Node.js 18+** — [Download](https://nodejs.org/)
- **Modern Browser** — Chrome 80+, Firefox 75+, Safari 14+, Edge 80+
- **Webcam** — Required for hand detection
- **HTTPS or localhost** — Browser requires secure context for camera access

---

## 🚀 Quick Start

```bash
# Navigate to project
cd /Users/almumeetusaikat/Documents/Learn/TensorFlow.js/projects/01-hand-gesture-controller

# Install dependencies
npm install

# Start development server
npm run dev
```

Open `http://localhost:5173` (or the port shown in terminal) and **allow camera permissions**.

---

## 📖 Step-by-Step Guide

### Step 1: Project Setup & Dependencies

**File:** `package.json`

```json
{
  "dependencies": {
    "@tensorflow/tfjs": "^4.15.0",        // Core TensorFlow.js library
    "@tensorflow-models/handpose": "^0.1.0"  // Pre-trained hand detection model
  }
}
```

**Key Packages Explained:**

| Package | Purpose | Size |
|---------|---------|------|
| `@tensorflow/tfjs` | Core math, GPU ops, model runtime | ~2MB |
| `@tensorflow-models/handpose` | Hand detection model wrapper | ~3MB (cached) |

**Why these versions?** TensorFlow.js 4.x uses modern ES modules, smaller bundle size, and better TypeScript support.

---

### Step 2: HTML Structure & Styling

**File:** `index.html`

The HTML provides:
- **Video element** — Receives webcam stream
- **Canvas overlay** — Draws hand skeleton (optional visualization)
- **UI Panels** — Game score, gesture display, debug info
- **Semantic markup** — Accessible, screen-reader friendly

**Key HTML Patterns for ML Apps:**

```html
<!-- Video must be muted + playsinline for mobile -->
<video id="video" playsinline muted></video>

<!-- Canvas for drawing keypoints -->
<canvas id="canvas"></canvas>

<!-- ARIA live regions for dynamic updates -->
<div id="statusText" aria-live="polite"></div>
<div id="resultText" aria-live="polite"></div>
```

---

### Step 3: Initialize TensorFlow.js

**File:** `src/main.ts` — Lines 95-135

```typescript
async function initializeTensorFlow(): Promise<void> {
  // 1. Choose computation backend
  // 'webgl' = GPU acceleration (fastest)
  // 'wasm' = WebAssembly (good fallback)
  // 'cpu' = JavaScript (slowest, most compatible)
  await tf.setBackend('webgl');
  await tf.ready();  // Wait for backend initialization

  // 2. Load pre-trained model from TensorFlow Hub
  model = await handpose.load({
    maxContinuousChecks: 10,      // Re-detect palm every N frames
    detectionConfidence: 0.7,     // Minimum palm detection score
    iouThreshold: 0.3,            // Non-max suppression threshold
    scoreThreshold: 0.75,         // Minimum keypoint score
  });
}
```

#### 🔑 Key Concept: Backends

| Backend | Speed | Memory | Compatibility |
|---------|-------|--------|---------------|
| **WebGL** | ⚡⚡⚡ Fastest | Medium | All modern browsers |
| **WASM** | ⚡⚡ Fast | Low | All browsers |
| **CPU** | ⚡ Slow | Low | Universal |

**Pro Tip:** Always call `tf.ready()` after `setBackend()` — it compiles shaders and allocates memory.

#### 🔑 Key Concept: Model Loading

```typescript
// What happens during handpose.load():
// 1. Downloads model.json (architecture) from TF Hub
// 2. Downloads weight shards (~3MB total)
// 3. Stores in IndexedDB cache (subsequent loads are instant)
// 4. Creates TF.js graph model in memory
// 5. Warms up with dummy inference (compiles WebGL shaders)
```

---

### Step 4: Access Webcam

**File:** `src/main.ts` — Lines 138-165

```typescript
async function initializeWebcam(): Promise<void> {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: 'user',        // Front camera
      width: { ideal: 640 },     // Balance quality/speed
      height: { ideal: 480 },
      frameRate: { ideal: 30 },  // Target 30 FPS
    },
    audio: false,                // We don't need audio
  });

  video.srcObject = stream;

  // Wait for video metadata to load
  await new Promise<void>((resolve) => {
    video.onloadeddata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      resolve();
    };
  });

  await video.play();  // Required before reading frames
}
```

#### 🔑 Key Concept: Media Constraints

```typescript
// Constraint options explained:
{
  facingMode: 'user' | 'environment',  // Front vs back camera
  width: { ideal: 640, min: 320, max: 1280 },
  height: { ideal: 480, min: 240, max: 720 },
  frameRate: { ideal: 30, max: 60 },
  deviceId: { exact: 'specific-device-id' }  // For multiple cameras
}
```

**Why 640×480 @ 30fps?**
- Handpose model expects ~256×256 input internally
- 640×480 provides enough detail for hand detection
- Higher resolution = slower inference, more memory
- 30 FPS matches typical webcam capability

---

### Step 5: The Inference Loop

**File:** `src/main.ts` — Lines 168-215

```typescript
async function runInference(): Promise<void> {
  // 1. Check readiness
  if (!model || video.readyState !== video.HAVE_ENOUGH_DATA) {
    animationFrameId = requestAnimationFrame(runInference);
    return;
  }

  const startTime = performance.now();

  // 2. RUN INFERENCE - The magic happens here!
  const predictions = await model.estimateHands(video, {
    flipHorizontal: true,  // Mirror for front camera
  });

  const inferenceTime = performance.now() - startTime;

  // 3. Process results
  if (predictions.length > 0) {
    const hand = predictions[0];
    const gesture = classifyGesture(hand);
    updateGestureUI(gesture, inferenceTime);
    handleGameLogic(gesture);
  }

  // 4. Schedule next frame
  animationFrameId = requestAnimationFrame(runInference);
}
```

#### 🔑 Key Concept: `estimateHands()` Pipeline

```
Video Frame (HTMLVideoElement)
         │
         ▼
┌─────────────────────────────────────┐
│  1. Preprocessing (WebGL)           │
│     - Resize to 256×256             │
│     - Normalize to [-1, 1]          │
│     - Convert to tensor [1,256,256,3]│
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  2. Palm Detection Model            │
│     - Outputs: palm bounding boxes  │
│     - Fast, coarse detection        │
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  3. Hand Landmark Model             │
│     - Input: cropped hand regions   │
│     - Outputs: 21 3D keypoints      │
│     - High precision                │
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  4. Post-processing                 │
│     - Map keypoints to original     │
│       image coordinates             │
│     - Filter by confidence          │
└─────────────────────────────────────┘
         │
         ▼
    HandKeypoints[]  ← Returned to you!
```

---

### Step 6: Gesture Classification

**File:** `src/main.ts` — Lines 55-93

We use a **rule-based classifier** based on finger extension:

```typescript
function isFingerExtended(keypoints: HandKeypoints, fingerName: string): boolean {
  const finger = keypoints.annotations[fingerName];
  const tip = finger[3];           // Fingertip
  const mcp = finger[0];           // Knuckle (metacarpophalangeal)
  const palmBase = keypoints.annotations.palmBase[0];

  // Compare distances: tip-to-palm vs mcp-to-palm
  const tipToPalm = distance3D(tip, palmBase);
  const mcpToPalm = distance3D(mcp, palmBase);

  return tipToPalm > mcpToPalm * 1.3;  // 30% further = extended
}

function classifyGesture(keypoints: HandKeypoints): GestureResult {
  const fingers = {
    thumb: isFingerExtended(keypoints, 'thumb'),
    index: isFingerExtended(keypoints, 'indexFinger'),
    middle: isFingerExtended(keypoints, 'middleFinger'),
    ring: isFingerExtended(keypoints, 'ringFinger'),
    pinky: isFingerExtended(keypoints, 'pinky'),
  };

  const extendedCount = Object.values(fingers).filter(Boolean).length;

  // Rock: Fist (0 extended)
  if (extendedCount === 0) return { name: 'rock', confidence: 0.9, keypoints };

  // Paper: Open hand (4+ extended)
  if (extendedCount >= 4) return { name: 'paper', confidence: 0.85, keypoints };

  // Scissors: Index + middle only
  if (fingers.index && fingers.middle && !fingers.ring && !fingers.pinky) {
    return { name: 'scissors', confidence: 0.88, keypoints };
  }

  return { name: 'unknown', confidence: 0.3, keypoints };
}
```

#### 🔑 Key Concept: MediaPipe Hand Landmarks

```
Hand has 21 keypoints (x, y, z normalized 0-1):

  0: Wrist
  1-4:  Thumb (CMC, MCP, IP, TIP)
  5-8:  Index (MCP, PIP, DIP, TIP)
  9-12: Middle (MCP, PIP, DIP, TIP)
  13-16: Ring  (MCP, PIP, DIP, TIP)
  17-20: Pinky  (MCP, PIP, DIP, TIP)

Annotations group these by finger:
- thumb: [1, 2, 3, 4]
- indexFinger: [5, 6, 7, 8]
- middleFinger: [9, 10, 11, 12]
- ringFinger: [13, 14, 15, 16]
- pinky: [17, 18, 19, 20]
- palmBase: [0, 5, 9, 13, 17]  (palm reference points)
```

**Z-coordinate:** Depth relative to camera (negative = closer)

---

### Step 7: Memory Management (CRITICAL!)

**File:** `src/main.ts` — Lines 125, 290

```typescript
// ❌ BAD: Creates tensor, never disposes → MEMORY LEAK
const tensor = tf.zeros([1, 256, 256, 3]);
await model.estimateHands(tensor);
// tensor sits in GPU memory forever!

// ✅ GOOD: Manual disposal
const tensor = tf.zeros([1, 256, 256, 3]);
await model.estimateHands(tensor);
tensor.dispose();  // Free GPU memory immediately

// ✅ BETTER: tf.tidy() auto-disposes intermediate tensors
const result = tf.tidy(() => {
  const tensor = tf.zeros([1, 256, 256, 3]);
  return model.estimateHands(tensor);  // tensor auto-disposed
});

// ✅ BEST: Let the model handle input conversion
// model.estimateHands(videoElement) handles tensor creation/disposal internally
const predictions = await model.estimateHands(video);
```

#### 🔑 Key Concept: Tensor Lifecycle

```
┌─────────────────────────────────────────────────────────────┐
│                    TENSOR LIFECYCLE                         │
├─────────────────────────────────────────────────────────────┤
│  1. CREATION                                                │
│     tf.tensor(), tf.zeros(), model.predict()               │
│     → Allocates GPU memory (WebGL texture)                 │
│                                                             │
│  2. COMPUTATION                                             │
│     Runs on GPU via WebGL shaders                          │
│                                                             │
│  3. DISPOSAL (YOUR RESPONSIBILITY!)                        │
│     tensor.dispose()                                        │
│     tf.tidy(() => { ... })  ← Auto-disposes intermediates  │
│     tf.disposeVariables()  ← Cleanup on page unload        │
│                                                             │
│  ⚠️  FORGETTING TO DISPOSE = GPU MEMORY LEAK               │
│     → Page slows down, crashes, "Out of memory" errors     │
└─────────────────────────────────────────────────────────────┘
```

**Memory Monitoring:**
```typescript
// Check memory usage anytime
console.log(tf.memory());
// { numTensors: 42, numBytes: 2_345_678, numBytesInGPU: 1_234_567 }
```

---

### Step 8: Drawing Hand Skeleton (Optional)

**File:** `src/main.ts` — Lines 255-295

```typescript
function drawHandSkeleton(keypoints: HandKeypoints): void {
  const landmarks = keypoints.landmarks;

  // MediaPipe hand connection topology
  const connections = [
    [0,1],[1,2],[2,3],[3,4],      // Thumb
    [0,5],[5,6],[6,7],[7,8],      // Index
    [0,9],[9,10],[10,11],[11,12], // Middle
    [0,13],[13,14],[14,15],[15,16], // Ring
    [0,17],[17,18],[18,19],[19,20], // Pinky
    [5,9],[9,13],[13,17],         // Palm
  ];

  ctx.strokeStyle = 'rgba(34, 211, 238, 0.8)';
  ctx.lineWidth = 2;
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
}
```

---

## 🎓 Deep Dive: Understanding Tensors

### What is a Tensor?

> **A tensor is a multi-dimensional array of numbers.** That's it.

| Rank | Name | Shape Example | Visual |
|------|------|---------------|--------|
| 0 | Scalar | `[]` | `3.14` |
| 1 | Vector | `[3]` | `[1, 2, 3]` |
| 2 | Matrix | `[2, 3]` | `[[1,2,3], [4,5,6]]` |
| 3 | 3D Tensor | `[2, 3, 4]` | 2 matrices of 3×4 |
| 4 | 4D Tensor | `[1, 256, 256, 3]` | Batch of RGB images |

### In Our Project:

```typescript
// Video frame → Tensor conversion (internal)
const videoTensor = tf.browser.fromPixels(video)
// Shape: [480, 640, 3]  (H, W, C)

// Model expects: [1, 256, 256, 3]  (Batch, H, W, C)
// So internally it resizes and adds batch dimension
```

### Tensor Operations You'll Use:

```typescript
// Creation
tf.zeros([2, 3])        // [[0,0,0], [0,0,0]]
tf.ones([2, 3])         // [[1,1,1], [1,1,1]]
tf.tensor([1,2,3,4], [2,2])  // [[1,2], [3,4]]

// Math
tensor.add(other)       // Element-wise addition
tensor.mul(scalar)      // Multiply by scalar
tensor.matMul(other)    // Matrix multiplication

// Transformation
tensor.reshape([3, 2])  // Change shape (same data)
tensor.transpose()      // Swap axes
tensor.slice([0,0], [1,2])  // Extract sub-tensor

// Conversion
tensor.data()           // Promise<TypedArray> - download to CPU
tensor.array()          // Promise<number[][]> - nested arrays
```

---

## 🐛 Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| **"TFJS backend not found"** | WebGL context lost | Refresh page; check `tf.getBackend()` |
| **Camera permission denied** | Browser settings | Allow camera in address bar → reload |
| **Model loads slowly first time** | Downloading 3MB weights | Normal! Cached afterward |
| **Low FPS (< 15)** | GPU/CPU bottleneck | Reduce video resolution; close other tabs |
| **Memory grows over time** | Tensor leak | Check `tf.memory()`; add `.dispose()` |
| **Hand not detected** | Lighting/background | Good lighting; plain background; hand 30-50cm from camera |
| **Mirrored incorrectly** | Front camera | `flipHorizontal: true` in `estimateHands()` |

---

## 🎯 Exercises to Extend

1. **Add more gestures** — Thumbs up, peace sign, OK sign
2. **Two-hand detection** — Track both hands simultaneously
3. **Gesture confidence threshold** — Only act on >80% confidence
4. **Smooth predictions** — Average last N frames for stability
5. **Export model** — Save custom gestures as transfer learning model
6. **Add sound effects** — Web Audio API for win/lose sounds
7. **Multiplayer** — WebRTC for remote play

---

## 📚 Further Reading

- [TensorFlow.js Core Concepts](https://www.tensorflow.org/js/guide/core_concepts)
- [Handpose Model Card](https://github.com/tensorflow/tfjs-models/tree/master/handpose)
- [MediaPipe Hands Paper](https://arxiv.org/abs/2006.10214)
- [WebGL Fundamentals](https://webglfundamentals.org/)
- [tf.memory() API](https://js.tensorflow.org/api/latest/#memory)

---

## ✅ Project 1 Complete!

**You've learned:**
- ✅ Setting up TensorFlow.js project
- ✅ Loading pre-trained models
- ✅ Webcam video capture
- ✅ Real-time inference loop
- ✅ Hand keypoint interpretation
- ✅ Tensor memory management
- ✅ Building interactive ML apps

---

> **Next:** [Project 2: Teachable Machine — Train Your Own Classifier](../02-teachable-machine/README.md)
>
> Learn **transfer learning** — retrain a model in the browser to recognize YOUR custom objects!