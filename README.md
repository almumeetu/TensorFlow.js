# 🧠 TensorFlow.js - Premium Beginner Learning Path

> **World-class, production-quality projects designed for absolute beginners to master TensorFlow.js through hands-on, real-world applications.**

---

## 🎯 Why This Learning Path?

| Feature | What You Get |
|---------|-------------|
| **Zero Prerequisites** | No ML background needed — just basic JavaScript |
| **Production Quality** | Clean code, error handling, TypeScript, modern tooling |
| **Real-World Applications** | Projects you can actually use and show off |
| **Step-by-Step Guides** | Every line explained, every concept demystified |
| **Progressive Complexity** | Each project builds on the last |
| **Modern Stack** | Vite, TypeScript, ESLint, Prettier, Vitest |

---

## 📚 Learning Path Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TENSORFLOW.JS MASTERY                        │
├─────────────┬─────────────┬─────────────┬─────────────┬─────────────┤
│  PROJECT 1  │  PROJECT 2  │  PROJECT 3  │  PROJECT 4  │  PROJECT 5  │
│  Hand       │  Teachable  │  Pose       │  Sentiment  │  Object     │
│  Gesture    │  Machine    │  Fitness    │  Analysis   │  Detection  │
│  Controller │  Classifier │  Tracker    │  Dashboard  │  Trainer    │
├─────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
│  🟢 Beginner │  🟢 Beginner │  🟡 Intermediate│  🟡 Intermediate│  🔴 Advanced│
│  ~2 hrs      │  ~3 hrs      │  ~3 hrs      │  ~4 hrs      │  ~5 hrs      │
└─────────────┴─────────────┴─────────────┴─────────────┴─────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- **Node.js 18+** — [Download here](https://nodejs.org/)
- **Git** — [Download here](https://git-scm.com/)
- **Code Editor** — VS Code recommended
- **Webcam** — Required for Projects 1, 2, 3, 5

### Setup All Projects
```bash
# Clone and enter the workspace
cd /Users/almumeetusaikat/Documents/Learn/TensorFlow.js

# Install dependencies for all projects
npm run install:all

# Start any project (e.g., Project 1)
npm run dev --workspace=projects/01-hand-gesture-controller
```

---

## 📖 Project Details

### 🎮 Project 1: Real-time Hand Gesture Game Controller
**Learn:** Tensor basics, model loading, webcam input, real-time inference
- Control a browser game using hand gestures (✊ Rock, ✋ Paper, ✌️ Scissors)
- Load pre-trained Handpose model from TensorFlow Hub
- Process video frames at 30 FPS with requestAnimationFrame
- **Key Concepts:** Tensors, Models, Inference, WebGL acceleration

### 🖼️ Project 2: Teachable Machine - Custom Image Classifier
**Learn:** Transfer learning, custom training, data collection, model export
- Train your own image classifier in the browser (no cloud!)
- Collect samples via webcam for 3+ custom classes
- Retrain MobileNet's last layer in seconds
- Export model for use in other projects
- **Key Concepts:** Transfer Learning, Feature Extraction, Training Loop, Model Serialization

### 🏃 Project 3: Real-time Pose Estimation Fitness Tracker
**Learn:** Pose estimation, keypoint analysis, angle calculation, rep counting
- Track squats, pushups, yoga poses with form feedback
- Use MoveNet Lightning for 30+ FPS pose detection
- Calculate joint angles, detect form errors, count reps
- Voice feedback and progress visualization
- **Key Concepts:** Pose Estimation, Geometry, State Machines, Audio API

### 💬 Project 4: Text Sentiment Analysis Dashboard
**Learn:** NLP, text preprocessing, tokenization, sequence models
- Real-time sentiment analysis of tweets, reviews, chat messages
- Load pre-trained BERT/Universal Sentence Encoder
- Visualize sentiment trends, keyword extraction, confidence scores
- Build a mini dashboard with Chart.js
- **Key Concepts:** NLP, Tokenization, Embeddings, Sequences, Visualization

### 🎯 Project 5: Object Detection with Custom Training
**Learn:** Object detection, bounding boxes, COCO format, custom training
- Detect custom objects (your coffee mug, plant, pet!) in real-time
- Annotate images with bounding boxes using built-in tool
- Fine-tune SSD MobileNet V2 on your dataset
- Export to TensorFlow.js Graph Model format
- **Key Concepts:** Object Detection, Bounding Boxes, IoU, NMS, Fine-tuning

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| **Build** | Vite 5, TypeScript 5 |
| **ML** | @tensorflow/tfjs 4.x, @tensorflow-models/* |
| **UI** | Vanilla JS (no framework overhead), Chart.js |
| **Quality** | ESLint, Prettier, Vitest, Husky |
| **Deploy** | GitHub Pages, Netlify, Vercel ready |

---

## 📁 Repository Structure

```
TensorFlow.js/
├── README.md                    # This file
├── package.json                 # Root workspace config
├── tsconfig.json                # TypeScript config
├── .eslintrc.json               # ESLint config
├── .prettierrc                  # Prettier config
├── vite.config.ts               # Vite config
├── projects/
│   ├── 01-hand-gesture-controller/
│   ├── 02-teachable-machine/
│   ├── 03-pose-fitness-tracker/
│   ├── 04-sentiment-dashboard/
│   └── 05-object-detection/
├── assets/
│   ├── models/                  # Pre-trained model references
│   └── media/                   # Demo images, videos
└── docs/
    ├── concepts/                # Deep-dive concept guides
    ├── troubleshooting/         # Common issues & fixes
    └── api-reference/           # TensorFlow.js API cheatsheets
```

---

## 🎓 Learning Resources

### Official Documentation
- [TensorFlow.js Guide](https://www.tensorflow.org/js/guide)
- [TensorFlow.js API Reference](https://tfjs.readthedocs.io/)
- [Pre-trained Models](https://github.com/tensorflow/tfjs-models)

### Concept Guides (in `/docs/concepts/`)
- `tensors-fundamentals.md` — Understanding tensors, shapes, operations
- `models-loading.md` — Loading, saving, converting models
- `transfer-learning.md` — Custom training in the browser
- `webgl-performance.md` — GPU acceleration deep dive
- `deployment.md` — Production deployment strategies

---

## 🤝 Contributing

This is a learning repository — but improvements welcome!
1. Fork the repo
2. Create a feature branch
3. Add tests for new functionality
4. Submit a PR with clear description

---

## 📄 License

MIT License — Use freely for learning, teaching, and building!

---

## 🙏 Acknowledgments

- **TensorFlow.js Team** — For making ML in the browser possible
- **Google Creative Lab** — For Teachable Machine inspiration
- **TensorFlow Hub** — For pre-trained models
- **Open Source Community** — For countless examples and tutorials

---

> **Ready to start?** → [Project 1: Hand Gesture Controller](./projects/01-hand-gesture-controller/README.md)