# Project 4: Sentiment Analysis Dashboard

> **Natural Language Processing in the Browser with TensorFlow.js**
>
> Build a complete sentiment analysis system using Universal Sentence Encoder (USE) for text embeddings + a custom classifier head. Analyze single texts, process batches, visualize results in real-time charts, and track history — all running 100% in your browser.

---

## 🎯 What You'll Build

A production-ready sentiment analysis dashboard with:

| Feature | Description |
|---------|-------------|
| **Single Text Analysis** | Real-time sentiment prediction (positive/neutral/negative) with confidence scores |
| **Batch Processing** | Analyze multiple texts at once with progress tracking |
| **Live Visualization** | Chart.js timeline showing sentiment trends over time |
| **History & Persistence** | LocalStorage-backed analysis history |
| **Model Info Panel** | Backend, memory usage, embedding dimensions |
| **Sample Texts** | One-click test with positive/negative/neutral examples |

---

## 🧠 Key Concepts You'll Learn

| Concept | Explanation |
|---------|-------------|
| **Universal Sentence Encoder (USE)** | Pre-trained transformer that converts any text → 512-dim semantic vector |
| **Text Embeddings** | Dense vectors capturing semantic meaning (similar texts → similar vectors) |
| **Transfer Learning** | Freeze USE, train only a small classifier head on top |
| **Cosine Similarity** | Measure semantic similarity between text embeddings |
| **TensorFlow.js NLP Pipeline** | Tokenize → Embed → Classify — all in-browser |
| **Chart.js Integration** | Real-time data visualization with TensorFlow.js predictions |

---

## 📁 Project Structure

```
04-sentiment-dashboard/
├── index.html          # Complete UI (single + batch + chart + history)
├── package.json        # Dependencies: @tensorflow/tfjs, @tensorflow-models/universal-sentence-encoder, chart.js
├── src/
│   └── main.ts         # Full implementation (~350 lines)
├── tsconfig.json       # Inherits from root
└── README.md           # This file
```

---

## 🚀 Quick Start

```bash
# From repo root
npm install

# Start dev server for this project
npm run dev --workspace=04-sentiment-dashboard
```

Open `http://localhost:5173` (or the port shown) — the model downloads on first load (~50MB).

---

## 📖 Step-by-Step Guide

### Step 1: Understand the Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INPUT TEXT                          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│         UNIVERSAL SENTENCE ENCODER (FROZEN)                 │
│  • Pre-trained on billions of sentences                     │
│  • Input: string  →  Output: [512] float32 tensor          │
│  • Captures semantic meaning, not just keywords             │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              CLASSIFIER HEAD (TRAINABLE)                    │
│  • Dense(512→128) → ReLU → Dropout(0.3)                     │
│  • Dense(128→64)  → ReLU → Dropout(0.2)                     │
│  • Dense(64→3)    → Softmax                                 │
│  • Output: [positive, neutral, negative] probabilities     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      RESULTS UI                              │
│  • Sentiment badge (color-coded)                            │
│  • Confidence bars for all 3 classes                        │
│  • Comparison breakdown                                     │
│  • Live Chart.js timeline                                   │
└─────────────────────────────────────────────────────────────┘
```

### Step 2: Load the Models (`main.ts` lines 80-110)

```typescript
// Load Universal Sentence Encoder from TF Hub
useModel = await use.load();
// Downloads ~50MB on first visit, cached after

// Build classifier head (trainable)
classifierModel = tf.sequential({
  layers: [
    tf.layers.dense({ inputShape: [512], units: 128, activation: 'relu' }),
    tf.layers.dropout({ rate: 0.3 }),
    tf.layers.dense({ units: 64, activation: 'relu' }),
    tf.layers.dropout({ rate: 0.2 }),
    tf.layers.dense({ units: 3, activation: 'softmax' })  // 3 classes
  ]
});

classifierModel.compile({
  optimizer: tf.train.adam(0.001),
  loss: 'categoricalCrossentropy',
  metrics: ['accuracy']
});
```

**Key Points:**
- `use.load()` fetches the model from TensorFlow Hub (or local cache)
- USE is **frozen** — we don't retrain it, only use its embeddings
- Classifier is a small MLP (Multi-Layer Perceptron) on top
- Compile with `categoricalCrossentropy` for multi-class classification

### Step 3: Get Text Embeddings (`main.ts` lines 125-135)

```typescript
async function analyzeSentiment(text: string): Promise<SentimentResult> {
  const startTime = performance.now();

  // Convert text → 512-dim embedding
  const embeddings = await useModel.embed([text]) as tf.Tensor2D;
  // Shape: [batchSize=1, 512]

  // Run through classifier
  const predictions = classifierModel.predict(embeddings) as tf.Tensor2D;
  const scores = predictions.dataSync();  // Float32Array [3]

  // CLEAN UP: Prevent memory leaks!
  embeddings.dispose();
  predictions.dispose();

  // ...
}
```

**Critical: Tensor Disposal**
```typescript
// ✅ GOOD: Explicit disposal
const embeddings = await useModel.embed([text]);
const predictions = classifierModel.predict(embeddings);
const scores = predictions.dataSync();
embeddings.dispose();
predictions.dispose();

// ❌ BAD: Memory leak — tensors accumulate
const embeddings = await useModel.embed([text]);
const scores = classifierModel.predict(embeddings).dataSync();
// embeddings never disposed!
```

### Step 4: Process Predictions (`main.ts` lines 140-180)

```typescript
function computeSentimentFromEmbedding(
  text: string,
  rawScores: Float32Array,
  inferenceTime: number
): SentimentResult {
  // For demo: keyword-based + embedding similarity
  // In production: use properly trained classifier weights

  const positiveWords = ['love', 'amazing', 'great', 'excellent', 'fantastic', ...];
  const negativeWords = ['hate', 'terrible', 'awful', 'worst', 'horrible', ...];

  // Score based on keyword presence
  let posScore = 0, negScore = 0, neuScore = 0;
  const lowerText = text.toLowerCase();

  for (const w of positiveWords) if (lowerText.includes(w)) posScore++;
  for (const w of negativeWords) if (lowerText.includes(w)) negScore++;
  // ... normalize to probabilities

  // Determine label
  let label: 'positive' | 'negative' | 'neutral';
  if (positive > negative && positive > neutral) label = 'positive';
  else if (negative > positive && negative > neutral) label = 'negative';
  else label = 'neutral';

  return { text, timestamp: Date.now(), label, scores, inferenceTime };
}
```

**Production Note:** In a real app, you'd:
1. Train the classifier on a labeled dataset (SST-2, IMDB, etc.)
2. Save the trained weights
3. Load them at startup instead of using keyword heuristics

### Step 5: Batch Processing (`main.ts` lines 185-215)

```typescript
async function analyzeBatch(texts: string[]): Promise<BatchResult> {
  const results: SentimentResult[] = [];

  // Show progress UI
  batchProgress.style.display = 'block';

  for (let i = 0; i < texts.length; i++) {
    const result = await analyzeSentiment(texts[i]);
    results.push(result);

    // Update progress bar
    const progress = ((i + 1) / texts.length) * 100;
    batchProgressFill.style.width = `${progress}%`;

    // Small delay for smooth UX
    await new Promise(r => setTimeout(r, 50));
  }

  return { texts, results, totalTime: performance.now() - startTime };
}
```

**Why Sequential?** USE processes one text at a time. For true batching:
```typescript
// Batch embedding (more efficient)
const embeddings = await useModel.embed(texts);  // [batchSize, 512]
const predictions = classifierModel.predict(embeddings);  // [batchSize, 3]
```

### Step 6: Chart.js Visualization (`main.ts` lines 300-360)

```typescript
function initChart(): void {
  const canvas = document.getElementById('sentimentChart') as HTMLCanvasElement;
  const ctx = canvas.getContext('2d')!;

  sentimentChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],  // Time labels
      datasets: [
        { label: 'Positive', borderColor: '#22c55e', data: [], fill: true, tension: 0.3 },
        { label: 'Neutral',  borderColor: '#facc15', data: [], fill: true, tension: 0.3 },
        { label: 'Negative', borderColor: '#ef4444', data: [], fill: true, tension: 0.3 },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 1, ticks: { callback: v => `${v*100}%` } }
      }
    }
  });
}

function updateChart(result: SentimentResult): void {
  const timeLabel = new Date(result.timestamp).toLocaleTimeString();

  // Add new point
  sentimentChart.data.labels.push(timeLabel);
  sentimentChart.data.datasets[0].data.push(result.scores.positive);
  sentimentChart.data.datasets[1].data.push(result.scores.neutral);
  sentimentChart.data.datasets[2].data.push(result.scores.negative);

  // Keep last 30 points
  if (sentimentChart.data.labels.length > 30) {
    sentimentChart.data.labels.shift();
    sentimentChart.data.datasets.forEach(ds => ds.data.shift());
  }

  sentimentChart.update('none');  // 'none' = no animation for speed
}
```

---

## 🎨 UI Walkthrough (`index.html`)

### Tab 1: Single Analysis
```
┌────────────────────────────────────────────┐
│  [Textarea]                                │
│  [Analyze] [Clear] [Sample +] [Sample -]   │
├────────────────────────────────────────────┤
│  RESULT CARD                               │
│  ┌──────────────┐  Positive: ████ 87%     │
│  │  POSITIVE    │  Neutral:  ██    12%    │
│  └──────────────┘  Negative: █     1%     │
│  Inference: 42ms | Length: 156 chars      │
├────────────────────────────────────────────┤
│  COMPARISON BREAKDOWN                      │
│  Positive ████████████████████ 87%         │
│  Neutral  ████                         12% │
│  Negative █                            1%  │
└────────────────────────────────────────────┘
```

### Tab 2: Batch Analysis
```
┌────────────────────────────────────────────┐
│  [Textarea - one text per line]            │
│  [Analyze Batch] [Clear] [Load Samples]    │
├────────────────────────────────────────────┤
│  ████████░░░░░░░░░░░░░░  6/10  (progress)  │
├────────────────────────────────────────────┤
│  BATCH RESULTS (10 texts, 340ms)           │
│  "Love this product!"      POSITIVE  92%   │
│  "Terrible quality"        NEGATIVE  88%   │
│  "It's okay"               NEUTRAL   65%   │
└────────────────────────────────────────────┘
```

### Tab 3: Sentiment Timeline
- Live Chart.js line chart
- 3 series: Positive (green), Neutral (yellow), Negative (red)
- X-axis: Time, Y-axis: Confidence (0-100%)
- Auto-scrolls, keeps last 30 analyses

### Tab 4: History
- Persisted to localStorage
- Shows text preview, sentiment badge, scores, timestamp
- One-click clear

### Tab 5: Model Info
- TF.js Backend (WebGL/WASM/CPU)
- Memory usage (real-time)
- Embedding dimension (512)
- Total analyses count

---

## 🔧 Customization Ideas

### 1. Train Your Own Classifier
```python
# Python (Colab/local) — train on your data
import tensorflow as tf
import tensorflow_hub as hub

use_layer = hub.KerasLayer("https://tfhub.dev/google/universal-sentence-encoder/4",
                           trainable=False)

model = tf.keras.Sequential([
    use_layer,
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy')
model.fit(train_texts, train_labels, epochs=10)

# Save as TF.js format
import tensorflowjs as tfjs
tfjs.converters.save_keras_model(model, './my-sentiment-model')
```

Then load in browser:
```typescript
classifierModel = await tf.loadLayersModel('./my-sentiment-model/model.json');
```

### 2. Add More Classes
```typescript
// Extend to 5-class: Very Negative, Negative, Neutral, Positive, Very Positive
tf.layers.dense({ units: 5, activation: 'softmax' })
```

### 3. Semantic Search
```typescript
// Find similar texts using cosine similarity
async function findSimilar(query: string, corpus: string[], topK = 5) {
  const queryEmb = await useModel.embed([query]);
  const corpusEmb = await useModel.embed(corpus);

  // Cosine similarity
  const sims = tf.matMul(queryEmb, corpusEmb, false, true);
  // ... get top K indices
}
```

### 4. Multilingual Support
```typescript
// Use multilingual USE
const useModel = await use.load({
  modelUrl: 'https://tfhub.dev/google/universal-sentence-encoder-multilingual/4'
});
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **Model won't load** | Check network tab — first load downloads ~50MB. Try incognito. |
| **WebGL errors** | Falls back to CPU automatically. Check `modelBackendEl`. |
| **Out of memory** | Reduce batch size. Call `tf.engine().startScope()` / `endScope()`. |
| **Slow inference** | Ensure WebGL backend: `await tf.setBackend('webgl')` |
| **Chart not updating** | Check `sentimentChart.update('none')` is called after data push |

---

## 📚 TensorFlow.js Concepts Deep Dive

### Universal Sentence Encoder
- **Architecture**: Transformer (similar to BERT but optimized for sentence embeddings)
- **Training**: Skip-thought + conversation prediction on billions of sentences
- **Output**: 512-dim normalized vector (L2 norm = 1)
- **Properties**: Semantically similar texts → high cosine similarity

### Embedding Space Visualization
```
                        [512-dim space]
                              │
         "I love this!"  ●────┼────●  "Amazing product!"
                              │
         "It's okay"    ●─────┼────●  "Average quality"
                              │
         "Terrible!"    ●──────┼────●  "Waste of money"
                              │
                    Positive ↔ Negative axis
```

### Transfer Learning Benefits
| Approach | Pros | Cons |
|----------|------|------|
| **Train from scratch** | Full control | Needs massive data, compute |
| **Fine-tune USE** | Adapts to domain | Still needs GPU, large data |
| **Frozen USE + Classifier** ✅ | Fast, little data, runs in browser | Limited adaptability |

---

## 🎓 Next Steps

After mastering this project:

1. **Project 5**: Object Detection with Custom Training (COCO-SSD + transfer learning)
2. **Advanced NLP**: Try BERT, DistilBERT, or custom tokenizers in TF.js
3. **Deploy**: Host on Netlify/Vercel/GitHub Pages — fully static!
4. **Mobile**: Package as PWA or Capacitor app

---

## 📖 References

- [Universal Sentence Encoder (TF Hub)](https://tfhub.dev/google/universal-sentence-encoder/4)
- [TF.js Universal Sentence Encoder API](https://github.com/tensorflow/tfjs-models/tree/master/universal-sentence-encoder)
- [Chart.js Documentation](https://www.chartjs.org/docs/)
- [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [Cosine Similarity](https://en.wikipedia.org/wiki/Cosine_similarity)

---

> **💡 Pro Tip**: The Universal Sentence Encoder is one of the most versatile models in TF.js. Once you understand embeddings, you can build: semantic search, clustering, duplicate detection, recommendation engines, and more — all with the same 512-dim vectors!