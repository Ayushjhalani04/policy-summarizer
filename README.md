# PolicyLens — NLP Policy Summarizer

> Intelligent two-stage NLP pipeline for government policy document summarization.
> Uses **BART-Large-CNN** (extractive) + **PEGASUS-XSum** (abstractive) with
> **ROUGE / BLEU / BERTScore** evaluation.

---

## Project Structure

```
policy_summarizer/
├── backend/
│   ├── app.py               ← Flask REST API
│   └── requirements.txt     ← Python dependencies
├── frontend/
│   └── index.html           ← Single-page web UI (no build step)
├── colab_notebook.py        ← Full standalone Colab notebook
└── README.md
```

---

## Quick Start — Option A: Google Colab (recommended, no GPU needed)

1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Copy the contents of `colab_notebook.py` into cells (one per `# ── CELL N ──` block).
3. Run all cells top-to-bottom.
4. Upload your PDF when prompted in Cell 2.
5. Outputs (`policy_final_summary.txt`, `policy_results.json`, `evaluation_results.png`) are downloaded automatically.

---

## Quick Start — Option B: Local Flask + Web UI

### 1. Backend setup

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the API server
python app.py
# → Server starts at http://localhost:5000
```

### 2. Frontend

Open `frontend/index.html` in any modern browser (Chrome, Firefox, Edge).
No build step required.

> **Note:** Browsers block localhost API calls from `file://` paths in some configurations.
> If you see CORS errors, serve the frontend with a simple HTTP server:
>
> ```bash
> cd frontend
> python3 -m http.server 8080
> # → Open http://localhost:8080
> ```

### 3. Use the app

1. Drop your PDF policy document into the upload zone.
2. Optionally paste a reference summary to get ROUGE / BLEU / BERTScore.
3. Click **Run Summarization**.
4. View the final summary, compression ring, score bars, and processing logs.

---

## API Reference

| Method | Endpoint          | Description                          |
|--------|-------------------|--------------------------------------|
| GET    | `/health`         | Health check                         |
| POST   | `/api/summarize`  | Upload PDF, get summary + scores     |
| POST   | `/api/evaluate`   | Evaluate hypothesis against reference |

### `POST /api/summarize`

**Form data:**

| Field       | Type   | Required | Description                           |
|-------------|--------|----------|---------------------------------------|
| `file`      | PDF    | Yes      | Policy document to summarize          |
| `reference` | string | No       | Reference summary text for evaluation |

**Response:**

```json
{
  "success": true,
  "original_length": 64775,
  "summary_length": 2580,
  "compression_ratio": 3.98,
  "num_chunks": 12,
  "summaries_generated": 11,
  "combined_summary": "...",
  "final_summary": "...",
  "chunk_logs": ["Chunk 1: ✅ summarized (800 words)", "..."],
  "scores": {
    "rouge1": 0.255,
    "rouge2": 0.064,
    "rougeL": 0.135,
    "bleu": 0.0202,
    "bertscore_f1": 0.821
  }
}
```

### `POST /api/evaluate`

**JSON body:**

```json
{ "hypothesis": "...", "reference": "..." }
```

**Response:**

```json
{
  "success": true,
  "scores": {
    "rouge1": 0.255,
    "rouge2": 0.064,
    "rougeL": 0.135,
    "bleu": 0.0202,
    "bertscore_f1": 0.821
  }
}
```

---

## NLP Pipeline

```
PDF
 └─► PyMuPDF text extraction
      └─► 800-word chunking
           └─► BART-Large-CNN  (max_length=120, min_length=40)
                └─► PEGASUS-XSum  (max_length=80, min_length=30)
                     └─► Multi-stage refinement (300-word sub-chunks)
                          └─► Sentence de-duplication
                               └─► Final Summary
```

---

## Evaluation Metrics

| Metric        | What it measures                                       | Expected range |
|---------------|--------------------------------------------------------|----------------|
| ROUGE-1       | Unigram overlap with reference                         | 0.20 – 0.35    |
| ROUGE-2       | Bigram overlap with reference                          | 0.05 – 0.15    |
| ROUGE-L       | Longest common subsequence                             | 0.12 – 0.20    |
| BLEU          | N-gram precision (translation quality proxy)           | 0.10 – 0.25    |
| BERTScore F1  | Semantic similarity via BERT embeddings                | 0.80 – 0.90    |

> BERTScore is the most reliable metric for abstractive summarization since it
> captures meaning rather than exact word overlap.

---

## Models Used

| Model                     | Role         | Source                        |
|---------------------------|--------------|-------------------------------|
| `facebook/bart-large-cnn` | Extractive   | Hugging Face / Meta AI        |
| `google/pegasus-xsum`     | Abstractive  | Hugging Face / Google Research|

---

## System Requirements

- Python 3.10+
- RAM: 8 GB minimum (models load ~3 GB)
- GPU: Optional but recommended for large documents
- Internet connection (first run downloads model weights ~2 GB)

---

## License

MIT — for academic and research use.
