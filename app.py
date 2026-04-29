"""
NLP Policy Summarizer - Flask Backend
Handles PDF upload, chunking, summarization (BART + PEGASUS),
and evaluation (ROUGE, BLEU, BERTScore).
Serves the frontend HTML via render_template.
"""

import os
import warnings
import logging
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import fitz  # PyMuPDF

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask looks for templates/ and static/ relative to this file
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB

# ──────────────────────────────────────────────
# Lazy-load heavy models (only once per process)
# ──────────────────────────────────────────────
_extractive_summarizer = None
_abstractive_summarizer = None


def get_extractive_summarizer():
    global _extractive_summarizer
    if _extractive_summarizer is None:
        from transformers import pipeline, BartForConditionalGeneration, BartTokenizer
        logger.info("Loading BART model …")
        model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
        tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
        _extractive_summarizer = pipeline(
            "summarization",
            model=model,
            tokenizer=tokenizer,
            device=-1,
        )
    return _extractive_summarizer


def get_abstractive_summarizer():
    global _abstractive_summarizer
    if _abstractive_summarizer is None:
        from transformers import pipeline, PegasusForConditionalGeneration, PegasusTokenizer
        logger.info("Loading PEGASUS model …")
        model = PegasusForConditionalGeneration.from_pretrained("google/pegasus-xsum")
        tokenizer = PegasusTokenizer.from_pretrained("google/pegasus-xsum")
        _abstractive_summarizer = pipeline(
            "summarization",
            model=model,
            tokenizer=tokenizer,
            device=-1,
        )
    return _abstractive_summarizer


# ──────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────

def extract_text_from_pdf(filepath: str) -> str:
    """Extract plain text from every page of a PDF."""
    doc = fitz.open(filepath)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def chunk_text(text: str, max_words: int = 800) -> list:
    """Split text into non-overlapping word-windows."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i: i + max_words]))
    return chunks


def summarize_chunks(chunks: list) -> tuple:
    """
    Two-stage pipeline per chunk:
      1. BART (extractive)  → key sentences
      2. PEGASUS (abstractive) → concise summary

    Returns (summaries, logs).
    """
    ext_sum = get_extractive_summarizer()
    abs_sum = get_abstractive_summarizer()

    summaries = []
    logs = []

    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        num_words = len(chunk.split())

        if num_words < 50:
            logs.append(f"Chunk {i+1}: skipped (too short – {num_words} words)")
            continue

        try:
            safe_chunk = " ".join(chunk.split()[:500])

            extractive = ext_sum(
                safe_chunk,
                max_length=120,
                min_length=40,
                do_sample=False,
            )
            ext_text = extractive[0]["summary_text"]

            abstractive = abs_sum(
                ext_text,
                max_length=80,
                min_length=30,
                do_sample=False,
            )
            summaries.append(abstractive[0]["summary_text"])
            logs.append(f"Chunk {i+1}: ✅ summarized ({num_words} words)")

        except Exception as exc:
            logs.append(f"Chunk {i+1}: ⚠️ error – {exc}")

    return summaries, logs


def refine_summary(combined: str) -> str:
    """Multi-stage refinement of the combined summary."""
    abs_sum = get_abstractive_summarizer()

    def split_text(text, max_words=300):
        words = text.split()
        return [" ".join(words[i: i + max_words]) for i in range(0, len(words), max_words)]

    sub_chunks = split_text(combined, 300)
    refined = []
    for part in sub_chunks:
        try:
            result = abs_sum(part, max_length=120, min_length=40, do_sample=False)
            refined.append(result[0]["summary_text"])
        except Exception:
            pass

    # De-duplicate sentences
    final = " ".join(refined)
    sentences = final.split(". ")
    unique = list(dict.fromkeys(sentences))
    return ". ".join(unique)


def evaluate_summary(hypothesis: str, reference: str) -> dict:
    """Compute ROUGE, BLEU, BERTScore."""
    from rouge_score import rouge_scorer as rs
    import sacrebleu
    from bert_score import score as bert_score

    scorer = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = scorer.score(reference, hypothesis)

    bleu = sacrebleu.corpus_bleu([hypothesis], [[reference]])

    P, R, F1 = bert_score([hypothesis], [reference], lang="en", verbose=False)

    return {
        "rouge1": round(rouge["rouge1"].fmeasure, 4),
        "rouge2": round(rouge["rouge2"].fmeasure, 4),
        "rougeL": round(rouge["rougeL"].fmeasure, 4),
        "bleu": round(bleu.score / 100, 4),
        "bertscore_f1": round(F1.mean().item(), 4),
    }


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def home():
    """Serve the main frontend page."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/summarize", methods=["POST"])
def summarize():
    """
    Expects multipart/form-data:
      - file: PDF
      - reference (optional): reference summary text for evaluation
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    pdf_file = request.files["file"]
    if not pdf_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    reference = request.form.get("reference", "").strip()

    # Save uploaded file
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], pdf_file.filename)
    pdf_file.save(filepath)

    try:
        # 1. Extract text
        raw_text = extract_text_from_pdf(filepath)
        original_length = len(raw_text)

        if original_length < 100:
            return jsonify({"error": "PDF appears to be empty or unreadable"}), 422

        # 2. Chunk
        chunks = chunk_text(raw_text, max_words=800)

        # 3. Summarize chunks
        summaries, chunk_logs = summarize_chunks(chunks)

        if not summaries:
            return jsonify({"error": "Could not generate any summaries from this document"}), 422

        combined_summary = " ".join(summaries)

        # 4. Refine
        final_summary = refine_summary(combined_summary)
        summary_length = len(final_summary)

        compression_ratio = round(summary_length / original_length * 100, 2)

        # 5. Evaluate (optional)
        scores = None
        if reference:
            scores = evaluate_summary(final_summary, reference)

        return jsonify(
            {
                "success": True,
                "original_length": original_length,
                "summary_length": summary_length,
                "compression_ratio": compression_ratio,
                "num_chunks": len(chunks),
                "summaries_generated": len(summaries),
                "combined_summary": combined_summary,
                "final_summary": final_summary,
                "chunk_logs": chunk_logs,
                "scores": scores,
            }
        )

    except Exception as exc:
        logger.exception("Summarization failed")
        return jsonify({"error": str(exc)}), 500

    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    """
    Evaluate an existing summary against a reference.
    JSON body: { "hypothesis": "...", "reference": "..." }
    """
    data = request.get_json(force=True)
    hypothesis = data.get("hypothesis", "").strip()
    reference = data.get("reference", "").strip()

    if not hypothesis or not reference:
        return jsonify({"error": "Both 'hypothesis' and 'reference' are required"}), 400

    try:
        scores = evaluate_summary(hypothesis, reference)
        return jsonify({"success": True, "scores": scores})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)