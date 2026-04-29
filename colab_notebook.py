# -*- coding: utf-8 -*-
"""
NLP Policy Summarizer — Google Colab Notebook
=============================================
Run this notebook in Google Colab for a zero-setup environment.
It will install all dependencies, read your uploaded PDF, run the
two-stage BART + PEGASUS pipeline, evaluate with ROUGE / BLEU /
BERTScore, and display all visualizations.

Cells are delimited by  # ── CELL N ──  comments.
"""

# ── CELL 1: Install dependencies ─────────────────────────────────────────────
# Run once per Colab session
# !pip install -q transformers datasets sentencepiece rouge-score sacrebleu bert-score PyMuPDF

# ── CELL 2: Upload your PDF ───────────────────────────────────────────────────
from google.colab import files as colab_files

uploaded = colab_files.upload()
PDF_FILENAME = list(uploaded.keys())[0]
print(f"✅ Uploaded: {PDF_FILENAME}")

# ── CELL 3: Extract text from PDF ────────────────────────────────────────────
import fitz  # PyMuPDF

def extract_text(filepath: str) -> str:
    doc = fitz.open(filepath)
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(pages)

raw_text = extract_text(PDF_FILENAME)
print(f"📄 Extracted {len(raw_text):,} characters from {fitz.open(PDF_FILENAME).page_count} pages")
print("\n── Preview (first 500 chars) ──")
print(raw_text[:500])

# ── CELL 4: Chunk the document ────────────────────────────────────────────────
def chunk_text(text: str, max_words: int = 800) -> list[str]:
    """Split text into non-overlapping windows of `max_words` words."""
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]

chunks = chunk_text(raw_text, max_words=800)
print(f"✅ Created {len(chunks)} chunks")
print(f"🧩 First chunk preview:\n{chunks[0][:400]}")

# ── CELL 5: Load models ────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

from transformers import pipeline

print("Loading BART (extractive) …")
extractive_summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    device=-1,          # CPU; change to 0 for GPU
)

print("Loading PEGASUS (abstractive) …")
abstractive_summarizer = pipeline(
    "summarization",
    model="google/pegasus-xsum",
    device=-1,
)

print("✅ Both models loaded")

# ── CELL 6: Summarize each chunk ──────────────────────────────────────────────
summaries: list[str] = []

for i, chunk in enumerate(chunks):
    chunk = chunk.strip()
    num_words = len(chunk.split())

    if num_words < 50:
        print(f"⚠️  Chunk {i+1:02d}: skipped (only {num_words} words)")
        continue

    print(f"📄  Chunk {i+1:02d}/{len(chunks)} — {num_words} words … ", end="")

    try:
        # Stage 1: BART extracts key sentences
        safe_chunk  = " ".join(chunk.split()[:500])
        extractive  = extractive_summarizer(safe_chunk, max_length=120, min_length=40, do_sample=False)
        ext_text    = extractive[0]["summary_text"]

        # Stage 2: PEGASUS rewrites for fluency
        abstractive = abstractive_summarizer(ext_text, max_length=80, min_length=30, do_sample=False)
        summaries.append(abstractive[0]["summary_text"])
        print("✅")

    except Exception as exc:
        print(f"❌  {exc}")

print(f"\n✅ Generated {len(summaries)} chunk summaries")

# ── CELL 7: Combine & refine ──────────────────────────────────────────────────
combined_summary = " ".join(summaries)
print(f"Combined length: {len(combined_summary):,} characters")

def refine_summary(text: str, max_words: int = 300) -> str:
    """
    Split the combined summary into sub-chunks, run another PEGASUS pass,
    then de-duplicate sentences.
    """
    words = text.split()
    sub_chunks = [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]

    refined = []
    for j, part in enumerate(sub_chunks):
        print(f"  🪄 Refining sub-chunk {j+1}/{len(sub_chunks)} …")
        try:
            result = abstractive_summarizer(part, max_length=120, min_length=40, do_sample=False)
            refined.append(result[0]["summary_text"])
        except Exception as exc:
            print(f"     ⚠️  {exc}")

    joined = " ".join(refined)

    # De-duplicate sentences
    sentences = joined.split(". ")
    unique    = list(dict.fromkeys(sentences))
    return ". ".join(unique)

final_summary = refine_summary(combined_summary)

print("\n" + "="*60)
print("✅  FINAL SUMMARY")
print("="*60)
print(final_summary)
print(f"\nLength: {len(final_summary):,} characters")

# ── CELL 8: Compression ratio ─────────────────────────────────────────────────
original_length = len(raw_text)
summary_length  = len(final_summary)
compression_pct = summary_length / original_length * 100
reduction_pct   = 100 - compression_pct

print(f"Original : {original_length:,} chars")
print(f"Summary  : {summary_length:,} chars")
print(f"Retained : {compression_pct:.2f}%  (reduced by {reduction_pct:.2f}%)")

# ── CELL 9: Evaluation (provide your reference summary below) ─────────────────
REFERENCE_SUMMARY = """
The Housing and Urban Development sector in Delhi focuses on improving the quality of life
through planned urban growth, affordable housing, slum redevelopment, and sustainable
infrastructure. Various agencies, including DDA, NDMC, MCD, and Delhi Urban Shelter
Improvement Board, play key roles in policy implementation. The city continues to face
challenges due to rapid population growth, unauthorized colonies, and housing shortages.
Government schemes like Pradhan Mantri Awas Yojana (PMAY–Urban), Delhi Development
Authority's Housing Schemes, and in-situ slum rehabilitation projects aim to increase affordable
housing supply and improve living conditions. The Master Plan for Delhi–2041 emphasizes
environmental sustainability, better land use, green cover, and infrastructure resilience. The
report highlights the government's initiatives in regularizing colonies, upgrading civic amenities,
and promoting inclusive and sustainable urban development across the National Capital Territory.
"""

from rouge_score import rouge_scorer as rs
import sacrebleu
from bert_score import score as bert_score_fn

# ROUGE
scorer      = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
rouge_scores = scorer.score(REFERENCE_SUMMARY, final_summary)

print("\n📊  ROUGE Scores (against reference):")
for k, v in rouge_scores.items():
    bar = "█" * int(v.fmeasure * 30)
    print(f"  {k.upper():8s}  {v.fmeasure:.4f}  {bar}")

# BLEU
bleu = sacrebleu.corpus_bleu([final_summary], [[REFERENCE_SUMMARY]])
print(f"\n💬  BLEU Score     : {bleu.score:.2f}  (normalized: {bleu.score/100:.4f})")

# BERTScore
P, R, F1 = bert_score_fn([final_summary], [REFERENCE_SUMMARY], lang="en", verbose=False)
print(f"🧠  BERTScore F1   : {F1.mean().item():.4f}")

# ── CELL 10: Visualizations ───────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np

scores = {
    "ROUGE-1"       : rouge_scores["rouge1"].fmeasure,
    "ROUGE-2"       : rouge_scores["rouge2"].fmeasure,
    "ROUGE-L"       : rouge_scores["rougeL"].fmeasure,
    "BLEU"          : bleu.score / 100,
    "BERTScore (F1)": F1.mean().item(),
}
colors = ["#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF", "#845EC2"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("PolicyLens — NLP Summarization Evaluation", fontsize=14, fontweight="bold", y=1.02)

# Bar chart
ax1 = axes[0]
bars = ax1.barh(list(scores.keys()), list(scores.values()), color=colors)
ax1.set_title("Evaluation Metrics", fontsize=12, fontweight="bold")
ax1.set_xlabel("Score (0–1)", fontsize=10)
ax1.set_xlim(0, 1)
ax1.grid(axis="x", linestyle="--", alpha=0.5)
for bar, val in zip(bars, scores.values()):
    ax1.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
             f"{val:.3f}", va="center", fontsize=10)

# Pie chart
ax2 = axes[1]
sizes  = [reduction_pct, compression_pct]
labels = [f"Reduced ({reduction_pct:.1f}%)", f"Remaining ({compression_pct:.1f}%)"]
wedges, texts, autotexts = ax2.pie(
    sizes, labels=labels, autopct="%1.1f%%",
    startangle=140, colors=["#FF6B6B", "#6BCB77"],
    textprops={"fontsize": 10},
)
ax2.set_title("Text Compression Efficiency", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("📊  Saved evaluation_results.png")

# ── CELL 11: Download outputs ─────────────────────────────────────────────────
import json, textwrap

# Save summary as text
with open("policy_final_summary.txt", "w") as f:
    f.write(final_summary)

# Save all scores as JSON
results = {
    "original_length_chars" : original_length,
    "summary_length_chars"  : summary_length,
    "compression_ratio_pct" : round(compression_pct, 2),
    "reduction_pct"         : round(reduction_pct, 2),
    "rouge1"                : round(rouge_scores["rouge1"].fmeasure, 4),
    "rouge2"                : round(rouge_scores["rouge2"].fmeasure, 4),
    "rougeL"                : round(rouge_scores["rougeL"].fmeasure, 4),
    "bleu_normalized"       : round(bleu.score / 100, 4),
    "bertscore_f1"          : round(F1.mean().item(), 4),
    "final_summary"         : final_summary,
    "combined_summary"      : combined_summary,
}

with open("policy_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Download files
colab_files.download("policy_final_summary.txt")
colab_files.download("policy_results.json")
colab_files.download("evaluation_results.png")

print("✅  All outputs downloaded.")
