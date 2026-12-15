"""
evaluate.py – Offline evaluation for DocChat.

Runs 12 question-answer pairs against a sample PDF in /data and reports:
  - Retrieval hit rate  (was the correct page retrieved in top-k results?)
  - Average response time
  - Simple answer correctness  (do expected keywords appear in the answer?)

Results are written to evaluation_results.md.

Usage
-----
    python evaluate.py [--pdf data/sample.pdf] [--k 4]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load .env with explicit path (same fix as app.py)
load_dotenv(dotenv_path=ROOT / ".env", override=True)

import config
from rag.chain import build_context, build_history_messages, generate_answer, rewrite_question
from rag.chunker import chunk_documents
from rag.loader import load_file
from rag.vectorstore import (
    add_chunks,
    get_embedding_model,
    get_vectorstore,
    similarity_search,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ── Test suite ─────────────────────────────────────────────────────────────
# Each entry: question, expected_keywords (all must appear in the answer,
# case-insensitive), expected_page (the page that should appear in top-k).
# Update expected_page and keywords after examining your sample PDF.

QA_PAIRS = [
    {
        "question": "What is Retrieval-Augmented Generation?",
        "expected_keywords": ["retrieval", "generative"],
        "expected_page": 1,
    },
    {
        "question": "Who introduced the RAG framework and when?",
        "expected_keywords": ["Lewis", "2020"],
        "expected_page": 1,
    },
    {
        "question": "What are the three main components of a RAG pipeline?",
        "expected_keywords": ["ingestion", "retrieval", "generation"],
        "expected_page": 2,
    },
    {
        "question": "What vector databases are mentioned in the document?",
        "expected_keywords": ["ChromaDB"],
        "expected_page": 2,
    },
    {
        "question": "What embedding model is recommended and what are its dimensions?",
        "expected_keywords": ["all-MiniLM-L6-v2", "384"],
        "expected_page": 3,
    },
    {
        "question": "What is RecursiveCharacterTextSplitter?",
        "expected_keywords": ["chunk", "split"],
        "expected_page": 3,
    },
    {
        "question": "What chunk size and overlap are recommended?",
        "expected_keywords": ["800", "100"],
        "expected_page": 3,
    },
    {
        "question": "What retrieval metrics are mentioned for evaluating RAG systems?",
        "expected_keywords": ["hit rate", "MRR"],
        "expected_page": 4,
    },
    {
        "question": "What is the RAGAS framework?",
        "expected_keywords": ["faithfulness", "automated"],
        "expected_page": 4,
    },
    {
        "question": "What is the lost in the middle problem?",
        "expected_keywords": ["middle", "context"],
        "expected_page": 5,
    },
    {
        "question": "What future improvements are suggested for RAG systems?",
        "expected_keywords": ["hybrid", "re-ranking"],
        "expected_page": 5,
    },
    {
        "question": "What is HyDE and what problem does it solve?",
        "expected_keywords": ["HyDE", "vocabulary"],
        "expected_page": 5,
    },
]


# ── Result dataclass ───────────────────────────────────────────────────────

@dataclass
class EvalResult:
    question: str
    answer: str
    retrieved_pages: list[int]
    expected_page: int | None
    expected_keywords: list[str]
    response_time_s: float
    hit: bool = False          # correct page in top-k
    keyword_match: bool = False  # all expected keywords in answer
    error: str = ""


@dataclass
class EvalSummary:
    results: list[EvalResult] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        """Fraction of questions where the expected page was retrieved."""
        with_expected = [r for r in self.results if r.expected_page is not None]
        if not with_expected:
            return float("nan")
        return sum(r.hit for r in with_expected) / len(with_expected)

    @property
    def keyword_accuracy(self) -> float:
        """Fraction of questions where all expected keywords appeared."""
        with_kw = [r for r in self.results if r.expected_keywords]
        if not with_kw:
            return float("nan")
        return sum(r.keyword_match for r in with_kw) / len(with_kw)

    @property
    def avg_response_time(self) -> float:
        successful = [r for r in self.results if not r.error]
        if not successful:
            return 0.0
        return sum(r.response_time_s for r in successful) / len(successful)


# ── Core evaluation logic ──────────────────────────────────────────────────

def evaluate(pdf_path: Path, k: int) -> EvalSummary:
    """
    Index the PDF, run all QA pairs, and return an EvalSummary.

    Parameters
    ----------
    pdf_path:
        Path to the sample PDF.
    k:
        Number of chunks to retrieve per question.
    """
    print(f"\n{'='*60}")
    print(f"DocChat Evaluation")
    print(f"PDF : {pdf_path}")
    print(f"k   : {k}")
    print(f"{'='*60}\n")

    # -- Load and index --
    print("Step 1/3  Loading and indexing PDF…")
    embeddings = get_embedding_model()
    vectorstore = get_vectorstore(embeddings)

    load_result = load_file(pdf_path, pdf_path.name)
    if not load_result.ok:
        sys.exit(f"Failed to load PDF: {load_result.error}")

    chunks = chunk_documents(load_result.documents)
    added = add_chunks(vectorstore, chunks, pdf_path.name)
    print(f"          {load_result.page_count} pages → {len(chunks)} chunks ({added} newly added).\n")

    # -- Run questions --
    print("Step 2/3  Running questions…\n")
    summary = EvalSummary()

    for i, qa in enumerate(QA_PAIRS, start=1):
        question = qa["question"]
        expected_page = qa["expected_page"]
        expected_kw = qa["expected_keywords"]

        print(f"  Q{i:02d}: {question}")
        t0 = time.perf_counter()
        answer = ""
        retrieved_pages: list[int] = []
        error_msg = ""

        try:
            standalone = rewrite_question(question, [])
            docs_with_scores = similarity_search(vectorstore, standalone, k=k)
            retrieved_pages = [d.metadata.get("page", -1) for d, _ in docs_with_scores]
            context = build_context(docs_with_scores)

            if context:
                tokens = list(generate_answer(standalone, context, [], temperature=0.0))
                answer = "".join(tokens)
            else:
                answer = "I couldn't find this in the uploaded documents."

        except Exception as exc:  # noqa: BLE001
            error_msg = str(exc)
            answer = f"ERROR: {exc}"
            logger.error("Q%d failed: %s", i, exc)

        elapsed = time.perf_counter() - t0

        # Scoring
        hit = (expected_page in retrieved_pages) if expected_page is not None else False
        keyword_match = (
            all(kw.lower() in answer.lower() for kw in expected_kw)
            if expected_kw
            else False
        )

        result = EvalResult(
            question=question,
            answer=answer,
            retrieved_pages=retrieved_pages,
            expected_page=expected_page,
            expected_keywords=expected_kw,
            response_time_s=elapsed,
            hit=hit,
            keyword_match=keyword_match,
            error=error_msg,
        )
        summary.results.append(result)

        status = "✓" if (not error_msg) else "✗"
        print(f"       {status}  {elapsed:.1f}s  pages={retrieved_pages}")
        if answer and not error_msg:
            print(f"          A: {answer[:120]}{'…' if len(answer)>120 else ''}\n")

    return summary


# ── Report writer ──────────────────────────────────────────────────────────

def write_report(summary: EvalSummary, pdf_path: Path, k: int) -> None:
    """Write evaluation_results.md."""
    out = config.EVAL_RESULTS_FILE

    hit_rate = summary.hit_rate
    kw_acc = summary.keyword_accuracy
    avg_t = summary.avg_response_time

    lines = [
        "# DocChat – Evaluation Results\n",
        f"**PDF tested:** `{pdf_path.name}`  ",
        f"**k (chunks retrieved):** {k}  ",
        f"**Total questions:** {len(summary.results)}\n",
        "## Summary Metrics\n",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Retrieval hit rate | {hit_rate:.0%} |" if hit_rate == hit_rate else "| Retrieval hit rate | N/A (no expected pages set) |",
        f"| Keyword match accuracy | {kw_acc:.0%} |" if kw_acc == kw_acc else "| Keyword match accuracy | N/A (no expected keywords set) |",
        f"| Avg response time | {avg_t:.2f}s |",
        "",
        "> **Retrieval hit rate** measures whether the expected source page appeared",
        "> in the top-k retrieved chunks. Set `expected_page` in the QA_PAIRS list to enable it.",
        "",
        "> **Keyword match accuracy** checks whether all `expected_keywords` appear in the answer.",
        "> Set `expected_keywords` in QA_PAIRS to enable it.",
        "",
        "## Per-Question Results\n",
    ]

    for i, r in enumerate(summary.results, start=1):
        status = "✅" if not r.error else "❌"
        lines += [
            f"### Q{i:02d} {status}",
            f"**Question:** {r.question}  ",
            f"**Retrieved pages:** {r.retrieved_pages}  ",
            f"**Response time:** {r.response_time_s:.2f}s  ",
        ]
        if r.expected_page is not None:
            lines.append(f"**Hit (page {r.expected_page} retrieved):** {'Yes' if r.hit else 'No'}  ")
        if r.expected_keywords:
            lines.append(f"**Keyword match:** {'Yes' if r.keyword_match else 'No'}  ")
        if r.error:
            lines.append(f"**Error:** {r.error}  ")
        lines += [
            "",
            "**Answer:**",
            f"> {r.answer[:800]}{'…' if len(r.answer) > 800 else ''}",
            "",
        ]

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nStep 3/3  Report saved → {out}")


# ── CLI ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocChat RAG pipeline.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=config.DATA_DIR / "sample.pdf",
        help="Path to the sample PDF (default: data/sample.pdf).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=config.DEFAULT_K,
        help=f"Chunks to retrieve per question (default: {config.DEFAULT_K}).",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        sys.exit(
            f"PDF not found: {args.pdf}\n"
            "Place a PDF in data/ or pass --pdf path/to/file.pdf"
        )

    summary = evaluate(args.pdf, args.k)
    write_report(summary, args.pdf, args.k)

    print("\n── Summary ─────────────────────────────────────────────────")
    hr = summary.hit_rate
    ka = summary.keyword_accuracy
    print(f"  Retrieval hit rate   : {hr:.0%}" if hr == hr else "  Retrieval hit rate   : N/A")
    print(f"  Keyword accuracy     : {ka:.0%}" if ka == ka else "  Keyword accuracy     : N/A")
    print(f"  Avg response time    : {summary.avg_response_time:.2f}s")
    print("────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
