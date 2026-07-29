"""Evaluation harness (guide: "Evaluation — prove it works").

Computes the metrics table:
  - retrieval hit rate    : % of questions with a relevant chunk in top-K
  - groundedness          : % of answers fully supported by cited context
  - answer relevance      : % of answers that resolve the question
  - refusal correctness   : does it say "I don't know" on unanswerable questions?
  - latency               : avg seconds per query

Edit QUESTIONS for your own corpus, then run:
    python eval/evaluate.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.agent import run_agent, TOP_K            # noqa: E402
from app.graders import (answers_question,        # noqa: E402
                         grade_document, is_grounded)
from app.vectorstore import get_retriever         # noqa: E402

# (question, answerable_from_docs)
QUESTIONS: list[tuple[str, bool]] = [
    # --- replace with questions about YOUR ingested documents ---
    ("What is the main topic of the document?", True),
    ("Summarize the key findings.", True),
    # out-of-document questions -> should refuse or use web fallback
    ("What is the population of Mars?", False),
]

REFUSAL_MARKERS = ("don't know", "do not know", "cannot find", "not in the", "no information")


def main() -> None:
    rows = []
    for question, answerable in QUESTIONS:
        docs = get_retriever(k=TOP_K).invoke(question)
        hit = any(grade_document(question, d.page_content) for d in docs)

        t0 = time.perf_counter()
        result = run_agent(question)
        latency = time.perf_counter() - t0

        answer = result["answer"]
        evidence = "\n\n".join(d.page_content for d in docs)
        grounded = is_grounded(evidence, answer) if answerable else None
        relevant = answers_question(question, answer)
        refused = any(m in answer.lower() for m in REFUSAL_MARKERS)
        refusal_ok = None if answerable else refused

        rows.append((question[:45], hit, grounded, relevant, refusal_ok, latency))

    def pct(vals):
        vals = [v for v in vals if v is not None]
        return f"{100 * sum(vals) / len(vals):.0f}%" if vals else "n/a"

    print(f"\n{'Question':<47}{'Hit':<6}{'Gnd':<6}{'Rel':<6}{'Ref':<6}{'Sec':<6}")
    print("-" * 77)
    for q, hit, g, r, ref, lat in rows:
        fmt = lambda v: "-" if v is None else ("Y" if v else "N")
        print(f"{q:<47}{fmt(hit):<6}{fmt(g):<6}{fmt(r):<6}{fmt(ref):<6}{lat:<6.1f}")
    print("-" * 77)
    print(f"Retrieval hit rate:  {pct([r[1] for r in rows])}")
    print(f"Groundedness:        {pct([r[2] for r in rows])}")
    print(f"Answer relevance:    {pct([r[3] for r in rows])}")
    print(f"Refusal correctness: {pct([r[4] for r in rows])}")
    print(f"Avg latency:         {sum(r[5] for r in rows) / len(rows):.1f}s")


if __name__ == "__main__":
    main()
