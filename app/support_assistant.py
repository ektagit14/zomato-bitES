"""Grounded policy answers with a dense-similarity refusal gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from guardrails.retrieval_guard import REFUSAL_TEXT, should_refuse
from scripts.partD_retrieval import dense_search, retrieve

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
CONFIG_PATH = ROOT / "guardrails" / "retrieval_threshold.json"


def answer_with_details(question: str) -> dict[str, Any]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Run scripts/partD_retrieval.py to select and save the retrieval configuration"
        )

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    threshold = float(config["threshold"])
    if config.get("refusal_text") != REFUSAL_TEXT:
        raise ValueError("Saved retrieval config has an unexpected refusal string")

    dense_top = dense_search(question, top_k=1)
    strategy = config["best_retriever"]
    similarity = float(dense_top[0]["score"]) if dense_top else None
    if similarity is None or should_refuse(similarity, threshold):
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "similarity": similarity,
            "threshold": threshold,
            "retriever": strategy,
            "refusal_reason": "similarity_below_threshold",
        }

    results = retrieve(question, strategy, top_k=3)
    if not results:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "similarity": similarity,
            "threshold": threshold,
            "retriever": strategy,
            "refusal_reason": "no_retrieved_sources",
        }

    context = "\n".join(result["indexed_text"] for result in results)
    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = prompt_template.replace("{context}", context).replace(
        "{question}", question
    )
    if "Retrieved context:" not in prompt or question not in prompt:
        raise ValueError("The RAG prompt did not receive its context and question")

    return {
        "answer": results[0]["indexed_text"],
        "refused": False,
        "sources": [
            {
                "doc_id": result["doc_id"],
                "text": result["indexed_text"],
                "score": float(result["score"]),
            }
            for result in results
        ],
        "similarity": similarity,
        "threshold": threshold,
        "retriever": strategy,
        "refusal_reason": None,
    }


def answer(question: str) -> str:
    return str(answer_with_details(question)["answer"])
