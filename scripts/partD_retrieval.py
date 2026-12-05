"""Evaluate policy retrieval strategies and the similarity-threshold guardrail."""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guardrails.retrieval_guard import (  # noqa: E402
    REFUSAL_TEXT,
    THRESHOLDS,
    should_refuse,
)
from scripts.partD_build_index import (  # noqa: E402
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    build_index,
    load_policy_documents,
)

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
RAG_PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
THRESHOLD_CONFIG_PATH = ROOT / "guardrails" / "retrieval_threshold.json"

RRF_K = 60
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RETRIEVERS = ("dense_cosine", "bm25", "hybrid_rrf", "cross_encoder")
RETRIEVER_LABELS = {
    "dense_cosine": "Dense cosine",
    "bm25": "BM25",
    "hybrid_rrf": "Hybrid RRF",
    "cross_encoder": "Cross-encoder rerank",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, policies: list[dict[str, str]]) -> None:
        self.policies = policies
        self.tokens = [tokenize(policy["indexed_text"]) for policy in policies]
        self.lengths = [len(document_tokens) for document_tokens in self.tokens]
        self.average_length = sum(self.lengths) / len(self.lengths)
        document_frequency: Counter[str] = Counter()
        for document_tokens in self.tokens:
            document_frequency.update(set(document_tokens))
        total_documents = len(self.tokens)
        self.inverse_document_frequency = {
            token: math.log(
                1.0
                + (total_documents - frequency + 0.5)
                / (frequency + 0.5)
            )
            for token, frequency in document_frequency.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        scores: list[float] = []
        for document_tokens, document_length in zip(self.tokens, self.lengths):
            term_frequency = Counter(document_tokens)
            score = 0.0
            for token in query_tokens:
                frequency = term_frequency[token]
                if frequency == 0:
                    continue
                idf = self.inverse_document_frequency.get(token, 0.0)
                denominator = frequency + 1.5 * (
                    1.0 - 0.75 + 0.75 * document_length / self.average_length
                )
                score += idf * frequency * 2.5 / denominator
            scores.append(score)

        ranked = sorted(
            (
                (score, policy)
                for score, policy in zip(scores, self.policies)
                if score > 0.0
            ),
            key=lambda item: (-item[0], item[1]["doc_id"]),
        )
        return [
            {**policy, "score": float(score)}
            for score, policy in ranked[:top_k]
        ]


def _indexed_policies(
    policies: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    source = policies if policies is not None else load_policy_documents()
    return [
        {
            **policy,
            "indexed_text": f"{policy['doc_id']}: {policy['text']}",
        }
        for policy in source
    ]


@lru_cache(maxsize=1)
def _load_runtime() -> tuple[Any, Any, list[dict[str, str]], BM25Index]:
    import chromadb
    from sentence_transformers import SentenceTransformer

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(COLLECTION_NAME)
    if collection.metadata.get("hnsw:space") != "cosine":
        raise ValueError("The policy Chroma collection must use cosine distance")
    policies = _indexed_policies()
    encoder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return collection, encoder, policies, BM25Index(policies)


def _encode_query(question: str, encoder: Any) -> np.ndarray:
    vectors = encoder.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    expected_dimension = int(encoder.get_embedding_dimension())
    assert vectors.shape == (1, expected_dimension)
    assert abs(float(np.linalg.norm(vectors[0])) - 1.0) <= 1e-6
    return vectors


def dense_search(
    question: str,
    top_k: int = 10,
    *,
    collection: Any | None = None,
    encoder: Any | None = None,
) -> list[dict[str, Any]]:
    if collection is None or encoder is None:
        loaded_collection, loaded_encoder, _, _ = _load_runtime()
        if collection is None:
            collection = loaded_collection
        if encoder is None:
            encoder = loaded_encoder
    query_vector = _encode_query(question, encoder)
    result = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "doc_id": doc_id,
            "indexed_text": document,
            "category": metadata["category"],
            "score": 1.0 - float(distance),
        }
        for doc_id, document, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def hybrid_search(
    question: str,
    *,
    dense_results: list[dict[str, Any]],
    bm25_index: BM25Index,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    dense_top = dense_results[:10]
    bm25_top = bm25_index.search(question, top_k=10)
    fused_scores: dict[str, float] = {}
    for ranking in (dense_top, bm25_top):
        for rank, result in enumerate(ranking, start=1):
            doc_id = result["doc_id"]
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (
                RRF_K + rank
            )

    policy_by_id = {policy["doc_id"]: policy for policy in bm25_index.policies}
    ordered_ids = sorted(
        fused_scores,
        key=lambda doc_id: (-fused_scores[doc_id], doc_id),
    )
    return [
        {**policy_by_id[doc_id], "score": fused_scores[doc_id]}
        for doc_id in ordered_ids[:top_k]
    ]


@lru_cache(maxsize=1)
def _load_cross_encoder() -> Any | None:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")


def rerank_with_cross_encoder(
    question: str,
    candidates: list[dict[str, Any]],
    cross_encoder: Any | None,
) -> list[dict[str, Any]]:
    if cross_encoder is None:
        return candidates
    pairs = [(question, candidate["indexed_text"]) for candidate in candidates]
    scores = np.asarray(
        cross_encoder.predict(pairs, show_progress_bar=False), dtype=float
    ).reshape(-1)
    assert scores.shape == (len(candidates),)
    reranked = [
        {**candidate, "score": float(score)}
        for candidate, score in zip(candidates, scores)
    ]
    return sorted(
        reranked, key=lambda candidate: (-candidate["score"], candidate["doc_id"])
    )


def retrieve(
    question: str,
    strategy: str,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    collection, encoder, _, bm25_index = _load_runtime()
    if strategy == "dense_cosine":
        return dense_search(
            question,
            top_k=top_k,
            collection=collection,
            encoder=encoder,
        )
    if strategy == "bm25":
        return bm25_index.search(question, top_k=top_k)

    dense_results = dense_search(
        question, top_k=10, collection=collection, encoder=encoder
    )
    if strategy == "hybrid_rrf":
        return hybrid_search(
            question,
            dense_results=dense_results,
            bm25_index=bm25_index,
            top_k=top_k,
        )
    if strategy == "cross_encoder":
        candidates = hybrid_search(
            question,
            dense_results=dense_results,
            bm25_index=bm25_index,
            top_k=10,
        )
        return rerank_with_cross_encoder(
            question, candidates, _load_cross_encoder()
        )[:top_k]
    raise ValueError(f"Unknown retrieval strategy: {strategy}")


def _expected_rank(
    expected_doc_id: str, results: list[dict[str, Any]]
) -> int | None:
    return next(
        (
            rank
            for rank, result in enumerate(results, start=1)
            if result["doc_id"] == expected_doc_id
        ),
        None,
    )


def _retrieval_metrics(
    questions: list[dict[str, str]],
    rankings: dict[str, list[list[dict[str, Any]]]],
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for strategy in RETRIEVERS:
        ranks = [
            _expected_rank(question["expected_doc_id"], result_list)
            for question, result_list in zip(questions, rankings[strategy])
        ]
        metrics[strategy] = {
            "hit_rate_at_3": sum(rank is not None and rank <= 3 for rank in ranks)
            / len(questions),
            "mrr": sum(1.0 / rank if rank is not None else 0.0 for rank in ranks)
            / len(questions),
        }
    return metrics


def _threshold_results(
    golden_similarities: list[float],
    oos_similarities: list[float],
) -> list[dict[str, float | int]]:
    rows = []
    for threshold in THRESHOLDS:
        golden_answered = sum(
            not should_refuse(similarity, threshold)
            for similarity in golden_similarities
        )
        oos_refused = sum(
            should_refuse(similarity, threshold)
            for similarity in oos_similarities
        )
        rows.append(
            {
                "threshold": threshold,
                "golden_answered": golden_answered,
                "golden_answered_share": golden_answered / len(golden_similarities),
                "oos_refused": oos_refused,
                "oos_refusal_share": oos_refused / len(oos_similarities),
                "combined_correct": golden_answered + oos_refused,
                "combined_correct_rate": (
                    golden_answered + oos_refused
                )
                / (len(golden_similarities) + len(oos_similarities)),
            }
        )
    return rows


def _failure_analyses(
    questions: list[dict[str, str]],
    rankings: dict[str, list[list[dict[str, Any]]]],
) -> list[str]:
    candidates: list[tuple[int, int, str]] = []
    for row_index, question in enumerate(questions):
        for strategy in RETRIEVERS:
            rank = _expected_rank(
                question["expected_doc_id"], rankings[strategy][row_index]
            )
            if rank is not None and rank > 3:
                fixed_by = [
                    other
                    for other in RETRIEVERS
                    if other != strategy
                    and (
                        (other_rank := _expected_rank(
                            question["expected_doc_id"],
                            rankings[other][row_index],
                        ))
                        is not None
                        and other_rank <= 3
                    )
                ]
                if fixed_by:
                    candidates.append((row_index, rank, strategy))
                    break

    if len(candidates) < 2:
        fallback_rows = sorted(
            range(len(questions)),
            key=lambda row_index: max(
                (
                    _expected_rank(
                        questions[row_index]["expected_doc_id"],
                        rankings[strategy][row_index],
                    )
                    or 11
                )
                for strategy in RETRIEVERS
            ),
            reverse=True,
        )
        for row_index in fallback_rows:
            if all(row_index != candidate[0] for candidate in candidates):
                candidates.append((row_index, 0, ""))
            if len(candidates) == 2:
                break

    analyses = []
    for row_index, _, _ in candidates[:2]:
        question = questions[row_index]
        expected = question["expected_doc_id"]
        ranks = {
            strategy: _expected_rank(expected, rankings[strategy][row_index])
            for strategy in RETRIEVERS
        }
        question_terms = set(tokenize(question["question"]))
        expected_tokens = set(
            tokenize(
                next(
                    policy["indexed_text"]
                    for policy in _indexed_policies()
                    if policy["doc_id"] == expected
                )
            )
        )
        shared_terms = question_terms & expected_tokens
        fixed = [
            RETRIEVER_LABELS[strategy]
            for strategy, rank in ranks.items()
            if rank is not None and rank <= 3
        ]
        cause = (
            "The question and policy share few exact letter-and-digit tokens, "
            "indicating a vocabulary mismatch."
            if len(shared_terms) <= 2
            else "The question omits a specific policy phrase or identifier, "
            "so exact-term matching is limited."
        )
        fix_text = (
            ", ".join(fixed)
            if fixed
            else "No evaluated retriever brings the expected document into the top 3; "
            "a query rewrite or policy-term alias list would be needed."
        )
        rank_text = ", ".join(
            f"{RETRIEVER_LABELS[strategy]}: "
            f"{rank if rank is not None else 'miss'}"
            for strategy, rank in ranks.items()
        )
        analyses.append(
            f"- **{question['question']}** (expected `{expected}`): {cause} "
            f"Ranks are {rank_text}. Top-3 retrieval is recovered by {fix_text}."
        )
    return analyses


def _format_rank(rank: int | None) -> str:
    return str(rank) if rank is not None else "miss"


def _append_report(section: str) -> None:
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    heading = "## Part D Tasks 2–4: Retrieval, Grounding and Similarity Guardrail"
    base = existing.split(heading, maxsplit=1)[0].rstrip()
    REPORT_PATH.write_text(f"{base}\n\n{heading}\n\n{section.rstrip()}\n", encoding="utf-8")


def run() -> None:
    index = build_index()
    collection = index["collection"]
    encoder = index["encoder"]
    policies = _indexed_policies(index["policies"])
    bm25_index = BM25Index(policies)

    golden_questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    oos_questions = json.loads(OOS_PATH.read_text(encoding="utf-8"))
    assert len(golden_questions) == 16
    assert len(oos_questions) == 8
    assert sum(item["scope"] == "near-domain" for item in oos_questions) >= 3
    assert sum(item["scope"] == "far-domain" for item in oos_questions) >= 3

    cross_encoder: Any | None = _load_cross_encoder()
    cross_encoder_status = f"Available ({CROSS_ENCODER_MODEL})"

    def rank_for_question(question_text: str) -> dict[str, list[dict[str, Any]]]:
        dense_results = dense_search(
            question_text, top_k=10, collection=collection, encoder=encoder
        )
        bm25_results = bm25_index.search(question_text, top_k=10)
        hybrid_results = hybrid_search(
            question_text,
            dense_results=dense_results,
            bm25_index=bm25_index,
            top_k=10,
        )
        cross_results = rerank_with_cross_encoder(
            question_text, hybrid_results, cross_encoder
        )
        return {
            "dense_cosine": dense_results,
            "bm25": bm25_results,
            "hybrid_rrf": hybrid_results,
            "cross_encoder": cross_results,
        }

    rankings: dict[str, list[list[dict[str, Any]]]] = {
        strategy: [] for strategy in RETRIEVERS
    }
    for question in golden_questions:
        question_rankings = rank_for_question(question["question"])
        for strategy in RETRIEVERS:
            rankings[strategy].append(question_rankings[strategy])
    metrics = _retrieval_metrics(golden_questions, rankings)

    golden_similarities = [
        dense_search(
            item["question"], top_k=1, collection=collection, encoder=encoder
        )[0]["score"]
        for item in golden_questions
    ]
    oos_similarities = [
        dense_search(
            item["question"], top_k=1, collection=collection, encoder=encoder
        )[0]["score"]
        for item in oos_questions
    ]
    threshold_rows = _threshold_results(golden_similarities, oos_similarities)
    selected_row = max(
        threshold_rows,
        key=lambda row: (
            row["combined_correct_rate"],
            -row["threshold"],
        ),
    )

    best_retriever = max(
        RETRIEVERS,
        key=lambda strategy: (
            metrics[strategy]["hit_rate_at_3"],
            metrics[strategy]["mrr"],
            -RETRIEVERS.index(strategy),
        ),
    )
    config = {
        "threshold": selected_row["threshold"],
        "refusal_text": REFUSAL_TEXT,
        "best_retriever": best_retriever,
        "embedding_model": EMBEDDING_MODEL,
        "cross_encoder_model": (
            CROSS_ENCODER_MODEL if cross_encoder is not None else None
        ),
        "rrf_k": RRF_K,
        "distance_space": "cosine",
    }
    THRESHOLD_CONFIG_PATH.write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    policy_text = [item["text"] for item in index["policies"]]
    indexed_text = index["indexed_texts"]
    stats = index["stats"]
    filtered_results = index["filtered_query"]["results"]
    near_domain_count = sum(
        item["scope"] == "near-domain" for item in oos_questions
    )
    far_domain_count = sum(
        item["scope"] == "far-domain" for item in oos_questions
    )
    accepted_golden_indices = [
        index
        for index, similarity in enumerate(golden_similarities)
        if not should_refuse(similarity, selected_row["threshold"])
    ]
    answered_preview_index = next(
        (
            index
            for index in accepted_golden_indices
            if rankings[best_retriever][index]
            and rankings[best_retriever][index][0]["doc_id"]
            == golden_questions[index]["expected_doc_id"]
        ),
        accepted_golden_indices[0] if accepted_golden_indices else None,
    )
    refused_preview_index = next(
        (
            index
            for index, similarity in enumerate(oos_similarities)
            if should_refuse(similarity, selected_row["threshold"])
        ),
        None,
    )
    answered_preview = (
        rankings[best_retriever][answered_preview_index][0]["indexed_text"]
        if answered_preview_index is not None
        else REFUSAL_TEXT
    )
    section = [
        "### Persisted index",
        "",
        f"- Collection: `{stats['collection_name']}`; documents: **{stats['collection_count']}**.",
        f"- Embedding model: `{stats['embedding_model']}`; vector dimension: **{stats['vector_dimension']}**.",
        f"- Maximum vector norm error: **{stats['maximum_vector_norm_error']:.2e}**; all normalized vectors pass the 1e-6 tolerance.",
        f"- Chroma distance space: **{stats['distance_space']}**; similarities are calculated as `1 - distance`.",
        f"- Maximum policy text length: **{max(map(len, policy_text))} characters**; maximum indexed text length: **{max(map(len, indexed_text))} characters**.",
        f"- The recursive character splitter at chunk size **{stats['chunk_size']}** leaves **{stats['policy_chunk_count']} policy chunks** and **{stats['indexed_chunk_count']} indexed-text chunks** (one per each of the 18 source policies). These short, self-contained policy clauses need no splitting; splitting would separate conditions from their outcomes and identifiers.",
        "- Metadata-filtered query: `How long do refunds take?`, filter `category = RF`.",
        "",
        "| Document | Similarity | Indexed policy |",
        "|---|---:|---|",
    ]
    for result in filtered_results:
        section.append(
            f"| {result['doc_id']} | {result['similarity']:.6f} "
            f"| {result['text']} |"
        )

    section.extend(
        [
            "",
            "### Retrieval strategy comparison",
            "",
            f"RRF uses the top 10 results from dense cosine and positive-score BM25 lists, with **k = {RRF_K}** and one-based ranks.",
            f"Cross-encoder status: **{cross_encoder_status}**. "
            + (
                "The hybrid top 10 is re-ranked by the cross-encoder."
                if cross_encoder is not None
                else "No cross-encoder was loaded, so this row is identical to Hybrid RRF."
            ),
            "",
            "| Question | Expected document | Dense cosine | BM25 | Hybrid RRF | Cross-encoder |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row_index, question in enumerate(golden_questions):
        rank_values = [
            _format_rank(
                _expected_rank(
                    question["expected_doc_id"], rankings[strategy][row_index]
                )
            )
            for strategy in RETRIEVERS
        ]
        section.append(
            f"| {question['question']} | `{question['expected_doc_id']}` | "
            + " | ".join(rank_values)
            + " |"
        )
    section.extend(
        [
            "",
            "| Retriever | Hit Rate @ 3 | Mean Reciprocal Rank |",
            "|---|---:|---:|",
        ]
    )
    for strategy in RETRIEVERS:
        section.append(
            f"| {RETRIEVER_LABELS[strategy]} "
            f"| {metrics[strategy]['hit_rate_at_3']:.4f} "
            f"| {metrics[strategy]['mrr']:.4f} |"
        )
    section.extend(
        [
            "",
            "#### Retrieval failure analyses",
            "",
            *_failure_analyses(golden_questions, rankings),
            "",
            "### Grounded answer and similarity guardrail",
            "",
            f"The exact refusal is: `{REFUSAL_TEXT}`. A question is refused without generation when its top dense cosine similarity is below the selected threshold.",
            f"The out-of-scope set contains **{len(oos_questions)}** questions: **{near_domain_count} near-domain** and **{far_domain_count} far-domain**.",
            (
                f'- Example accepted golden question: "{golden_questions[answered_preview_index]["question"]}" '
                f"→ `{answered_preview}`"
                if answered_preview_index is not None
                else "- No golden question passed the selected threshold."
            ),
            (
                f'- Example refused out-of-scope question: "{oos_questions[refused_preview_index]["question"]}" '
                f"→ `{REFUSAL_TEXT}`"
                if refused_preview_index is not None
                else "- No out-of-scope question fell below the selected threshold."
            ),
            "",
            "| Threshold | Golden questions answered | Out-of-scope questions refused | Combined correct behaviour |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in threshold_rows:
        section.append(
            f"| {row['threshold']:.2f} "
            f"| {row['golden_answered_share']:.4f} ({row['golden_answered']}/16) "
            f"| {row['oos_refusal_share']:.4f} ({row['oos_refused']}/8) "
            f"| {row['combined_correct_rate']:.4f} "
            f"({row['combined_correct']}/24) |"
        )
    section.extend(
        [
            "",
            f"Selected threshold: **{selected_row['threshold']:.2f}**, with combined correct-behaviour rate **{selected_row['combined_correct_rate']:.4f}**. Ties are resolved toward the lower threshold. A threshold that is too low admits unsupported out-of-scope questions; one that is too high refuses answerable policy questions.",
            "",
            f"The selected retriever for `answer(question)` is **{RETRIEVER_LABELS[best_retriever]}**, chosen by Hit Rate @ 3 and then MRR. Configuration saved to `guardrails/retrieval_threshold.json`.",
            "",
            "The answer function uses the retrieved context and `prompts/rag_answer.txt`; with no locally cached generation model, its deterministic stub returns the top retrieved policy text verbatim after the similarity guardrail permits answering.",
            "",
        ]
    )
    _append_report("\n".join(section))

    print(f"Collection documents: {stats['collection_count']}")
    print(f"Embedding dimension: {stats['vector_dimension']}")
    print(f"Best retriever: {best_retriever}")
    print(f"Selected threshold: {selected_row['threshold']:.2f}")
    print(f"Report updated: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
