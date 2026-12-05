"""Build a persistent cosine-similarity Chroma index for policy documents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HELP_CENTER_PATH = ROOT / "data" / "help_center.json"
CHROMA_PATH = ROOT / "chroma_store"
COLLECTION_NAME = "help_center_policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384
CHUNK_SIZE = 300


def load_policy_documents() -> list[dict[str, str]]:
    documents = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents:
        raise ValueError("help_center.json must contain a non-empty list")
    policies: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for document in documents:
        if (
            not isinstance(document, dict)
            or not isinstance(document.get("doc_id"), str)
            or not isinstance(document.get("text"), str)
            or not document["doc_id"].startswith("ZPOL-")
            or not document["text"].strip()
        ):
            raise ValueError("Each policy needs a ZPOL doc_id and non-empty text")
        if document["doc_id"] in seen_ids:
            raise ValueError(f"Duplicate policy identifier: {document['doc_id']}")
        seen_ids.add(document["doc_id"])
        policies.append(
            {"doc_id": document["doc_id"], "text": document["text"]}
        )
    return policies


def recursive_character_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    separators: tuple[str, ...] = ("\n\n", "\n", " ", ""),
) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]

    separator = separators[0]
    if separator:
        if separator not in text:
            return recursive_character_chunks(
                text, chunk_size, separators[1:]
            )
        pieces = text.split(separator)
    else:
        pieces = list(text)

    output: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{separator if current else ''}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            output.append(current)
            current = ""
        if len(piece) > chunk_size:
            output.extend(
                recursive_character_chunks(piece, chunk_size, separators[1:])
            )
        else:
            current = piece
    if current:
        output.append(current)
    return output


def _sentence_encoder() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def build_index() -> dict[str, Any]:
    import chromadb

    policies = load_policy_documents()
    indexed_texts = [f"{item['doc_id']}: {item['text']}" for item in policies]
    policy_chunks = [
        recursive_character_chunks(item["text"], CHUNK_SIZE) for item in policies
    ]
    indexed_chunks = [
        recursive_character_chunks(text, CHUNK_SIZE) for text in indexed_texts
    ]
    assert len(policies) == 18
    assert all(len(chunks) == 1 for chunks in policy_chunks)
    assert all(len(chunks) == 1 for chunks in indexed_chunks)

    maximum_policy_length = max(len(item["text"]) for item in policies)
    maximum_indexed_length = max(len(text) for text in indexed_texts)
    assert maximum_policy_length == 130
    assert maximum_indexed_length == 142

    encoder = _sentence_encoder()
    dimension = int(encoder.get_embedding_dimension())
    assert dimension == EXPECTED_DIMENSION
    embeddings = encoder.encode(
        indexed_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    assert embeddings.shape == (len(policies), dimension)
    vector_norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(vector_norms, 1.0, atol=1e-6)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection_names = {
        collection.name if hasattr(collection, "name") else collection
        for collection in client.list_collections()
    }
    if COLLECTION_NAME in collection_names:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    collection.add(
        ids=[item["doc_id"] for item in policies],
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            {"category": item["doc_id"].split("-")[1]} for item in policies
        ],
    )
    assert collection.metadata["hnsw:space"] == "cosine"
    assert collection.count() == len(policies)

    filtered_question = "How long do refunds take?"
    query_vector = encoder.encode(
        [filtered_question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)
    assert query_vector.shape == (1, dimension)
    assert abs(float(np.linalg.norm(query_vector[0])) - 1.0) <= 1e-6
    filtered = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=3,
        where={"category": "RF"},
        include=["documents", "metadatas", "distances"],
    )
    filtered_results = [
        {
            "doc_id": doc_id,
            "text": document,
            "category": metadata["category"],
            "similarity": 1.0 - float(distance),
        }
        for doc_id, document, metadata, distance in zip(
            filtered["ids"][0],
            filtered["documents"][0],
            filtered["metadatas"][0],
            filtered["distances"][0],
        )
    ]
    assert filtered_results
    assert all(item["category"] == "RF" for item in filtered_results)

    return {
        "client": client,
        "collection": collection,
        "encoder": encoder,
        "policies": policies,
        "indexed_texts": indexed_texts,
        "stats": {
            "collection_name": COLLECTION_NAME,
            "collection_count": collection.count(),
            "embedding_model": EMBEDDING_MODEL,
            "vector_dimension": dimension,
            "maximum_vector_norm_error": float(
                np.max(np.abs(vector_norms - 1.0))
            ),
            "maximum_policy_text_length": maximum_policy_length,
            "maximum_indexed_text_length": maximum_indexed_length,
            "policy_chunk_count": sum(map(len, policy_chunks)),
            "indexed_chunk_count": sum(map(len, indexed_chunks)),
            "chunk_size": CHUNK_SIZE,
            "distance_space": collection.metadata["hnsw:space"],
        },
        "filtered_query": {
            "question": filtered_question,
            "category_filter": "RF",
            "results": filtered_results,
        },
    }


def main() -> None:
    index = build_index()
    print(json.dumps(
        {
            "stats": index["stats"],
            "filtered_query": index["filtered_query"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()