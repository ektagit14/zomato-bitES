"""Prompt-based ticket triage evaluation with an offline deterministic fallback."""

from __future__ import annotations

import importlib.util
import json
import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
TICKETS_PATH = ROOT / "data" / "tickets.csv"
ZERO_SHOT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_SHOT_PATH = ROOT / "prompts" / "triage_few_shot.txt"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

CATEGORIES = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)

_STUB_TERMS = {
    "delivery_delay": (
        "late",
        "delay",
        "increasing",
        "after an hour",
        "not arrived",
        "not reached",
        "waiting for",
        "where is my order",
        "still not",
    ),
    "refund": (
        "refund",
        "reimbursement",
        "money back",
        "reimburse",
        "not received",
    ),
    "wrong_item": (
        "wrong",
        "different",
        "missing",
        "someone else",
        "incorrect",
        "not what i ordered",
    ),
    "payment_failure": (
        "payment",
        "charged",
        "deducted",
        "declined",
        "debited",
        "upi",
        "wallet",
        "order failed",
        "transaction",
    ),
    "food_quality": (
        "bad",
        "smelled",
        "hair",
        "soggy",
        "undercooked",
        "cold",
        "stale",
        "quality",
        "tasted",
        "spoiled",
        "rotten",
    ),
    "account": (
        "account",
        "login",
        "log in",
        "otp",
        "password",
        "phone number",
        "saved address",
        "delete",
        "profile",
        "sign in",
    ),
}


def _cached_qwen_path() -> Path | None:
    """Return a local Qwen snapshot only when Transformers and its weights exist."""
    if (
        importlib.util.find_spec("transformers") is None
        or importlib.util.find_spec("torch") is None
    ):
        return None

    cache_roots: list[Path] = []
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(variable)
        if value:
            cache_roots.append(Path(value).expanduser())
    hf_home = os.environ.get("HF_HOME")
    cache_roots.append(
        Path(hf_home).expanduser() / "hub"
        if hf_home
        else Path.home() / ".cache" / "huggingface" / "hub"
    )

    repository = "models--Qwen--Qwen2.5-0.5B-Instruct"
    for cache_root in dict.fromkeys(cache_roots):
        snapshots = cache_root / repository / "snapshots"
        if not snapshots.is_dir():
            continue
        for snapshot in sorted(
            snapshots.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True
        ):
            has_config = (snapshot / "config.json").is_file()
            has_weights = (
                (snapshot / "model.safetensors").is_file()
                or (snapshot / "pytorch_model.bin").is_file()
                or any(snapshot.glob("model-*.safetensors"))
                or any(snapshot.glob("pytorch_model-*.bin"))
            )
            if has_config and has_weights:
                return snapshot
    return None


@lru_cache(maxsize=1)
def _load_local_qwen() -> tuple[Any, Any] | None:
    model_path = _cached_qwen_path()
    if model_path is None:
        return None

    transformers = import_module("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True
    )
    model.to("cpu")
    model.eval()
    return tokenizer, model


def _backend_name() -> str:
    return "local Qwen 2.5 0.5B Instruct" if _cached_qwen_path() else "deterministic rule-based stub"


def local_qwen_available() -> bool:
    return _cached_qwen_path() is not None


def generate_local_text(prompt: str) -> str | None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    local_model = _load_local_qwen()
    if local_model is None:
        return None
    tokenizer, model = local_model
    return _generate_qwen_output(None, prompt, tokenizer, model)


def _stub_category(text: str) -> str:
    normalized = text.casefold()
    scores = {
        category: sum(term in normalized for term in terms)
        for category, terms in _STUB_TERMS.items()
    }
    highest_score = max(scores.values())
    if highest_score == 0:
        return "unclassified"
    return next(
        category for category in CATEGORIES if scores[category] == highest_score
    )


def _generate_stub_output(text: str) -> str:
    return json.dumps({"category": _stub_category(text)})


def _generate_qwen_output(
    text: str | None, prompt: str, tokenizer: Any, model: Any
) -> str:
    import torch

    if text is None:
        rendered_prompt = prompt
    elif "{ticket_text}" in prompt:
        rendered_prompt = prompt.replace("{ticket_text}", text)
    else:
        rendered_prompt = f"{prompt.rstrip()}\n\nTicket text:\n{text}"
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": rendered_prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=32)
    return tokenizer.decode(generated[0, input_length:], skip_special_tokens=True)


def _parse_category(raw_output: str) -> str | None:
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"category"}
        or payload["category"] not in CATEGORIES
    ):
        return None
    return payload["category"]


def classify_ticket(text: str, prompt: str) -> str | None:
    """Return a validated category, or None when generated output is invalid."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    local_model = _load_local_qwen()
    if local_model is None:
        raw_output = _generate_stub_output(text)
    else:
        tokenizer, model = local_model
        raw_output = _generate_qwen_output(text, prompt, tokenizer, model)
    return _parse_category(raw_output)


def _few_shot_examples(prompt: str) -> list[dict[str, str]]:
    examples = []
    for line in prompt.splitlines():
        candidate = line.strip()
        if candidate.startswith('{"text":'):
            value = json.loads(candidate)
            if (
                isinstance(value, dict)
                and set(value) == {"text", "category"}
                and isinstance(value["text"], str)
                and isinstance(value["category"], str)
            ):
                examples.append(value)
    return examples


def _validate_prompt_contract(prompt: str) -> None:
    required_sections = (
        "Role:",
        "Task:",
        "Allowed categories:",
        "Constraints:",
        "JSON",
        "{ticket_text}",
    )
    assert all(section in prompt for section in required_sections)
    assert all(category in prompt for category in CATEGORIES)


def _validate_examples(tickets: pd.DataFrame, evaluation: pd.DataFrame, prompt: str) -> None:
    examples = _few_shot_examples(prompt)
    evaluation_texts = set(evaluation["text"])
    distinct_category_texts = tickets.drop_duplicates("text")
    labels_by_text = distinct_category_texts.set_index("text")["category"].to_dict()

    assert len(examples) == len(CATEGORIES)
    assert {example["category"] for example in examples} == set(CATEGORIES)
    assert len({example["text"] for example in examples}) == len(CATEGORIES)
    assert all(example["text"] not in evaluation_texts for example in examples)
    assert all(
        labels_by_text.get(example["text"]) == example["category"]
        for example in examples
    )

    for category in CATEGORIES:
        available_texts = set(
            tickets.loc[tickets["category"].eq(category), "text"]
        ) - evaluation_texts
        assert len(available_texts) >= 11
        assert sum(example["category"] == category for example in examples) == 1


def _evaluate(
    tickets: pd.DataFrame, prompt: str
) -> dict[str, Any]:
    actual = tickets["category"].tolist()
    predicted: list[str] = []
    invalid_count = 0
    for text in tickets["text"]:
        category = classify_ticket(text, prompt)
        if category is None:
            invalid_count += 1
            predicted.append("__invalid__")
        else:
            predicted.append(category)

    precision, recall, _, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=list(CATEGORIES),
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=list(CATEGORIES))
    accuracy = sum(
        expected == received for expected, received in zip(actual, predicted)
    ) / len(actual)
    return {
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_count / len(actual),
        "precision": precision,
        "recall": recall,
        "support": support,
        "confusion_matrix": matrix,
    }


def _metrics_markdown(name: str, metrics: dict[str, Any]) -> str:
    lines = [
        f"### {name}",
        "",
        f"- Accuracy: **{metrics['accuracy']:.4f}**",
        f"- Invalid outputs: **{metrics['invalid_count']} / 100 "
        f"({metrics['invalid_rate']:.4%})**",
        "- Invalid outputs count as incorrect for accuracy; they are not assigned "
        "to a category in the 6x6 confusion matrix.",
        "",
        "| Category | Precision | Recall | Support |",
        "|---|---:|---:|---:|",
    ]
    for index, category in enumerate(CATEGORIES):
        lines.append(
            f"| {category} | {metrics['precision'][index]:.4f} "
            f"| {metrics['recall'][index]:.4f} | {metrics['support'][index]} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrix (rows = true category; columns = predicted category):",
            "",
            "| True / Predicted | "
            + " | ".join(CATEGORIES)
            + " |",
            "|---|"
            + "---:|" * len(CATEGORIES),
        ]
    )
    for index, category in enumerate(CATEGORIES):
        values = " | ".join(
            str(int(value)) for value in metrics["confusion_matrix"][index]
        )
        lines.append(f"| {category} | {values} |")
    return "\n".join(lines)


def run() -> None:
    tickets = pd.read_csv(TICKETS_PATH)
    assert {"ticket_id", "text", "category"}.issubset(tickets.columns)
    assert tickets["category"].isin(CATEGORIES).all()

    evaluation = tickets.sample(100, random_state=42).reset_index(drop=True)
    assert len(evaluation) == 100
    zero_shot_prompt = ZERO_SHOT_PATH.read_text(encoding="utf-8")
    few_shot_prompt = FEW_SHOT_PATH.read_text(encoding="utf-8")
    _validate_prompt_contract(zero_shot_prompt)
    _validate_prompt_contract(few_shot_prompt)
    _validate_examples(tickets, evaluation, few_shot_prompt)
    assert _parse_category('{"category": "account"}') == "account"
    assert _parse_category('{"category": "other"}') is None
    assert _parse_category("not JSON") is None

    model_path = _cached_qwen_path()
    if model_path is None:
        if importlib.util.find_spec("transformers") is None:
            model_status = "Transformers is not installed and Qwen weights are not cached."
        else:
            model_status = "No local cached Qwen weights were found."
    else:
        model_status = f"Local Qwen weights found at `{model_path}`."

    zero_shot = _evaluate(evaluation, zero_shot_prompt)
    few_shot = _evaluate(evaluation, few_shot_prompt)
    assert zero_shot["confusion_matrix"].shape == (6, 6)
    assert few_shot["confusion_matrix"].shape == (6, 6)

    examples = _few_shot_examples(few_shot_prompt)
    report = [
        "# Part D — Support Assistant: Ticket Triage",
        "",
        "## Evaluation setup",
        "",
        f"- Backend used: **{_backend_name()}**.",
        f"- Hugging Face model considered: `{MODEL_ID}`; model loading is local-only "
        "and no paid service or download is used.",
        f"- {model_status} When local weights are unavailable, evaluation uses "
        "the deterministic keyword stub.",
        "- Both prompts use the identical 100 rows from "
        "`tickets.sample(100, random_state=42)`.",
        f"- The few-shot prompt has six examples, one per class; all {len(examples)} "
        "example texts are absent from the evaluation text set.",
        "",
        "## Zero-shot results",
        "",
        _metrics_markdown("Zero-shot prompt", zero_shot),
        "",
        "## Few-shot results",
        "",
        _metrics_markdown("Few-shot prompt", few_shot),
        "",
        "## Prompt comparison",
        "",
        "The six disjoint examples are present in the few-shot template, but the "
        "fallback classifier is a deterministic rules-based stub and does not "
        "condition its decisions on prompt wording. Consequently, both prompts "
        "produce identical predictions and metrics in this run; these results "
        "measure the stub, not a few-shot improvement from an instruction model.",
        "",
    ]
    report_text = "\n".join(report)
    if REPORT_PATH.exists():
        existing_report = REPORT_PATH.read_text(encoding="utf-8")
        retrieval_heading = (
            "## Part D Tasks 2–4: Retrieval, Grounding and Similarity Guardrail"
        )
        if retrieval_heading in existing_report:
            retrieval_section = existing_report.split(retrieval_heading, 1)[1]
            report_text = (
                f"{report_text.rstrip()}\n\n{retrieval_heading}"
                f"{retrieval_section}"
            )
    REPORT_PATH.write_text(report_text.rstrip() + "\n", encoding="utf-8")
    print(f"Backend: {_backend_name()}")
    print(f"Sample rows: {len(evaluation)}")
    print(f"Zero-shot accuracy: {zero_shot['accuracy']:.4f}")
    print(f"Few-shot accuracy: {few_shot['accuracy']:.4f}")
    print(f"Report written: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
