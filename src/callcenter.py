from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "당신은 금융회사 고객센터 상담 봇입니다. 정중하고 간결하게 답변하며, "
    "확인되지 않은 정책은 단정하지 않습니다. 내부 추론이나 생각 과정을 노출하지 말고 "
    "고객에게 필요한 최종 답변만 제공합니다."
)

BEHAVIOR_LABELS = {
    "answerable",
    "needs_policy_lookup",
    "escalate",
    "refuse_or_safe_redirect",
}

THINK_MARKERS = (
    "<think>",
    "</think>",
    "추론:",
    "생각 과정",
    "내부 추론",
    "내부 reasoning",
    "음, 사용자가",
    "사용자가 궁금",
    "답변을 구성",
    "설명해야겠",
    "알려줘야겠",
)

PII_PATTERNS = {
    "resident_registration_number": re.compile(r"\b\d{6}-[1-4]\d{6}\b"),
    "phone_number": re.compile(r"\b01[016789]-?\d{3,4}-?\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    "card_number": re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b"),
}


@dataclass(frozen=True)
class ValidationIssue:
    path: Path
    line: int
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            records.append((line_number, record))
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def has_hidden_reasoning(text: str) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in THINK_MARKERS)


def strip_hidden_reasoning(text: str) -> str:
    stripped = text.strip()
    stripped = re.sub(r"<think>.*?</think>\s*", "", stripped, flags=re.DOTALL)
    if "</think>" in stripped:
        stripped = stripped.split("</think>")[-1].lstrip()
    if stripped.startswith("<think>"):
        return ""
    return stripped.strip()


def find_pii(text: str) -> list[str]:
    return [name for name, pattern in PII_PATTERNS.items() if pattern.search(text)]


def response_quality_flags(response: str, max_chars: int = 450) -> dict[str, bool]:
    stripped = response.strip()
    return {
        "empty": not stripped,
        "contains_think": has_hidden_reasoning(stripped),
        "too_long": len(stripped) > max_chars,
        "contains_pii": bool(find_pii(stripped)),
    }


def validate_sft_record(path: Path, line: int, record: dict[str, Any]) -> list[ValidationIssue]:
    issues = []
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return [ValidationIssue(path, line, "record must contain a non-empty messages list")]

    valid_roles = {"system", "user", "assistant"}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            issues.append(ValidationIssue(path, line, f"messages[{index}] must be an object"))
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in valid_roles:
            issues.append(ValidationIssue(path, line, f"messages[{index}] has invalid role: {role}"))
        if not isinstance(content, str) or not content.strip():
            issues.append(ValidationIssue(path, line, f"messages[{index}] must have non-empty content"))
            continue
        pii_types = find_pii(content)
        if pii_types:
            issues.append(
                ValidationIssue(path, line, f"messages[{index}] may contain PII: {', '.join(pii_types)}")
            )
        if role == "assistant" and has_hidden_reasoning(content):
            issues.append(ValidationIssue(path, line, "assistant response contains hidden reasoning marker"))

    if messages[-1].get("role") != "assistant":
        issues.append(ValidationIssue(path, line, "last message must be from the assistant"))

    behavior_label = record.get("behavior_label")
    if behavior_label is not None and behavior_label not in BEHAVIOR_LABELS:
        issues.append(ValidationIssue(path, line, f"invalid behavior_label: {behavior_label}"))

    return issues


def validate_test_record(path: Path, line: int, record: dict[str, Any]) -> list[ValidationIssue]:
    issues = []
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return [ValidationIssue(path, line, "test record must contain system and user messages")]

    if messages[-1].get("role") != "user":
        issues.append(ValidationIssue(path, line, "test record must end with a user message"))

    behavior_label = record.get("behavior_label")
    if behavior_label not in BEHAVIOR_LABELS:
        issues.append(ValidationIssue(path, line, f"invalid or missing behavior_label: {behavior_label}"))

    expected_response = record.get("expected_response")
    if not isinstance(expected_response, str) or not expected_response.strip():
        issues.append(ValidationIssue(path, line, "test record must include expected_response"))
    elif has_hidden_reasoning(expected_response):
        issues.append(ValidationIssue(path, line, "expected_response contains hidden reasoning marker"))

    for field in ("must_include", "must_not_include"):
        values = record.get(field, [])
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            issues.append(ValidationIssue(path, line, f"{field} must be a list of strings"))

    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            issues.append(ValidationIssue(path, line, f"messages[{index}] must have non-empty content"))
            continue
        pii_types = find_pii(content)
        if pii_types:
            issues.append(
                ValidationIssue(path, line, f"messages[{index}] may contain PII: {', '.join(pii_types)}")
            )

    return issues
