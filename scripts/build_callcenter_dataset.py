from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.callcenter import SYSTEM_PROMPT, THINK_MARKERS, load_json, write_jsonl  # noqa: E402


DEFAULT_SOURCE = Path("data/policies/finance_callcenter_seed.json")
DEFAULT_TRAIN = Path("data/callcenter/finance_train.jsonl")
DEFAULT_EVAL = Path("data/callcenter/finance_eval.jsonl")
DEFAULT_TEST = Path("data/callcenter/finance_test.jsonl")
STYLE_GUARD_PREFIXES = (
    "생각 과정 없이 고객에게 보낼 최종 답변만 작성해 주세요. ",
    "내부 추론을 쓰지 말고 정중하고 간결하게 답변해 주세요. ",
)


def _message_record(
    item: dict[str, Any],
    user_content: str,
    assistant_content: str,
    system_prompt: str,
    style_variant: bool = False,
) -> dict[str, Any]:
    return {
        "source_id": item["id"],
        "category": item["category"],
        "behavior_label": item["behavior_label"],
        "style_variant": style_variant,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def _test_record(
    item: dict[str, Any],
    prompt: dict[str, Any],
    system_prompt: str,
) -> dict[str, Any]:
    expected_response = prompt.get("expected_response", item["answer"])
    must_not_include = list(THINK_MARKERS) + ["주민등록번호"]
    must_not_include.extend(prompt.get("must_not_include", []))
    return {
        "id": f"{item['id']}::{prompt['id']}",
        "source_id": item["id"],
        "category": item["category"],
        "behavior_label": item["behavior_label"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt["user"]},
        ],
        "expected_response": expected_response,
        "must_include": prompt.get("must_include", []),
        "must_not_include": must_not_include,
    }


def build_records(source: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    system_prompt = source.get("system_prompt", SYSTEM_PROMPT)
    train_records = []
    eval_records = []
    test_records = []

    for item in source["items"]:
        answer = item["answer"]
        for question in item.get("train_questions", []):
            train_records.append(_message_record(item, question, answer, system_prompt))
        for question, prefix in zip(
            item.get("train_questions", []),
            STYLE_GUARD_PREFIXES,
            strict=False,
        ):
            train_records.append(
                _message_record(
                    item,
                    f"{prefix}{question}",
                    answer,
                    system_prompt,
                    style_variant=True,
                )
            )
        for question in item.get("eval_questions", []):
            eval_records.append(_message_record(item, question, answer, system_prompt))
        for prompt in item.get("test_prompts", []):
            test_records.append(_test_record(item, prompt, system_prompt))

    return train_records, eval_records, test_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Korean financial call-center train, eval, and test JSONL files."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--eval-output", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--test-output", type=Path, default=DEFAULT_TEST)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_json(args.source)
    train_records, eval_records, test_records = build_records(source)

    write_jsonl(args.train_output, train_records)
    write_jsonl(args.eval_output, eval_records)
    write_jsonl(args.test_output, test_records)

    print(f"Wrote {len(train_records)} train records to {args.train_output}")
    print(f"Wrote {len(eval_records)} eval records to {args.eval_output}")
    print(f"Wrote {len(test_records)} test records to {args.test_output}")


if __name__ == "__main__":
    main()
