from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.callcenter import (
    ValidationIssue,
    read_jsonl,
    validate_sft_record,
    validate_test_record,
)  # noqa: E402


DEFAULT_SFT_FILES = (
    Path("data/callcenter/finance_train.jsonl"),
    Path("data/callcenter/finance_eval.jsonl"),
)
DEFAULT_TEST_FILES = (Path("data/callcenter/finance_test.jsonl"),)


def _validate_file(path: Path, kind: str) -> list[ValidationIssue]:
    validator = validate_sft_record if kind == "sft" else validate_test_record
    issues = []
    for line_number, record in read_jsonl(path):
        issues.extend(validator(path, line_number, record))
    return issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Korean financial call-center train, eval, and test JSONL files."
    )
    parser.add_argument("--sft", type=Path, nargs="*", default=list(DEFAULT_SFT_FILES))
    parser.add_argument("--test", type=Path, nargs="*", default=list(DEFAULT_TEST_FILES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_issues = []

    for path in args.sft:
        all_issues.extend(_validate_file(path, "sft"))
    for path in args.test:
        all_issues.extend(_validate_file(path, "test"))

    if all_issues:
        for issue in all_issues:
            print(issue.format())
        raise SystemExit(1)

    checked = len(args.sft) + len(args.test)
    print(f"Validation passed for {checked} file(s).")


if __name__ == "__main__":
    main()
