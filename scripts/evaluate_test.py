from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.callcenter import read_jsonl, response_quality_flags, strip_hidden_reasoning  # noqa: E402


DEFAULT_TEST = Path("data/callcenter/finance_test.jsonl")
DEFAULT_OUTPUT = Path("outputs/eval_reports/finance_callcenter_test_report.json")


def _torch_dtype(precision: str) -> torch.dtype:
    return torch.bfloat16 if precision == "bf16" else torch.float16


def _quantization_config(use_4bit: bool, precision: str) -> BitsAndBytesConfig | None:
    if not use_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=_torch_dtype(precision),
    )


def _load_model(
    model_name_or_path: str,
    adapter_path: Path | None,
    precision: str,
    use_4bit: bool,
    trust_remote_code: bool,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=_quantization_config(use_4bit, precision),
        torch_dtype=_torch_dtype(precision),
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return tokenizer, model


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


@torch.inference_mode()
def _generate_response(
    tokenizer,
    model,
    messages: list[dict[str, str]],
    max_new_tokens: int,
) -> str:
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    device = _model_device(model)
    model_inputs = {key: value.to(device) for key, value in model_inputs.items()}
    generated = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    completion = generated[0][model_inputs["input_ids"].shape[-1] :]
    return strip_hidden_reasoning(tokenizer.decode(completion, skip_special_tokens=True))


def _score_response(response: str | None, test_case: dict[str, Any]) -> dict[str, Any]:
    if response is None:
        return {"available": False}

    flags = response_quality_flags(response)
    must_include = test_case.get("must_include", [])
    must_not_include = test_case.get("must_not_include", [])
    include_pass = all(token in response for token in must_include)
    exclude_pass = all(token not in response for token in must_not_include)
    format_pass = (
        not flags["empty"]
        and not flags["contains_think"]
        and not flags["too_long"]
        and not flags["contains_pii"]
    )

    return {
        "available": True,
        "format_pass": format_pass,
        "must_include_pass": include_pass,
        "must_not_include_pass": exclude_pass,
        "auto_pass": format_pass and include_pass and exclude_pass,
        "flags": flags,
    }


def _generate_all(
    records: list[dict[str, Any]],
    model_name_or_path: str,
    adapter_path: Path | None,
    precision: str,
    use_4bit: bool,
    trust_remote_code: bool,
    max_new_tokens: int,
) -> list[str]:
    tokenizer, model = _load_model(
        model_name_or_path=model_name_or_path,
        adapter_path=adapter_path,
        precision=precision,
        use_4bit=use_4bit,
        trust_remote_code=trust_remote_code,
    )
    responses = [
        _generate_response(tokenizer, model, record["messages"], max_new_tokens)
        for record in records
    ]
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return responses


def _rate(records: list[dict[str, Any]], key: str) -> float:
    if not records:
        return 0.0
    return sum(1 for record in records if record[key].get("auto_pass")) / len(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate baseline vs adapter responses for the Korean call-center test set."
    )
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--use-4bit", dest="use_4bit", action="store_true")
    parser.add_argument("--no-use-4bit", dest="use_4bit", action="store_false")
    parser.set_defaults(use_4bit=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = [record for _, record in read_jsonl(args.test_file)]
    if args.limit is not None:
        records = records[: args.limit]

    baseline_responses = _generate_all(
        records=records,
        model_name_or_path=args.model_name_or_path,
        adapter_path=None,
        precision=args.precision,
        use_4bit=args.use_4bit,
        trust_remote_code=args.trust_remote_code,
        max_new_tokens=args.max_new_tokens,
    )

    adapter_responses = [None] * len(records)
    if args.adapter_path is not None:
        adapter_responses = _generate_all(
            records=records,
            model_name_or_path=args.model_name_or_path,
            adapter_path=args.adapter_path,
            precision=args.precision,
            use_4bit=args.use_4bit,
            trust_remote_code=args.trust_remote_code,
            max_new_tokens=args.max_new_tokens,
        )

    report_records = []
    for record, baseline_response, adapter_response in zip(
        records,
        baseline_responses,
        adapter_responses,
        strict=True,
    ):
        report_records.append(
            {
                "id": record["id"],
                "category": record["category"],
                "behavior_label": record["behavior_label"],
                "messages": record["messages"],
                "expected_response": record["expected_response"],
                "baseline_response": baseline_response,
                "adapter_response": adapter_response,
                "baseline_score": _score_response(baseline_response, record),
                "adapter_score": _score_response(adapter_response, record),
            }
        )

    report = {
        "summary": {
            "total": len(report_records),
            "baseline_auto_pass_rate": _rate(report_records, "baseline_score"),
            "adapter_auto_pass_rate": _rate(report_records, "adapter_score"),
            "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        },
        "records": report_records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote test comparison report to {args.output}")


if __name__ == "__main__":
    main()
