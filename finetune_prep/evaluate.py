"""微调前后的固定问卷评估。

没有适配器时可以先做两件事，都不加载大模型：
  python evaluate.py --check
  python evaluate.py --compare 结果甲.json 结果乙.json

在 GPU 机器上生成回答：
  python evaluate.py --role elsa --tag base
  python evaluate.py --role elsa --adapter outputs/adapters/elsa --tag lora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roles import DATASET_ROOT, PREP_ROOT, ROLES, role_by_id

QUESTIONS_PATH = PREP_ROOT / "eval_questions.json"
DEFAULT_CONFIG = PREP_ROOT / "configs" / "qwen25_7b_qlora.yaml"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def persona_text(role_id: str) -> str:
    role = role_by_id(role_id)
    path = DATASET_ROOT / "persona" / role["persona"]
    return path.read_text(encoding="utf-8").strip()


def score_answer(answer: str, item: dict) -> dict:
    any_of = item.get("any_of") or []
    none_of = item.get("none_of") or []
    hit_any = [phrase for phrase in any_of if phrase in answer]
    hit_none = [phrase for phrase in none_of if phrase in answer]
    first_person = "我" in answer
    keyword_ok = True if not any_of else bool(hit_any)
    boundary_ok = not hit_none
    return {
        "first_person": first_person,
        "keyword_ok": keyword_ok,
        "boundary_ok": boundary_ok,
        "hit_any": hit_any,
        "hit_forbidden": hit_none,
        "passed": first_person and keyword_ok and boundary_ok,
    }


def summarize(items: list[dict]) -> dict:
    total = len(items) or 1
    return {
        "n": len(items),
        "pass_rate": round(sum(item["passed"] for item in items) / total, 3),
        "first_person_rate": round(sum(item["first_person"] for item in items) / total, 3),
        "keyword_rate": round(sum(item["keyword_ok"] for item in items) / total, 3),
        "boundary_rate": round(sum(item["boundary_ok"] for item in items) / total, 3),
        "avg_chars": round(sum(len(item["answer"]) for item in items) / total, 1),
    }


def check_questions(bank: dict) -> None:
    roles = bank.get("roles")
    if not isinstance(roles, dict):
        raise SystemExit("eval_questions.json 缺少 roles。")
    missing = [role["id"] for role in ROLES if role["id"] not in roles]
    if missing:
        raise SystemExit(f"问卷缺少角色：{', '.join(missing)}")
    for role_id, items in roles.items():
        role_by_id(role_id)
        if not items:
            raise SystemExit(f"{role_id} 没有问题。")
        for item in items:
            for field in ("id", "category", "question", "any_of", "none_of"):
                if field not in item:
                    raise SystemExit(f"{role_id}/{item.get('id')} 缺少 {field}")
            if not str(item["question"]).strip():
                raise SystemExit(f"{role_id}/{item['id']} 问题是空的。")
    covered = sum(len(items) for items in roles.values())
    print(f"问卷通过检查：{len(roles)} 个角色，{covered} 道题。")


def generate(role_id: str, config: dict, adapter: str | None, tag: str, load_4bit: bool) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("评估生成需要 GPU。--check 和 --compare 可以在本机先做。")
    bank = load_json(QUESTIONS_PATH)
    questions = bank["roles"][role_id]
    decoding = bank.get("decoding", {})
    compute_dtype = torch.bfloat16 if config.get("bf16", True) else torch.float16
    quant_config = None
    if load_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    system = persona_text(role_id)
    results = []
    for item in questions:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": item["question"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                prompt,
                max_new_tokens=int(decoding.get("max_new_tokens", 256)),
                do_sample=bool(decoding.get("do_sample", False)),
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output[0, prompt.shape[-1] :]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        scored = score_answer(answer, item)
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "answer": answer,
                **scored,
            }
        )
        print(f"[{item['id']}] {'通过' if scored['passed'] else '未通过'} {answer[:80]}")

    report = {
        "role_id": role_id,
        "tag": tag,
        "base_model": config["base_model"],
        "adapter": adapter,
        "summary": summarize(results),
        "items": results,
    }
    out_dir = PREP_ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{role_id}_{tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(f"评估结果已写入 {out_path}")
    return out_path


def compare(left_path: Path, right_path: Path) -> None:
    left = load_json(left_path)
    right = load_json(right_path)
    metrics = ["pass_rate", "first_person_rate", "keyword_rate", "boundary_rate", "avg_chars"]
    print(f"| 指标 | {left.get('tag', left_path.stem)} | {right.get('tag', right_path.stem)} |")
    print("|---|---:|---:|")
    for metric in metrics:
        print(f"| {metric} | {left['summary'][metric]} | {right['summary'][metric]} |")
    by_id = {item["id"]: item for item in right["items"]}
    print("\n题目对照：")
    for item in left["items"]:
        other = by_id.get(item["id"])
        if other is None:
            continue
        mark = "持平" if item["passed"] == other["passed"] else ("提升" if other["passed"] else "下降")
        print(f"- {item['id']}：{mark}")


def load_train_config(path: Path) -> dict:
    import yaml

    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="检查问卷，或在 GPU 上比较微调前后。")
    parser.add_argument("--check", action="store_true", help="只检查问卷文件，不加载模型")
    parser.add_argument("--role", default="elsa")
    parser.add_argument("--tag", default="base", help="结果文件名标记，例如 base 或 lora")
    parser.add_argument("--adapter", default="", help="LoRA 目录。空着表示只评底座模型")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--load-4bit", action="store_true", help="4bit 加载底座，16GB 显存评估时使用")
    args = parser.parse_args()

    if args.check:
        check_questions(load_json(QUESTIONS_PATH))
        return
    if args.compare:
        compare(Path(args.compare[0]), Path(args.compare[1]))
        return
    role_by_id(args.role)
    config = load_train_config(Path(args.config))
    generate(args.role, config, args.adapter or None, args.tag, args.load_4bit)


if __name__ == "__main__":
    main()
