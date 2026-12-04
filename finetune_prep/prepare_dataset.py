"""微调前的数据准备。不下载模型，也不启动训练。

读取队员的 finetune/*.jsonl 和 persona/*.txt，检查格式、人设是否一致、
无辜角色有没有把结局写进回答，再按角色划出 train/val。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from roles import DATASET_ROOT, PREP_ROOT, ROLES, forbidden_phrases

VAL_RATIO = 0.1
SEED = 42
MIN_VAL = 12
# 中文大约一字一 token。超过这个长度的样本在 max_length=2048 时可能被截断。
LONG_CHARS = 2800


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path.name} 第 {line_no} 行不是合法 JSON：{exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


def check_messages(row: dict, line_no: int, filename: str) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return f"{filename}:{line_no} 需要恰好 3 条 messages（system/user/assistant）"
    roles = [item.get("role") for item in messages]
    if roles != ["system", "user", "assistant"]:
        return f"{filename}:{line_no} 角色顺序应为 system/user/assistant，实际是 {roles}"
    for item in messages:
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            return f"{filename}:{line_no} 存在空 content"
    return None


def hit_phrases(text: str, phrases: list[str]) -> list[str]:
    return [phrase for phrase in phrases if phrase in text]


def split_rows(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    if len(rows) <= 2:
        return rows, []
    val_count = max(1, round(len(rows) * val_ratio))
    if len(rows) >= 40:
        val_count = max(MIN_VAL, val_count)
    val_count = min(val_count, len(rows) // 5)
    val_index = set(order[:val_count])
    train, val = [], []
    for index, row in enumerate(rows):
        (val if index in val_index else train).append(row)
    return train, val


def prepare_role(role: dict, seed: int) -> dict:
    finetune_path = DATASET_ROOT / "finetune" / role["finetune"]
    persona_path = DATASET_ROOT / "persona" / role["persona"]
    if not finetune_path.exists():
        raise SystemExit(f"缺少微调数据：{finetune_path}")
    if not persona_path.exists():
        raise SystemExit(f"缺少人设：{persona_path}")

    persona = normalize(persona_path.read_text(encoding="utf-8"))
    raw_rows = read_jsonl(finetune_path)
    errors = []
    persona_mismatch = 0
    long_rows = 0
    empty_answer = 0
    seen_pairs: set[tuple[str, str]] = set()
    duplicate = 0
    kept = []
    quarantine = []
    phrases = forbidden_phrases(role["id"])

    for line_no, row in enumerate(raw_rows, start=1):
        problem = check_messages(row, line_no, role["finetune"])
        if problem:
            errors.append(problem)
            continue
        system = normalize(row["messages"][0]["content"])
        user = row["messages"][1]["content"].strip()
        assistant = row["messages"][2]["content"].strip()
        if system != persona:
            persona_mismatch += 1
        if not assistant:
            empty_answer += 1
            continue
        pair = (user, assistant)
        if pair in seen_pairs:
            duplicate += 1
            continue
        seen_pairs.add(pair)
        full_chars = sum(len(item["content"]) for item in row["messages"])
        if full_chars > LONG_CHARS:
            long_rows += 1
        leaked = hit_phrases(assistant, phrases)
        if leaked:
            quarantine.append(
                {
                    "role_id": role["id"],
                    "line_no": line_no,
                    "phrases": leaked,
                    "user": user,
                    "assistant": assistant,
                }
            )
            continue
        kept.append(row)

    train_rows, val_rows = split_rows(kept, VAL_RATIO, seed)
    split_dir = PREP_ROOT / "data" / "splits" / role["id"]
    write_jsonl(split_dir / "train.jsonl", train_rows)
    write_jsonl(split_dir / "val.jsonl", val_rows)

    assistant_lengths = [len(row["messages"][2]["content"]) for row in kept]
    avg_answer = round(sum(assistant_lengths) / len(assistant_lengths), 1) if assistant_lengths else 0
    return {
        "id": role["id"],
        "name": role["name"],
        "stage": role["stage"],
        "source_rows": len(raw_rows),
        "schema_errors": errors,
        "persona_mismatch": persona_mismatch,
        "duplicate_dropped": duplicate,
        "empty_answer_dropped": empty_answer,
        "quarantine": len(quarantine),
        "quarantine_items": quarantine,
        "long_rows": long_rows,
        "train": len(train_rows),
        "val": len(val_rows),
        "avg_answer_chars": avg_answer,
    }


def render_markdown(reports: list[dict]) -> str:
    lines = [
        "# 微调数据检查",
        "",
        "本文件由 `prepare_dataset.py` 生成。训练脚本只读取 `data/splits/`，不直接读取原始 JSONL。",
        "",
        "| 角色 | 原始条数 | 训练 | 验证 | 重复剔除 | 泄密隔离 | 人设不一致 | 可能超长 | 回答平均字数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        lines.append(
            "| {name} | {source_rows} | {train} | {val} | {duplicate_dropped} | {quarantine} | {persona_mismatch} | {long_rows} | {avg_answer_chars} |".format(
                **report
            )
        )
    lines.append("")
    schema_errors = [error for report in reports for error in report["schema_errors"]]
    if schema_errors:
        lines.append("## 格式错误")
        lines.append("")
        lines.extend(f"- {error}" for error in schema_errors[:30])
        lines.append("")
    leaked = [item for report in reports for item in report["quarantine_items"]]
    if leaked:
        lines.append("## 已从训练集隔离的回答")
        lines.append("")
        for item in leaked[:40]:
            lines.append(
                f"- `{item['role_id']}` 第 {item['line_no']} 行，命中 {'、'.join(item['phrases'])}。问：{item['user']}"
            )
        lines.append("")
    else:
        lines.append("无辜角色的回答里没有扫到结局关键词，六份数据都可以进入训练。")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="检查并划分微调数据，不加载模型。")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not DATASET_ROOT.exists():
        raise SystemExit(f"找不到队员数据集：{DATASET_ROOT}")

    reports = [prepare_role(role, args.seed) for role in ROLES]
    quarantine = [item for report in reports for item in report["quarantine_items"]]
    quarantine_path = PREP_ROOT / "data" / "quarantine.jsonl"
    write_jsonl(quarantine_path, quarantine)

    public_reports = []
    for report in reports:
        copied = dict(report)
        copied.pop("quarantine_items")
        copied.pop("schema_errors")
        public_reports.append(copied)
    manifest = {
        "dataset": str(DATASET_ROOT),
        "val_ratio": VAL_RATIO,
        "seed": args.seed,
        "roles": public_reports,
        "schema_error_count": sum(len(report["schema_errors"]) for report in reports),
        "quarantine_count": len(quarantine),
    }
    data_dir = PREP_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (data_dir / "audit_report.md").write_text(render_markdown(reports), encoding="utf-8")

    print(render_markdown(reports))
    error_count = manifest["schema_error_count"]
    if error_count:
        raise SystemExit(f"有 {error_count} 条格式错误，划分结果不能直接开训。")
    totals = Counter()
    for report in reports:
        totals["train"] += report["train"]
        totals["val"] += report["val"]
    print(f"已写出训练 {totals['train']} 条、验证 {totals['val']} 条到 finetune_prep/data/splits/")


if __name__ == "__main__":
    main()
