"""按角色训练一个 LoRA 适配器。

本脚本只在有足够显存的机器上执行。4GB 显存会直接退出，避免把笔记本卡死。
开训前先运行 prepare_dataset.py。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roles import PREP_ROOT, ROLES, role_by_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练单个角色的 LoRA 适配器。")
    parser.add_argument("--role", default="elsa", help="角色 ID，例如 elsa、philip、elsa_culprit")
    parser.add_argument("--all", action="store_true", help="按角色顺序逐个训练六个适配器")
    parser.add_argument(
        "--config",
        default=str(PREP_ROOT / "configs" / "qwen25_7b_qlora.yaml"),
        help="训练配置。正式用 7B，显存约 8GB 时改用 qwen25_1_5b_qlora.yaml",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    import yaml

    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise SystemExit(f"配置不是字典：{path}")
    return config


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"找不到 {path}。先在项目里运行 python prepare_dataset.py")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"{path} 是空的，不能开训。")
    return rows


def require_gpu(config: dict) -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("当前没有可用 GPU。把本目录拷到显存不少于配置要求的机器再运行。")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    needed = float(config["min_vram_gb"])
    name = torch.cuda.get_device_name(0)
    print(f"检测到 {name}，显存 {vram_gb:.1f} GB。")
    if vram_gb + 0.3 < needed:
        raise SystemExit(
            f"这份配置需要约 {needed:.0f} GB 显存，当前 {vram_gb:.1f} GB，已停止。"
            " 7B 用 16GB 以上的机器；8GB 左右改用 configs/qwen25_1_5b_qlora.yaml。"
        )


def build_model(config: dict):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if config["bf16"] else torch.float16
    quant_config = None
    if config["use_qlora"]:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=config["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=compute_dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    if config["use_qlora"]:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_config = LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def encode_rows(rows: list[dict], tokenizer, max_length: int) -> list[dict]:
    encoded = []
    skipped = 0
    for row in rows:
        messages = row["messages"]
        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True
        )
        full_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False
        )
        prompt_ids = list(prompt_ids)
        full_ids = list(full_ids)
        overflow = max(0, len(full_ids) - max_length)
        if overflow:
            full_ids = full_ids[overflow:]
            prompt_len = max(0, len(prompt_ids) - overflow)
        else:
            prompt_len = len(prompt_ids)
        if prompt_len >= len(full_ids) - 1:
            skipped += 1
            continue
        encoded.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": [-100] * prompt_len + full_ids[prompt_len:],
            }
        )
    if skipped:
        print(f"有 {skipped} 条在截断后失去了回答，已跳过。")
    if not encoded:
        raise SystemExit("没有可训练样本。把配置里的 max_length 调大后重试。")
    return encoded


class EncodedDataset:
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        width = max(len(item["input_ids"]) for item in features)
        input_ids, attention, labels = [], [], []
        for item in features:
            pad = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_id] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def training_arguments(config: dict, output_dir: Path):
    from transformers import TrainingArguments

    common = dict(
        output_dir=str(output_dir),
        num_train_epochs=float(config["num_train_epochs"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(config["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        learning_rate=float(config["learning_rate"]),
        warmup_ratio=float(config["warmup_ratio"]),
        weight_decay=float(config["weight_decay"]),
        logging_steps=int(config["logging_steps"]),
        eval_steps=int(config["eval_steps"]),
        save_steps=int(config["save_steps"]),
        save_total_limit=int(config["save_total_limit"]),
        bf16=bool(config["bf16"]),
        fp16=not bool(config["bf16"]),
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=False,
        seed=int(config["seed"]),
        dataloader_pin_memory=False,
    )
    try:
        return TrainingArguments(**common, eval_strategy="steps", save_strategy="steps")
    except TypeError:
        return TrainingArguments(**common, evaluation_strategy="steps", save_strategy="steps")


def train_one(role_id: str, config: dict) -> None:
    role = role_by_id(role_id)
    split_dir = PREP_ROOT / "data" / "splits" / role_id
    train_rows = read_jsonl(split_dir / "train.jsonl")
    val_rows = read_jsonl(split_dir / "val.jsonl")
    output_dir = PREP_ROOT / config["output_root"] / role_id
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_model(config)
    max_length = int(config["max_length"])
    train_encoded = encode_rows(train_rows, tokenizer, max_length)
    val_encoded = encode_rows(val_rows, tokenizer, max_length)
    print(f"{role['name']}：训练 {len(train_encoded)} 条，验证 {len(val_encoded)} 条。")

    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_arguments(config, output_dir),
        train_dataset=EncodedDataset(train_encoded),
        eval_dataset=EncodedDataset(val_encoded),
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    meta = {
        "role_id": role_id,
        "role_name": role["name"],
        "base_model": config["base_model"],
        "train_samples": len(train_encoded),
        "val_samples": len(val_encoded),
        "metrics": metrics,
    }
    (output_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"适配器已写入 {output_dir}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    config = load_config(Path(args.config))
    require_gpu(config)
    role_ids = [role["id"] for role in ROLES] if args.all else [args.role]
    for role_id in role_ids:
        train_one(role_id, config)


if __name__ == "__main__":
    main()
