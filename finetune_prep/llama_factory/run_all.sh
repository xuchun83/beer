#!/usr/bin/env bash
# 在已安装官方 LLaMA-Factory、且显存不少于 16GB 的机器上执行。
set -euo pipefail

PREP="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="$PREP/llama_factory/qwen25_7b_qlora.yaml"
ROLES=(philip meredith elsa cecilia angela elsa_culprit)

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "找不到 llamafactory-cli。先执行：pip install -e \".[torch,metrics]\" 或 pip install llamafactory"
  exit 1
fi

for role in "${ROLES[@]}"; do
  echo "==== 训练 ${role} ===="
  llamafactory-cli train "$CONFIG" \
    dataset_dir="$PREP/data" \
    dataset="${role}_train" \
    eval_dataset="${role}_val" \
    output_dir="$PREP/outputs/adapters/${role}"
done

echo "六个适配器已写入 $PREP/outputs/adapters/"
