# 微调前准备

这里的脚本把队员的对话数据整理成可训练的形式，并准备好 LoRA 训练和评估。本机只做到开训之前：不下载模型，不启动训练。

## 已经固定的约定

- 底座模型：`Qwen/Qwen2.5-7B-Instruct`
- 一个角色一个 LoRA。爱莎无辜版是 `elsa`，认罪版是 `elsa_culprit`
- 角色 ID 与《接口契约》一致：`philip` / `meredith` / `elsa` / `cecilia` / `angela` / `elsa_culprit`
- 训练样本只学习 assistant 的回答，system 和 user 的 loss 被遮住
- 评估用同一份问卷、贪心解码，方便比较微调前后

## 本机现在执行

```bash
cd finetune_prep
python prepare_dataset.py
python evaluate.py --check
```

`prepare_dataset.py` 会：

1. 检查每条数据是 system / user / assistant 三条消息
2. 核对 JSONL 里的 system 是否与 `persona/*.txt` 一致
3. 去掉重复问答
4. 把无辜角色回答里出现结局关键词的样本隔到 `data/quarantine.jsonl`
5. 按角色写出 `data/splits/<角色ID>/train.jsonl` 和 `val.jsonl`（验证集约 10%，随机种子 42）

检查结果在 `data/audit_report.md` 和 `data/manifest.json`。

## 交给跑模型的同学

把整个项目目录拷过去，保留这两层相对位置：

- `finetune_prep/`（含 `data/splits`、`data/dataset_info.json`、`llama_factory/`、`evaluate.py`）
- `five_little_pigs_roles_dataset/five_little_pigs_roles_dataset/persona/`（评估时要读人设）

不要用 2024 年 5 月的 `morannn/LLaMA-Factory-main`。安装官方现行版：[hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)。国内下载模型时先执行 `export USE_MODELSCOPE_HUB=1`。

机器需要大约 16GB 显存。训练配置是 Qwen2.5-7B-Instruct 的 4bit QLoRA，一个角色一个适配器。

```bash
cd finetune_prep/llama_factory
bash run_all.sh
```

只训一个人时，把脚本里的循环换成一条命令，例如爱莎：

```bash
llamafactory-cli train qwen25_7b_qlora.yaml \
  dataset_dir="$PWD/../data" \
  dataset=elsa_train \
  eval_dataset=elsa_val \
  output_dir="$PWD/../outputs/adapters/elsa"
```

`dataset_dir` 必须指向 `finetune_prep/data`，因为 `dataset_info.json` 在那里，十二条数据（六个角色的 train / val）已经登记好，格式就是现成的 `messages` JSONL。

训完后在 `finetune_prep` 里做角色问卷。16GB 显存加上 `--load-4bit`：

```bash
python evaluate.py --role elsa --tag base --load-4bit
python evaluate.py --role elsa --adapter outputs/adapters/elsa --tag lora --load-4bit
python evaluate.py --compare outputs/eval/elsa_base.json outputs/eval/elsa_lora.json
```

六个角色都按这三行跑。问卷覆盖人设、知识、立场、知识边界；爱莎凶手版改成认罪、动机、手法、嫁祸。`--compare` 打出的表放进实验报告的「效果分析」。

请同学交回来这些文件，不必交合并后的完整 7B 权重：

- `finetune_prep/outputs/adapters/<角色ID>/`（里面要有 `adapter_config.json`、`adapter_model.safetensors`，以及 loss 曲线）
- `finetune_prep/outputs/eval/*_base.json` 和 `*_lora.json`

`train_lora.py` 是不安装 LLaMA-Factory 时的备用脚本，显存检查和上面相同。正式结果以 LLaMA-Factory 跑出来的适配器为准。
