# 啤酒谋杀案多角色对话

玩家扮演侦探，盘问五名嫌疑人，并指认真凶。本仓库目前包含角色数据和已经跑完的微调实验，检索与网页还没有做。

## 已完成

- 五名嫌疑人加爱莎凶手版的人设、检索文本和对话数据在 `five_little_pigs_roles_dataset/`。
- 训练与验证划分、LLaMA-Factory 配置和 24 道评估题在 `finetune_prep/`。
- 底座是 `Qwen/Qwen2.5-7B-Instruct`，4bit LoRA，六个适配器各一份。
- 微调前后的评估结果在 `finetune_prep/outputs/eval/`。六个人的边界分都是 1.0。关键词通过率只有菲力浦上升，原因是训练对白较短，问卷用关键词计分，更偏向较长的底座回答。

适配器权重每个约 154MB，超过 GitHub 单文件限制，只保存在本地 `finetune_prep/outputs/adapters/`，没有放进仓库。仓库里保留了各角色的 `adapter_config.json` 和训练日志。

## 接下来

1. 按角色建立检索，爱莎无辜版和凶手版分开。
2. 做对话与网页：公开卷宗、角色切换、独立对话历史、对照 `ending/标准答案.json` 指认真凶。
3. 写实验报告和演示 PPT。

重新训练时，在约 24GB 显存的机器上进入 `finetune_prep/llama_factory`，按其中的说明执行。
