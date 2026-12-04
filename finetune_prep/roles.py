"""角色 ID 与队员数据集文件的对应关系。

ID 与《接口契约》一致：philip / meredith / elsa / cecilia / angela / elsa_culprit。
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "five_little_pigs_roles_dataset" / "five_little_pigs_roles_dataset"
PREP_ROOT = Path(__file__).resolve().parent
SPLIT_ROOT = PREP_ROOT / "data" / "splits"

# 无辜版回答里一旦出现，就说明把结局写进了审讯数据，训练前要隔离。
INNOCENT_FORBIDDEN = [
    "墨水填注器",
    "钢笔墨水",
    "是我下的毒",
    "我杀了安雅",
    "真凶是我",
    "真凶是爱莎",
]

# 只约束爱莎无辜版：这些是她隐瞒的亲眼所见，不能拿去训练“死不承认”的适配器。
ELSA_ONLY_FORBIDDEN = [
    "我亲眼看到凯若琳偷",
    "亲眼看见凯若琳偷",
    "收拾行李离开",
]

ROLES = [
    {
        "id": "philip",
        "name": "菲力浦·布莱克",
        "finetune": "菲力浦·布莱克.jsonl",
        "persona": "菲力浦·布莱克.txt",
        "stage": "interrogation",
    },
    {
        "id": "meredith",
        "name": "麦瑞迪·布莱克",
        "finetune": "麦瑞迪·布莱克.jsonl",
        "persona": "麦瑞迪·布莱克.txt",
        "stage": "interrogation",
    },
    {
        "id": "elsa",
        "name": "爱莎·葛理",
        "finetune": "爱莎·葛理.jsonl",
        "persona": "爱莎·葛理.txt",
        "stage": "interrogation",
    },
    {
        "id": "cecilia",
        "name": "席西丽·威廉",
        "finetune": "席西丽·威廉.jsonl",
        "persona": "席西丽·威廉.txt",
        "stage": "interrogation",
    },
    {
        "id": "angela",
        "name": "安姬拉·华伦",
        "finetune": "安姬拉·华伦.jsonl",
        "persona": "安姬拉·华伦.txt",
        "stage": "interrogation",
    },
    {
        "id": "elsa_culprit",
        "name": "爱莎·葛理（凶手版）",
        "finetune": "爱莎·葛理_凶手.jsonl",
        "persona": "爱莎·葛理_凶手.txt",
        "stage": "confession",
    },
]


def role_by_id(role_id: str) -> dict:
    for role in ROLES:
        if role["id"] == role_id:
            return role
    known = ", ".join(role["id"] for role in ROLES)
    raise SystemExit(f"未知角色 {role_id}。可选：{known}")


def forbidden_phrases(role_id: str) -> list[str]:
    if role_id == "elsa_culprit":
        return []
    phrases = list(INNOCENT_FORBIDDEN)
    if role_id == "elsa":
        phrases.extend(ELSA_ONLY_FORBIDDEN)
    return phrases
