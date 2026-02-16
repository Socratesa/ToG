# dataset_loader.py — 从 baseline/loader.py 复制并适配 ToG 项目
# 用于加载没有预标注 topic_entity 的通用数据集
import os
from dataclasses import dataclass
import random
from typing import Optional, List, Union, Callable, Tuple
from datasets import load_dataset, load_from_disk, concatenate_datasets

@dataclass
class DatasetConfig:
    hf_path: str
    subset: Optional[str] = None
    split: Union[str, List[str]] = "test"
    filter_col: Optional[str] = None
    filter_val: Optional[str] = None
    formatter: Callable[[dict], Tuple[str, str]] = None  # 返回 (prompt, label)
    description: str = ""

# --- Formatters (返回 Prompt, Label) ---

def format_tweetqa(item: dict) -> Tuple[str, str]:
    prompt = f"Answer following question based on the given tweet.\nTweet: {item['Tweet']}\nQuestion: {item['Question']}"
    label = item['Answer'][0] if isinstance(item['Answer'], list) else item['Answer']
    return prompt, label

def format_chatdoctor5k(item: dict) -> Tuple[str, str]:
    prompt = f"{item['instruction']}\nPatient: {item['input']}"
    label = item['output']
    return prompt, label

def format_pubmedqa(item: dict) -> Tuple[str, str]:
    prompt = f"Question: {item['question']}\nPlease answer yes, no, or maybe."
    label = item['final_decision']
    return prompt, label

def format_medmcqa(item: dict) -> Tuple[str, str]:
    options = f"(A) {item['opa']}\n(B) {item['opb']}\n(C) {item['opc']}\n(D) {item['opd']}"
    prompt = f"Question: {item['question']}\nOptions:\n{options}\nAnswer:"
    map_idx = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    label = map_idx.get(item['cop'], str(item['cop']))
    return prompt, label

def format_sciq(item: dict) -> Tuple[str, str]:
    choices = [
        item['distractor1'],
        item['distractor2'],
        item['distractor3'],
        item['correct_answer']
    ]
    random.shuffle(choices)
    correct_text = item['correct_answer']
    correct_idx = choices.index(correct_text)
    letter_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    label = letter_map[correct_idx]
    options_str = "\n".join([f"({letter_map[i]}) {choice}" for i, choice in enumerate(choices)])
    prompt = f"Question: {item['question']}\nOptions:\n{options_str}\nAnswer:"
    return prompt, label

def format_scienceqa(item: dict) -> Tuple[str, str]:
    choices = item["choices"]
    letter_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J'}
    options_str = "\n".join([f"({letter_map[i]}) {choice}" for i, choice in enumerate(choices)])
    prompt = f"Question: {item['question']}\nOptions:\n{options_str}\nAnswer:"
    answer_idx = item["answer"]
    label = letter_map.get(answer_idx, str(answer_idx))
    return prompt, label

def format_simpleqa(item: dict) -> Tuple[str, str]:
    prompt = f"Question: {item['problem']}"
    label = item['answer']
    return prompt, label

# --- Registry ---

DATASET_REGISTRY = {
    "tweetqa": DatasetConfig("ucsbnlp/tweet_qa", split="validation", formatter=format_tweetqa),
    "chatdoctor5k": DatasetConfig("LinhDuong/chatdoctor-5k", split="train", formatter=format_chatdoctor5k),
    "pubmedqa": DatasetConfig("qiaojin/PubMedQA", subset="pqa_labeled", split="train", formatter=format_pubmedqa),
    "medmcqa_single": DatasetConfig("openlifescienceai/medmcqa", split="validation", filter_col="choice_type", filter_val="single", formatter=format_medmcqa),
    "medmcqa_multiple": DatasetConfig("openlifescienceai/medmcqa", split="validation", filter_col="choice_type", filter_val="multi", formatter=format_medmcqa),
    "sciq": DatasetConfig("allenai/sciq", split="test", formatter=format_sciq),
    "scienceqa_nat": DatasetConfig("derek-thomas/ScienceQA", split="test", filter_col="subject", filter_val="natural science", formatter=format_scienceqa),
    "scienceqa_soc": DatasetConfig("derek-thomas/ScienceQA", split="test", filter_col="subject", filter_val="social science", formatter=format_scienceqa),
    "scienceqa_lan": DatasetConfig("derek-thomas/ScienceQA", split="test", filter_col="subject", filter_val="language science", formatter=format_scienceqa),
    "simpleqa": DatasetConfig("basicv8vc/SimpleQA", split="test", formatter=format_simpleqa)
}

def get_dataset(alias: str, cache_root: str = "./dataset"):
    """加载数据集，支持本地缓存"""
    if alias not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset alias: {alias}. Available: {list(DATASET_REGISTRY.keys())}")
    
    config = DATASET_REGISTRY[alias]
    split_str = config.split if isinstance(config.split, str) else "_".join(config.split)
    dir_name = f"{alias}_{split_str}" if alias != "pubmedqa" else f"{alias}_labeled_{split_str}"
    local_save_path = os.path.join(cache_root, dir_name)

    if os.path.exists(local_save_path):
        print(f"✅ [Local] Loaded from: {local_save_path}")
        return load_from_disk(local_save_path)

    print(f"⬇️ [Remote] Downloading {config.hf_path}...")
    splits_to_load = [config.split] if isinstance(config.split, str) else config.split
    loaded_list = [load_dataset(config.hf_path, config.subset, split=sp) for sp in splits_to_load]
    
    full_dataset = concatenate_datasets(loaded_list) if len(loaded_list) > 1 else loaded_list[0]

    if config.filter_col and config.filter_val:
        print(f"🧹 Filtering {config.filter_col} == {config.filter_val}...")
        full_dataset = full_dataset.filter(lambda x: x.get(config.filter_col) == config.filter_val)
        if "scienceqa" in alias:
            full_dataset = full_dataset.filter(lambda x: x.get("image") is None)

    print(f"💾 Saving to {local_save_path}...")
    full_dataset.save_to_disk(local_save_path)
    return full_dataset

def get_formatted_item(alias: str, item: dict) -> Tuple[str, str]:
    """返回 (Prompt内容, 真实标签)"""
    return DATASET_REGISTRY[alias].formatter(item)
