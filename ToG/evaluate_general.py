"""
evaluate_general.py — 通用数据集评估 (配合 ToG 原有输出格式)

评估策略:
- 选择题 (medmcqa, sciq, scienceqa): 提取选项字母
- 判断题 (pubmedqa): 提取 yes/no/maybe
- 开放问答 (tweetqa, simpleqa, chatdoctor5k): 子串匹配

使用:
    python evaluate_general.py --output_file ToG_simpleqa.jsonl --dataset_alias simpleqa
"""

import json
import re
import argparse
from loader import get_dataset, get_formatted_item, DATASET_REGISTRY


def extract_answer_from_result(text):
    """从 ToG 输出中提取 {answer} 格式的答案"""
    if not text:
        return ""
    text = str(text)
    matches = re.findall(r'\{(.*?)\}', text)
    if matches:
        if len(matches) >= 2 and matches[0].lower() in ('yes', 'no'):
            return matches[1].strip()
        return matches[0].strip()
    match = re.search(r'[Tt]he answer is[:\s]+(.+?)(?:\.|$)', text)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_choice(response):
    match = re.search(r'\{([A-Ja-j])\}', response)
    if match: return match.group(1).upper()
    match = re.search(r"[Tt]he answer is \(?\s*([A-Ja-j])\s*\)?", response)
    if match: return match.group(1).upper()
    match = re.search(r"\(?([A-Ja-j])\)?\s*(?:\.|,|\s|$)", response)
    if match: return match.group(1).upper()
    return response


def extract_yesno(response):
    match = re.search(r'\{(yes|no|maybe)\}', response, re.IGNORECASE)
    if match: return match.group(1).lower()
    for ans in ['yes', 'no', 'maybe']:
        if ans in response.lower():
            return ans
    return response


def get_match_fn(alias):
    if any(x in alias for x in ['medmcqa', 'sciq', 'scienceqa']):
        return lambda p, g: extract_choice(p).upper() == extract_choice(g).upper()
    elif 'pubmedqa' in alias:
        return lambda p, g: extract_yesno(p) == extract_yesno(g)
    else:
        return lambda p, g: (g.strip().lower() in p.strip().lower()) or (p.strip().lower() in g.strip().lower()) if p.strip() and g.strip() else p.strip().lower() == g.strip().lower()


def eval_general_results(output_file, dataset_alias):
    # 加载预测
    preds = []
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                preds.append(json.loads(line))

    # 加载 ground truth (从 loader 读原始数据集按顺序对齐)
    dataset = get_dataset(dataset_alias, cache_root='../dataset')
    match_fn = get_match_fn(dataset_alias)

    num_correct = 0
    num_no_kg = 0
    num_no_kg_correct = 0
    for i, pred_data in enumerate(preds):
        _, gt = get_formatted_item(dataset_alias, dataset[i])
        result = extract_answer_from_result(pred_data.get("results", ""))
        chains = pred_data.get("reasoning_chains", [])
        if not chains:
            num_no_kg += 1
        if match_fn(result, str(gt)):
            num_correct += 1
            if not chains:
                num_no_kg_correct += 1

    total = len(preds)
    acc = num_correct / total if total else 0
    print(f"\n[{dataset_alias}] Accuracy: {acc:.4f} ({num_correct}/{total})")
    if num_no_kg:
        print(f"  No-KG fallback: {num_no_kg}/{total}, acc={num_no_kg_correct/num_no_kg:.4f}")
    print(f"  With-KG: {total-num_no_kg}/{total}, acc={(num_correct-num_no_kg_correct)/(total-num_no_kg):.4f}" if total > num_no_kg else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--dataset_alias", type=str, required=True)
    args = parser.parse_args()
    eval_general_results(args.output_file, args.dataset_alias)
