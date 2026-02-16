"""
ToG 评测脚本
- chatdoctor: BERTScore (F1)
- 其余所有数据集: LLM Judge (gpt-4.1-mini)

用法:
  python eval_tog.py ToG/res/                    # 评测目录下所有 jsonl
  python eval_tog.py ToG/res/ToG_sciq.jsonl      # 评测单个文件
  python eval_tog.py ToG/res/ --model gpt-4.1-mini --concurrency 50
"""

from dotenv import load_dotenv
load_dotenv()

import os
import json
import argparse
import glob
import asyncio
import re
import httpx
import openai


# ==================== async LLM ====================

async def run_llm_async(prompt, model, sem):
    """异步调用 LLM，带信号量限流和自动重试"""
    api_key = os.environ.get("opeani_api_keys", "")
    base_url = os.environ.get("base_url", None)

    client = openai.AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=httpx.AsyncClient(
            proxies=os.environ["custom_proxy"]
        ) if "custom_proxy" in os.environ else None,
    )

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]

    async with sem:
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=16,
        )
        return resp.choices[0].message.content.strip()


# ==================== BERTScore (chatdoctor) ====================

def eval_bert(preds, refs, device="cuda"):
    from bert_score import score as bert_score_func
    try:
        P, R, F1 = bert_score_func(
            preds, refs,
            model_type="bert-base-uncased",
            verbose=False,
            device=device,
            rescale_with_baseline=False,
        )
        return P.mean().item(), R.mean().item(), F1.mean().item()
    except Exception as e:
        print(f"  [BERTScore Error] {e}")
        return 0.0, 0.0, 0.0


# ==================== LLM Judge ====================

JUDGE_PROMPT = """Judge whether the following answer conveys the same meaning as the ground truth for the given question.
Focus on whether the core information matches, ignoring differences in wording or extra explanation.

Question: {question}
Ground Truth: {gt}
Model Answer: {ans}

Reply with exactly one word: YES or NO."""


async def eval_llm_one(sem, model, question, gt, ans):
    """单条 LLM 评判，返回 1.0 / 0.0 / None(失败)"""
    prompt = JUDGE_PROMPT.format(question=question, gt=gt, ans=ans)
    try:
        resp = await run_llm_async(prompt, model, sem)
        if not resp:
            return None
        return 1.0 if "YES" in resp.upper() else 0.0
    except Exception as e:
        return None


# ==================== 主流程 ====================

async def evaluate(path, model, concurrency, device):
    # 确定输入文件 & 输出路径
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
        output_file = os.path.join(path, "evaluate_all.txt")
    else:
        files = [path]
        base_name = os.path.splitext(os.path.basename(path))[0]
        output_file = os.path.join(os.path.dirname(path) or ".", f"evaluate_{base_name}.txt")

    sem = asyncio.Semaphore(concurrency)
    output_lines = []

    for fpath in files:
        fname = os.path.basename(fpath)
        print(f"\n{'='*50}")
        print(f"Processing {fname} ...")

        # 读取数据
        items = []
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                items = [json.loads(line) for line in f if line.strip()]
        except Exception as e:
            print(f"  Error reading {fname}: {e}")
            continue

        if not items:
            print(f"  Empty file, skipping.")
            continue

        # 提取字段
        questions = [str(x.get("question", "")).strip() for x in items]
        gts = [str(x.get("ground_truth", "")).strip() for x in items]
        anss = [str(x.get("results", "")).strip() for x in items]

        # ---- ChatDoctor: BERTScore ----
        if "chatdoctor" in fname.lower():
            metric = "BERTScore"
            valid_preds, valid_refs = [], []
            for a, g in zip(anss, gts):
                if g:
                    valid_preds.append(a)
                    valid_refs.append(g)

            count = len(valid_preds)
            if valid_preds:
                P, R, F1 = eval_bert(valid_preds, valid_refs, device)
                score_display = f"P: {P:.4f}, R: {R:.4f}, F1: {F1:.4f}"
            else:
                score_display = "P: 0.0000, R: 0.0000, F1: 0.0000"
            count_display = f"样本数: {count}"

        # ---- 其余所有数据集: LLM Judge ----
        else:
            metric = f"LLM Judge ({model})"

            results = [None] * len(items)
            pending = list(range(len(items)))
            max_retries = 10

            for attempt in range(max_retries):
                if not pending:
                    break
                if attempt > 0:
                    print(f"  Retry {attempt}/{max_retries}, remaining {len(pending)} items ...")

                tasks = [eval_llm_one(sem, model, questions[i], gts[i], anss[i]) for i in pending]
                batch = await asyncio.gather(*tasks)

                next_pending = []
                for j, res in enumerate(batch):
                    idx = pending[j]
                    if res is not None:
                        results[idx] = res
                    else:
                        next_pending.append(idx)
                pending = next_pending

            valid = [r for r in results if r is not None]
            failed_count = len(pending)

            if failed_count > 0:
                print(f"  Warning: {failed_count} items failed after {max_retries} retries.")
                failed_path = fpath.replace(".jsonl", "_failed_eval.jsonl")
                with open(failed_path, "w", encoding="utf-8") as ff:
                    for idx in pending:
                        ff.write(json.dumps(items[idx], ensure_ascii=False) + "\n")
                print(f"  Saved failed items to {failed_path}")

            if valid:
                correct = sum(valid)
                total = len(valid)
                score = correct / total
                score_display = f"{score:.4f}"
                count_display = f"正确: {int(correct)}, 总数: {total}"
                if failed_count:
                    count_display += f", 失败: {failed_count}"
            else:
                score_display = "0.0000"
                count_display = f"正确: 0, 总数: 0, 失败: {failed_count}"

        # 格式化输出
        result_block = (
            f"数据集: {fname}\n"
            f"评判方式: {metric}\n"
            f"{count_display}\n"
            f"分数: {score_display}\n"
        )
        output_lines.append(result_block)
        print(result_block)

    # 写入文件
    final_output = "\n".join(output_lines)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(final_output)

    print(f"\n{'='*50}")
    print(f"All done. Results -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ToG 评测脚本")
    parser.add_argument("path", help="jsonl 文件或目录路径")
    parser.add_argument("--model", default="gpt-4.1-mini", help="LLM Judge 模型")
    parser.add_argument("--concurrency", type=int, default=50, help="LLM 并发数")
    parser.add_argument("--device", default="cuda", help="BERTScore 设备")
    args = parser.parse_args()

    asyncio.run(evaluate(args.path, args.model, args.concurrency, args.device))
