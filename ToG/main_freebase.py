from dotenv import load_dotenv
load_dotenv()

import os
from tqdm import tqdm
import argparse
from utils import *
from freebase_func import *
import random
from client import *
from entity_linker import get_topic_entities_from_question


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str,
                        default="webqsp", help="choose the dataset.")
    parser.add_argument("--max_length", type=int,
                        default=256, help="the max length of LLMs output.")
    parser.add_argument("--temperature_exploration", type=float,
                        default=0.4, help="the temperature in exploration stage.")
    parser.add_argument("--temperature_reasoning", type=float,
                        default=0, help="the temperature in reasoning stage.")
    parser.add_argument("--width", type=int,
                        default=3, help="choose the search width of ToG.")
    parser.add_argument("--depth", type=int,
                        default=3, help="choose the search depth of ToG.")
    parser.add_argument("--remove_unnecessary_rel", type=bool,
                        default=True, help="whether removing unnecessary relations.")
    parser.add_argument("--LLM_type", type=str,
                        default=os.environ.get('LLM_type', 'gpt-4.1-mini'), help="base LLM model.")
    parser.add_argument("--opeani_api_keys", type=str,
                        default=os.environ.get('opeani_api_keys', ''), help="OpenAI API key, read from .env by default.")
    parser.add_argument("--num_retain_entity", type=int,
                        default=5, help="Number of entities retained during entities search.")
    parser.add_argument("--prune_tools", type=str,
                        default="llm", help="prune tools for ToG, can be llm (same as LLM_type), bm25 or sentencebert.")
    parser.add_argument("--limit", type=int,
                        default=None, help="Only process the first N samples. None means all.")
    args = parser.parse_args()

    datas, question_string = prepare_dataset(args.dataset)
    if args.limit and args.limit < len(datas):
        datas = datas[:args.limit]
        print("Truncated to %d samples." % args.limit)
    # 断点续跑：统计已完成的样本数
    output_file = "ToG_{}.jsonl".format(args.dataset)
    start_idx = 0
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            start_idx = sum(1 for _ in f)
        if start_idx > 0:
            print("Resuming from sample %d (skipping %d already done)." % (start_idx, start_idx))

    print("Start Running ToG on %s dataset (%d samples)." % (args.dataset, len(datas)))
    for idx, data in enumerate(tqdm(datas)):
        if idx < start_idx:
            continue
        question = data[question_string]
        ground_truth = data.get('ground_truth', data.get('answer', None))
        try:
            topic_entity = data['topic_entity']
            if len(topic_entity) == 0:
                topic_entity = get_topic_entities_from_question(question, run_llm, args)
            cluster_chain_of_entities = []
            if len(topic_entity) == 0:
                results = generate_without_explored_paths(question, args)
                save_2_jsonl(question, results, [], file_name=args.dataset, idx=idx, ground_truth=ground_truth)
                continue
            pre_relations = []
            pre_heads= [-1] * len(topic_entity)
            flag_printed = False
            for depth in range(1, args.depth+1):
                current_entity_relations_list = []
                i=0
                for entity in topic_entity:
                    if entity!="[FINISH_ID]":
                        head_flag = pre_heads[i] if i < len(pre_heads) else -1
                        retrieve_relations_with_scores = relation_search_prune(entity, topic_entity[entity], pre_relations, head_flag, question, args)
                        current_entity_relations_list.extend(retrieve_relations_with_scores)
                    i+=1
                total_candidates = []
                total_scores = []
                total_relations = []
                total_entities_id = []
                total_topic_entities = []
                total_head = []

                for entity in current_entity_relations_list:
                    if entity['head']:
                        entity_candidates_id = entity_search(entity['entity'], entity['relation'], True)
                    else:
                        entity_candidates_id = entity_search(entity['entity'], entity['relation'], False)
                    
                    if args.prune_tools == "llm":
                        if len(entity_candidates_id) >=20:
                            entity_candidates_id = random.sample(entity_candidates_id, args.num_retain_entity)

                    if len(entity_candidates_id) ==0:
                        continue
                    scores, entity_candidates, entity_candidates_id = entity_score(question, entity_candidates_id, entity['score'], entity['relation'], args)
                    
                    total_candidates, total_scores, total_relations, total_entities_id, total_topic_entities, total_head = update_history(entity_candidates, entity, scores, entity_candidates_id, total_candidates, total_scores, total_relations, total_entities_id, total_topic_entities, total_head)
                
                if len(total_candidates) ==0:
                    half_stop(question, cluster_chain_of_entities, depth, args, idx=idx, ground_truth=ground_truth)
                    flag_printed = True
                    break
                    
                flag, chain_of_entities, entities_id, pre_relations, pre_heads = entity_prune(total_entities_id, total_relations, total_candidates, total_topic_entities, total_head, total_scores, args)
                cluster_chain_of_entities.append(chain_of_entities)
                if flag:
                    stop, results = reasoning(question, cluster_chain_of_entities, args)
                    if stop:
                        print("ToG stoped at depth %d." % depth)
                        save_2_jsonl(question, results, cluster_chain_of_entities, file_name=args.dataset, idx=idx, ground_truth=ground_truth)
                        flag_printed = True
                        break
                    else:
                        print("depth %d still not find the answer." % depth)
                        # 同步过滤 pre_heads，去掉 [FINISH_ID] 对应的位置
                        pre_heads = [h for eid, h in zip(entities_id, pre_heads) if eid != "[FINISH_ID]"]
                        flag_finish, entities_id = if_finish_list(entities_id)
                        if flag_finish:
                            half_stop(question, cluster_chain_of_entities, depth, args, idx=idx, ground_truth=ground_truth)
                            flag_printed = True
                        else:
                            topic_entity = {entity: id2entity_name_or_type(entity) for entity in entities_id}
                            continue
                else:
                    half_stop(question, cluster_chain_of_entities, depth, args, idx=idx, ground_truth=ground_truth)
                    flag_printed = True
            
            if not flag_printed:
                results = generate_without_explored_paths(question, args)
                save_2_jsonl(question, results, [], file_name=args.dataset, idx=idx, ground_truth=ground_truth)

        except Exception as e:
            print(f"\n[Error] Sample {idx} failed: {e}")
            print("[Fallback] Using LLM to answer directly.")
            try:
                results = generate_without_explored_paths(question, args)
            except Exception as e2:
                print(f"[Error] Fallback LLM also failed: {e2}")
                results = ""
            save_2_jsonl(question, results, [], file_name=args.dataset, idx=idx, ground_truth=ground_truth)
