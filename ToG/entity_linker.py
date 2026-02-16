"""
entity_linker.py — 实体提取 + Freebase 链接模块

适用于没有预标注 topic_entity 的数据集。
借鉴 GoG 的 entity_linker.py，但简化为仅依赖 SPARQL (不需要 bm25_name2ids 服务)。

流程:
1. 用 LLM 从问题文本中提取实体名称列表
2. 对每个实体名称，用 SPARQL 查询 type.object.name / common.topic.alias 精确匹配
3. 如果精确匹配失败，尝试用 SPARQL 做模糊匹配 (FILTER regex)
4. 返回 {mid: entity_name, ...} 字典
"""

import os
import re
import json
import requests
from freebase_func import execurte_sparql, id2entity_name_or_type
from SPARQLWrapper import SPARQLWrapper, JSON

SPARQLPATH = os.environ.get('SPARQLPATH', 'http://127.0.0.1:8890/sparql')
BM25_URL = os.environ.get('BM25_URL', 'http://localhost:18891/name2ids')


# ============ Entity Name → Freebase MID (SPARQL) ============

def convert_name_to_id(label):
    """
    通过 SPARQL 将实体名称转换为 Freebase MID。
    查询 type.object.name 和 common.topic.alias。
    """
    sparql_query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT ?entity
    WHERE {{
        {{
            ?entity ns:type.object.name "%s"@en .
        }}
        UNION
        {{
            ?entity ns:common.topic.alias "%s"@en .
        }}
    }}
    """ % (label.replace('"', '\\"'), label.replace('"', '\\"'))

    try:
        sparql = SPARQLWrapper(SPARQLPATH)
        sparql.setQuery(sparql_query)
        sparql.setReturnFormat(JSON)
        results = sparql.query().convert()

        if len(results["results"]["bindings"]) > 0:
            entity_uri = results["results"]["bindings"][0]["entity"]["value"]
            mid = entity_uri.replace("http://rdf.freebase.com/ns/", "")
            if mid.startswith(("m.", "g.")):
                return mid
    except Exception as e:
        print(f"  [SPARQL Error] convert_name_to_id('{label}'): {e}")

    return None


def fuzzy_search_name(label):
    """
    通过 BM25 name2ids 服务做模糊匹配，当精确匹配失败时使用。
    返回最多 5 个候选 (mid, name)。
    """
    try:
        resp = requests.post(BM25_URL, json={"names": [label]}, timeout=10,
                             proxies={"http": None, "https": None})
        data = resp.json()
        if data.get("status") == "success":
            mid_to_types = data["all_mid_to_types"][0]
            if mid_to_types:
                # 返回前 5 个候选
                candidates = [(mid, label) for mid in list(mid_to_types.keys())[:5]]
                return candidates
    except Exception as e:
        print(f"  [BM25 Error] fuzzy_search_name('{label}'): {e}")
    return []


# ============ LLM 实体提取 ============

EXTRACT_ENTITY_PROMPT = """Please identify the entities in the given question.
You should answer these entities in list format directly.

Q: Which education institution has a sports team named George Washington Colonials men's basketball?
A: ["George Washington Colonials men's basketball"]

Q: What year did Baltimore Ravens win the superbowl?
A: ["Baltimore Ravens", "superbowl"]

Q: What countries share borders with Spain?
A: ["Spain"]

Q: What drug is used to treat high blood pressure and heart failure?
A: ["high blood pressure", "heart failure"]

Q: Who is the CEO of Apple Inc?
A: ["Apple Inc"]

"""


def extract_entities_by_llm(question, run_llm_fn, args):
    """
    用 LLM 从问题文本中提取实体名称列表。

    Args:
        question: 问题文本
        run_llm_fn: LLM 调用函数 (run_llm)
        args: 包含 temperature, max_length, opeani_api_keys, LLM_type

    Returns:
        实体名称列表, e.g. ["Spain", "France"]
    """
    prompt = EXTRACT_ENTITY_PROMPT + f"Q: {question}\nA: "

    result = run_llm_fn(
        prompt,
        temperature=0.0,
        max_tokens=256,
        opeani_api_keys=args.opeani_api_keys,
        engine=args.LLM_type,
    )

    if not result:
        return []

    # 尝试解析为 JSON 列表
    try:
        entities = json.loads(result.strip())
        if isinstance(entities, list):
            return [str(e).strip() for e in entities if str(e).strip()]
    except (json.JSONDecodeError, ValueError):
        pass

    # 尝试 eval
    try:
        entities = eval(result.strip())
        if isinstance(entities, list):
            return [str(e).strip() for e in entities if str(e).strip()]
    except:
        pass

    # 兜底：逗号分割
    parts = result.strip().strip("[]").split(",")
    entities = [p.strip().strip('"').strip("'") for p in parts if p.strip()]
    return entities


# ============ 完整 Pipeline ============

def get_topic_entities_from_question(question, run_llm_fn, args):
    """
    完整的实体链接 pipeline:
    1. 用 LLM 从问题中提取实体名称
    2. 将每个实体名称链接到 Freebase MID
    3. 返回 {mid: entity_name} 字典

    Args:
        question: 问题文本
        run_llm_fn: LLM 调用函数
        args: 参数对象

    Returns:
        topic_entity: {mid: entity_name} 字典 (可能为空)
    """
    # Step 1: 提取实体名称
    try:
        entity_names = extract_entities_by_llm(question, run_llm_fn, args)
    except Exception as e:
        print(f"  [Entity Linker Error] Failed to extract entities: {e}")
        entity_names = []
    print(f"  [Entity Linker] Extracted entities: {entity_names}")

    if not entity_names:
        print(f"  [Entity Linker] No entities extracted from: {question[:80]}")
        return {}

    # Step 2: 链接到 Freebase
    topic_entity = {}
    for name in entity_names:
        # 策略1: 精确匹配
        mid = convert_name_to_id(name)
        if mid:
            topic_entity[mid] = name
            print(f"  [Entity Linker] '{name}' -> exact match: {mid}")
            continue

        # 策略2: 模糊匹配
        candidates = fuzzy_search_name(name)
        if candidates:
            # 选择第一个候选
            mid, matched_name = candidates[0]
            topic_entity[mid] = name
            print(f"  [Entity Linker] '{name}' -> fuzzy match: {mid} ({matched_name})")
            continue

        print(f"  [Entity Linker] '{name}' -> no Freebase match found")

    print(f"  [Entity Linker] Final topic_entity: {topic_entity}")
    return topic_entity
