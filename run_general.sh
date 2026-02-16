#!/bin/bash
# run_general.sh — 运行 ToG 在通用数据集上
#
# 用法:
#   bash run_general.sh              # chatdoctor5k=250, 其余=500
#   bash run_general.sh --all        # 跑全部
#   bash run_general.sh --limit 10   # 每个跑 10 条 (自定义)

set -e
cd "$(dirname "$0")/ToG"

# 默认参数 (模型和 key 从 .env 读)
LIMIT_MODE="default"

# 解析参数
if [ "$1" = "--all" ]; then
    LIMIT_MODE="all"
    shift
elif [ "$1" = "--limit" ]; then
    LIMIT_MODE="custom"
    CUSTOM_LIMIT="$2"
    shift 2
fi

DATASETS=(
    tweetqa
    chatdoctor5k
    pubmedqa
    # medmcqa_single
    # medmcqa_multiple
    # sciq
    # scienceqa_nat
    # scienceqa_soc
    # scienceqa_lan
    # simpleqa
)

echo "=========================================="
if [ "$LIMIT_MODE" = "all" ]; then
    echo "  模式: 跑全部数据"
elif [ "$LIMIT_MODE" = "custom" ]; then
    echo "  模式: 每个数据集跑 $CUSTOM_LIMIT 条"
else
    echo "  模式: chatdoctor5k=250, 其余=500"
fi
echo "=========================================="
echo ""

for ds in "${DATASETS[@]}"; do
    # 确定 limit 值
    if [ "$LIMIT_MODE" = "all" ]; then
        LIMIT_ARG=""
    elif [ "$LIMIT_MODE" = "custom" ]; then
        LIMIT_ARG="--limit $CUSTOM_LIMIT"
    else
        # 默认模式: chatdoctor5k=250, 其余=500
        if [ "$ds" = "chatdoctor5k" ]; then
            LIMIT_ARG="--limit 250"
        else
            LIMIT_ARG="--limit 500"
        fi
    fi

    echo "----------------------------------------"
    echo "  Dataset: $ds  $LIMIT_ARG"
    echo "----------------------------------------"

    python main_freebase.py \
        --dataset "$ds" \
        $LIMIT_ARG \
        "$@"

    echo "  ✅ $ds done"
    echo ""
done

echo "=== All done! ==="
echo ""
echo "Evaluate with:"
echo "  python evaluate_general.py --output_file ToG_<dataset>.jsonl --dataset_alias <dataset>"