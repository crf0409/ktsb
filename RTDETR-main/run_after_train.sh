#!/bin/bash
# 训练结束后的一键可视化脚本
# 用法: bash run_after_train.sh [exp_name]
# 例如: bash run_after_train.sh exp2

set -e
cd /home/siton02/md0/crf/ktsb/RTDETR-main

EXP_NAME=${1:-exp2}
BEST_WEIGHT="runs/train/${EXP_NAME}/weights/best.pt"
DATA_YAML="dataset/crowdhuman.yaml"
SAMPLE_IMAGES="dataset/images/val"

echo "============================================"
echo "  RT-DETR 训练后可视化分析"
echo "  实验名称: ${EXP_NAME}"
echo "  权重路径: ${BEST_WEIGHT}"
echo "============================================"

# 检查权重文件是否存在
if [ ! -f "$BEST_WEIGHT" ]; then
    echo "ERROR: ${BEST_WEIGHT} 不存在，训练可能尚未完成"
    exit 1
fi

echo ""
echo ">>> [1/6] 模型验证 + 指标计算 (val.py)"
echo "============================================"
python val.py
echo ""

echo ">>> [2/6] 绘制指标折线图 (plot_result.py)"
echo "============================================"
python plot_result.py
echo ""

echo ">>> [3/6] 热力图/Grad-CAM 可视化 (heatmap.py)"
echo "============================================"
python heatmap.py
echo ""

echo ">>> [4/6] 推理检测可视化 (detect.py)"
echo "============================================"
python detect.py
echo ""

echo ">>> [5/6] 模型有效感受野 (get_model_erf.py)"
echo "============================================"
python get_model_erf.py
echo ""

echo ">>> [6/6] FPS 测速 (get_FPS.py)"
echo "============================================"
python get_FPS.py --weights "${BEST_WEIGHT}"
echo ""

echo "============================================"
echo "  所有可视化任务完成!"
echo "  输出目录:"
echo "    - 验证结果: runs/val/"
echo "    - 指标曲线: metrice_curve.png, loss_curve.png"
echo "    - 热力图:   result/"
echo "    - 检测结果: runs/detect/"
echo "    - 感受野:   result.png"
echo "============================================"
