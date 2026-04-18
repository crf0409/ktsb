#!/bin/bash
# 等待训练完成，然后自动运行所有可视化脚本
cd /home/siton02/md0/crf/ktsb/RTDETR-main

TRAIN_PID=4090284
BEST_WEIGHT="runs/train/exp2/weights/best.pt"

echo "等待训练进程 PID=${TRAIN_PID} 完成..."
echo "你可以用 'tail -f train_log.txt' 查看训练进度"
echo ""

# 等待训练进程结束
while kill -0 $TRAIN_PID 2>/dev/null; do
    # 每60秒打印一次当前epoch
    CURRENT_EPOCH=$(grep -oP '\d+/300' train_log.txt 2>/dev/null | tail -1)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 训练进行中... 当前: ${CURRENT_EPOCH:-等待中}"
    sleep 60
done

echo ""
echo "============================================"
echo "  训练已完成! 开始可视化..."
echo "============================================"
echo ""

# 检查权重文件
if [ ! -f "$BEST_WEIGHT" ]; then
    echo "WARNING: best.pt 未找到，检查训练是否正常完成"
    BEST_WEIGHT="runs/train/exp2/weights/last.pt"
fi

# 1. 模型验证
echo ">>> [1/6] 模型验证..."
python val.py 2>&1 | tee runs/train/exp2/val_output.txt
echo ""

# 2. 指标折线图
echo ">>> [2/6] 绘制指标折线图..."
python plot_result.py 2>&1
echo ""

# 3. 热力图 (只用前50张图)
echo ">>> [3/6] 热力图/Grad-CAM (前50张验证图)..."
python -c "
import warnings
warnings.filterwarnings('ignore')
from heatmap import rtdetr_heatmap
import os

params = {
    'weight': '${BEST_WEIGHT}',
    'device': 'cuda:0',
    'method': 'GradCAMPlusPlus',
    'layer': [15,19,22,25],
    'backward_type': 'all',
    'conf_threshold': 0.2,
    'ratio': 1.0,
    'show_box': True,
    'renormalize': True
}
model = rtdetr_heatmap(**params)
# 只取前50张图
img_dir = 'dataset/images/val'
imgs = sorted(os.listdir(img_dir))[:50]
os.makedirs('result_heatmap', exist_ok=True)
for img_name in imgs:
    img_path = os.path.join(img_dir, img_name)
    model.process(img_path, f'result_heatmap/{img_name}')
    print(f'  {img_name} done')
" 2>&1
echo ""

# 4. 推理检测
echo ">>> [4/6] 推理检测可视化..."
python detect.py 2>&1
echo ""

# 5. 有效感受野
echo ">>> [5/6] 有效感受野..."
python get_model_erf.py 2>&1
echo ""

# 6. FPS测速
echo ">>> [6/6] FPS 测速..."
python get_FPS.py --weights "${BEST_WEIGHT}" 2>&1
echo ""

echo "============================================"
echo "  全部可视化任务完成!"
echo "============================================"
echo "  输出文件:"
echo "    - 验证指标表:   runs/val/exp/paper_data.txt"
echo "    - 指标曲线图:   metrice_curve.png"
echo "    - loss曲线图:   loss_curve.png"
echo "    - 热力图:       result_heatmap/"
echo "    - 检测结果:     runs/detect/"
echo "    - 有效感受野:   result.png"
echo "============================================"
