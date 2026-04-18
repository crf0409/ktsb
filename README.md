# ktsb | RT-DETR 实时目标检测 Transformer

RT-DETR（Real-Time Detection Transformer）的完整训练与推理管道，兼具实时性与高精度。

## 功能特性

- RT-DETR-R50 / R101 骨干网络
- COCO / 自定义数据集训练
- 实时推理（端到端无 NMS）
- 模型导出（ONNX / TensorRT）

## 快速开始

```bash
pip install -r requirements.txt

# 准备数据集
python prepare_data.py --dataset dataset/

# 训练
cd RTDETR-main/
python train.py --config configs/rtdetr_r50vd_6x_coco.yml

# 推理
python infer.py --model best.pth --image test.jpg
```

## 目录结构

```
ktsb/
├── RTDETR-main/    # RT-DETR 核心实现
└── dataset/        # 训练数据集
```
