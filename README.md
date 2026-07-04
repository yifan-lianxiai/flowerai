# Flowerai — 校园花卉种类识别系统

基于 TensorFlow + EfficientNetB3 迁移学习的 102 类花卉图像分类项目。

## 环境

- Python 3.10+
- TensorFlow 2.21（见 `daima/pyproject.toml` 或 `uv.lock`）

```bash
cd daima
python -m venv .venv
.venv\Scripts\activate
pip install tensorflow scikit-learn Pillow numpy matplotlib
```

## 数据准备

将 Oxford Flowers 102 原始图放在项目根目录 `raw_flowers_102/`（每类一个子文件夹），或直接使用已划分好的 `daima/dataset_2k/`。

## 训练

```bash
cd daima
python prepare_and_train_2k.py --arch efficientnet_b3 --dataset-ready --target-per-class 50 --batch-size 32
```

训练产出：`flower_model_2k.h5`、`runs/train_*/metrics.csv`

## 评估

```bash
python evaluate_model.py --model flower_model_2k.h5 --json class_indices_2k.json --dataset dataset_2k/test --preprocess efficientnet
```

## GUI 推理

```bash
python predict_gui.py
```

## 说明

本仓库默认不上传大数据集与模型权重（见 `.gitignore`）。克隆后需自行准备 `dataset_2k` 或重新运行数据准备流程，并训练得到 `flower_model_2k.h5`。
