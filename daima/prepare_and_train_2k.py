# -*- coding: utf-8 -*-

import os
import re
import sys
import json
import math
import csv
import shutil
import random
import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageEnhance, ImageFilter

# ══════════════════════════════════════════════════════════════════
# 配置（默认：代码在 daima/，原始图在项目根 raw_flowers_102/）
# ══════════════════════════════════════════════════════════════════
CODE_DIR      = Path(__file__).resolve().parent
PROJECT_ROOT  = CODE_DIR.parent
BASE_DIR      = CODE_DIR
RAW_DIR       = PROJECT_ROOT / "raw_flowers_102"
OUTPUT_DIR    = BASE_DIR / "dataset_2k"
MODEL_SAVE    = BASE_DIR / "flower_model_2k.h5"
FLOWERNET_MODEL_SAVE = BASE_DIR / "flower_model_2k_flowernet.h5"
CLASS_JSON    = BASE_DIR / "class_indices_2k.json"

TARGET      = 60            # 每类目标张数（正式本地训练推荐 50～60；论文大规模可改为 2000）
AUG_DIR     = BASE_DIR / "augmented_flowers_2k"
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15（隐式）

BATCH_SIZE  = 32
IMG_SIZE    = (300, 300)
SEED        = 42

random.seed(SEED)
np.random.seed(SEED)

VALID_EXT = {".jpg", ".jpeg", ".png"}

EXPERIMENT_CSV = BASE_DIR / "experiment_results_2k.csv"
RUN_DIR = None  # 训练时设为 runs/train_YYYYMMDD_HHMMSS/


def configure_paths(work_dir=None, data_dir=None, code_dir=None, raw_dir=None, target_per_class=None):
    """重定向可写目录 / 数据集 / 原始图 / 代码（Kaggle 或本地自定义路径）。"""
    global BASE_DIR, RAW_DIR, OUTPUT_DIR, MODEL_SAVE, FLOWERNET_MODEL_SAVE
    global CLASS_JSON, AUG_DIR, EXPERIMENT_CSV, TARGET

    cd = Path(code_dir).resolve() if code_dir else CODE_DIR
    if str(cd) not in sys.path:
        sys.path.insert(0, str(cd))

    BASE_DIR = Path(work_dir).resolve() if work_dir else CODE_DIR
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "runs").mkdir(parents=True, exist_ok=True)

    RAW_DIR = Path(raw_dir).resolve() if raw_dir else (PROJECT_ROOT / "raw_flowers_102")
    OUTPUT_DIR = Path(data_dir).resolve() if data_dir else (BASE_DIR / "dataset_2k")
    MODEL_SAVE = BASE_DIR / "flower_model_2k.h5"
    FLOWERNET_MODEL_SAVE = BASE_DIR / "flower_model_2k_flowernet.h5"
    CLASS_JSON = BASE_DIR / "class_indices_2k.json"
    AUG_DIR = BASE_DIR / "augmented_flowers_2k"
    EXPERIMENT_CSV = BASE_DIR / "experiment_results_2k.csv"

    print(f"  [路径] 项目根目录 : {PROJECT_ROOT}")
    print(f"  [路径] 代码目录   : {cd}")
    print(f"  [路径] 可写目录   : {BASE_DIR}")
    print(f"  [路径] 原始数据   : {RAW_DIR}")
    print(f"  [路径] 训练数据集 : {OUTPUT_DIR}")
    if target_per_class is not None:
        TARGET = max(16, int(target_per_class))
        print(f"  [配置] 每类目标张数 TARGET = {TARGET}")


def _count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in VALID_EXT)


def _print_generalization_summary(
    acc, val_acc, loss, val_loss, test_acc, test_loss, last_k=5
):
    """根据 train/val 曲线末段与测试集结果，打印简要的过拟合与泛化提示。"""
    print("\n" + "=" * 60)
    print("  训练过程检查标准 / 泛化能力（简要）")
    print("=" * 60)
    print("  已启用：EarlyStopping(monitor=val_accuracy)、ModelCheckpoint(val_accuracy 最优)、")
    print("          余弦学习率调度、每 epoch 验证集指标；各 epoch 指标见 CSVLogger 输出文件。")
    if not acc or not val_acc or len(acc) != len(val_acc):
        print("  [跳过] 无完整 epoch 历史。")
        print("=" * 60)
        return
    k = min(last_k, len(acc))
    gap_acc = np.array(acc[-k:], dtype=np.float64) - np.array(val_acc[-k:], dtype=np.float64)
    gap_loss = np.array(val_loss[-k:], dtype=np.float64) - np.array(loss[-k:], dtype=np.float64)
    print(f"  末 {k} 个 epoch：mean(train_acc - val_acc) = {gap_acc.mean():.4f}")
    print("      （明显 >0.05 且持续拉大 → 提示过拟合：可增强正则/增广/早停）")
    print(f"  末 {k} 个 epoch：mean(val_loss - train_loss) = {gap_loss.mean():.4f}")
    print("      （明显 >0 且较大 → 验证更难拟合，常与过拟合或分布差异有关）")
    print(f"  全训练最后一 epoch：train_acc={acc[-1]:.4f} val_acc={val_acc[-1]:.4f}")
    print(f"  hold-out 测试集：acc={test_acc:.4f} loss={test_loss:.4f}")
    dv = abs(float(test_acc) - float(val_acc[-1]))
    if dv > 0.05:
        print(f"  [注意] 测试准确率与末次验证差 {dv:.4f}，请检查划分是否一致、是否存在泄漏或分布偏移。")
    else:
        print("  测试与验证准确率接近，在该划分下泛化较一致。")
    print("=" * 60)


# ══════════════════════════════════════════════════════════════════
# 仅使用已有 dataset_2k（无 raw_flowers_102），例如 Kaggle / 服务器只上传分割后数据
# ══════════════════════════════════════════════════════════════════
def validate_dataset_2k_ready():
    """确认 dataset_2k/train|val|test 已就绪，否则退出。"""
    print("[模式] --dataset-ready：跳过 raw 检查与增强/分割，直接使用已有 dataset_2k/")
    if not OUTPUT_DIR.exists():
        print(f"  [错误] 未找到 {OUTPUT_DIR}，请将 dataset_2k 放在脚本同级目录下。")
        sys.exit(1)
    for sp in ["train", "val", "test"]:
        p = OUTPUT_DIR / sp
        if not p.is_dir():
            print(f"  [错误] 缺少子目录：{p}")
            sys.exit(1)
    train_dir = OUTPUT_DIR / "train"
    classes = [d for d in train_dir.iterdir() if d.is_dir()]
    if len(classes) < 2:
        print(f"  [错误] {train_dir} 下类别目录过少（需至少 2 类）。")
        sys.exit(1)
    n_train = sum(_count_images(OUTPUT_DIR / "train" / c.name) for c in classes)
    if n_train < 100:
        print(f"  [警告] train 集图片总数较少（{n_train}），请确认数据是否完整。")
    print(f"  [OK] dataset_2k 已就绪：train 约 {n_train} 张，{len(classes)} 类。")


# ══════════════════════════════════════════════════════════════════
# Step 0：检查原始数据
# ══════════════════════════════════════════════════════════════════
def check_raw():
    print("[Step 0] 检查原始数据 ...")
    if not RAW_DIR.exists():
        print(f"  [错误] {RAW_DIR} 不存在。")
        print(f"         请将 102 类原始图放在：{PROJECT_ROOT / 'raw_flowers_102'}")
        print("         或运行：python prepare_2000_per_class.py --raw-dir <路径>")
        sys.exit(1)

    class_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
    if len(class_dirs) == 0:
        print("  [错误] raw_flowers_102/ 为空")
        sys.exit(1)

    warn = []
    for d in class_dirs:
        imgs = [p for p in d.iterdir() if p.suffix.lower() in VALID_EXT]
        n = len(imgs)
        if n < TARGET * 0.9:
            warn.append(f"  [警告] {d.name}: {n} 张（低于目标 {TARGET} 的 90%）")

    print(f"  检测到 {len(class_dirs)} 个类别目录")
    for w in warn:
        print(w)
    if not warn:
        print(f"  所有类别图片数量充足（≥ {int(TARGET*0.9)} 张）")


# ══════════════════════════════════════════════════════════════════
# 辅助：PIL 随机增强
# ══════════════════════════════════════════════════════════════════
def _augment(img: Image.Image) -> Image.Image:
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() > 0.8:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img = img.rotate(random.uniform(-35, 35), resample=Image.Resampling.BILINEAR, expand=False)
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.65, 1.35))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.65, 1.35))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.65, 1.35))
    w, h = img.size
    zoom = random.uniform(0.75, 1.0)
    nw, nh = int(w * zoom), int(h * zoom)
    left = random.randint(0, max(0, w - nw))
    top  = random.randint(0, max(0, h - nh))
    img  = img.crop((left, top, left + nw, top + nh)).resize(IMG_SIZE, Image.Resampling.BILINEAR)
    if random.random() > 0.85:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
    return img


# ══════════════════════════════════════════════════════════════════
# Step 0b：每类统一到 TARGET 张（不足则增强，超出则随机采样；不修改 raw）
#           输出到 augmented_flowers_2k/
# ══════════════════════════════════════════════════════════════════
def augment_to_2000():
    class_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
    # 检查是否已全部完成
    if AUG_DIR.exists():
        done = [d for d in AUG_DIR.iterdir() if d.is_dir()
                and len(list(d.glob("*.jpg"))) >= TARGET]
        if len(done) >= len(class_dirs):
            print(f"[Skip Step 0b] {AUG_DIR.name} 已完成（{len(done)} 类），跳过增强。")
            return
        done_names = {d.name for d in done}
        print(f"  已完成 {len(done_names)} 类，继续剩余 {len(class_dirs)-len(done_names)} 类 ...")
    else:
        AUG_DIR.mkdir(parents=True)
        done_names = set()

    print(f"\n[Step 0b] 增强补全至 {TARGET} 张/类 -> {AUG_DIR.name}/ ...")
    total_out = 0
    for idx, src_dir in enumerate(class_dirs):
        cls     = src_dir.name
        dst_dir = AUG_DIR / cls
        if cls in done_names:
            n = len(list(dst_dir.glob("*.jpg")))
            total_out += n
            continue

        dst_dir.mkdir(exist_ok=True)
        src_files = [p for p in src_dir.iterdir() if p.suffix.lower() in VALID_EXT]
        if not src_files:
            print(f"  [警告] {cls} 无图片，跳过")
            continue
        if len(src_files) > TARGET:
            random.shuffle(src_files)
            src_files = src_files[:TARGET]

        counter = 0
        # 先复制原图（最多复制到 TARGET 张）
        for fpath in src_files:
            if counter >= TARGET:
                break
            try:
                img = Image.open(fpath).convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
                img.save(dst_dir / f"orig_{counter:05d}.jpg", "JPEG", quality=92)
                counter += 1
            except Exception:
                pass

        # 原图不足则增强补充
        while counter < TARGET:
            fpath = random.choice(src_files)
            try:
                img = Image.open(fpath).convert("RGB")
                aug = _augment(img)
                aug.save(dst_dir / f"aug_{counter:05d}.jpg", "JPEG", quality=90)
                counter += 1
            except Exception:
                pass

        total_out += counter
        if (idx + 1) % 10 == 0 or (idx + 1) == len(class_dirs):
            print(f"  [{idx+1:3d}/{len(class_dirs)}] {cls}: {counter} 张（原图 {len(src_files)} 张）")

    print(f"  增强完成：{len(class_dirs)} 类，每类 {TARGET} 张。")


# ══════════════════════════════════════════════════════════════════
# Step 1：分割 train/val/test（从 augmented_flowers_2k 分割）
# ══════════════════════════════════════════════════════════════════
def split_dataset():
    # 检查是否已完成
    if OUTPUT_DIR.exists():
        if (OUTPUT_DIR / "train").exists() and (OUTPUT_DIR / "val").exists() and (OUTPUT_DIR / "test").exists():
            train_classes = [d for d in (OUTPUT_DIR / "train").iterdir() if d.is_dir()]
            min_classes = max(50, len(list(RAW_DIR.iterdir())) // 2) if RAW_DIR.is_dir() else 50
            if len(train_classes) >= min_classes:
                total = sum(
                    len(list((OUTPUT_DIR / s / c.name).glob("*")))
                    for s in ["train", "val", "test"]
                    for c in train_classes
                    if (OUTPUT_DIR / s / c.name).exists()
                )
                if total >= len(train_classes) * TARGET * 0.80:
                    print(f"[Skip Step 1] {OUTPUT_DIR.name} 已存在（{total} 张 / {len(train_classes)} 类），跳过分割。")
                    _print_stats()
                    return
        shutil.rmtree(OUTPUT_DIR)

    for sp in ["train", "val", "test"]:
        (OUTPUT_DIR / sp).mkdir(parents=True, exist_ok=True)

    print(f"\n[Step 1] 按 70/15/15 分割数据集 -> {OUTPUT_DIR.name}/ ...")

    class_dirs = sorted([d for d in AUG_DIR.iterdir() if d.is_dir()])
    for src in class_dirs:
        cls   = src.name
        files = [p for p in src.iterdir() if p.suffix.lower() in VALID_EXT]
        random.shuffle(files)
        n        = len(files)
        n_train  = int(n * TRAIN_RATIO)
        n_val    = int(n * VAL_RATIO)
        splits   = {
            "train": files[:n_train],
            "val"  : files[n_train: n_train + n_val],
            "test" : files[n_train + n_val:],
        }
        for sp, sp_files in splits.items():
            dst = OUTPUT_DIR / sp / cls
            dst.mkdir(parents=True, exist_ok=True)
            for i, fpath in enumerate(sp_files):
                ext = fpath.suffix.lower()
                if ext not in {".jpg", ".jpeg"}:
                    # 统一转为 JPEG
                    try:
                        img = Image.open(fpath).convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
                        img.save(dst / f"{cls}_{sp}_{i:05d}.jpg", "JPEG", quality=92)
                    except Exception:
                        pass
                else:
                    shutil.copy2(fpath, dst / f"{cls}_{sp}_{i:05d}.jpg")

    _print_stats()


def _print_stats():
    print(f"\n[数据集统计] -> {OUTPUT_DIR.name}/")
    train_dir   = OUTPUT_DIR / "train"
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    total_all   = 0
    for sp in ["train", "val", "test"]:
        n = sum(
            _count_images(OUTPUT_DIR / sp / c)
            for c in class_names
            if (OUTPUT_DIR / sp / c).is_dir()
        )
        print(f"  {sp:5s}: {n:7d} 张")
        total_all += n
    print(f"  合计 : {total_all:7d} 张，{len(class_names)} 类")
    return class_names


# ══════════════════════════════════════════════════════════════════
# Step 2：生成 class_indices_2k.json
# ══════════════════════════════════════════════════════════════════
def build_class_indices():
    class_dirs  = sorted([d.name for d in (OUTPUT_DIR / "train").iterdir() if d.is_dir()])
    indices     = {cls: idx for idx, cls in enumerate(class_dirs)}
    with open(CLASS_JSON, "w", encoding="utf-8") as f:
        json.dump(indices, f, ensure_ascii=False, indent=2)
    runs_root = BASE_DIR / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    latest_classes = runs_root / "classes_latest.json"
    try:
        with open(latest_classes, "w", encoding="utf-8") as f:
            json.dump(indices, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    num_classes = len(indices)
    print(f"\n[Step 2] {CLASS_JSON.name} 已生成（{num_classes} 类）")
    return num_classes, indices


# ══════════════════════════════════════════════════════════════════
# Step 3：更新 predict_gui.py
# ══════════════════════════════════════════════════════════════════
def update_predict_gui(class_indices: dict, model_filename: str = "flower_model_2k.h5"):
    gui_path = CODE_DIR / "predict_gui.py"
    if not gui_path.exists():
        print("[Step 3] predict_gui.py 不存在，跳过更新")
        return
    content = gui_path.read_text(encoding="utf-8")
    content = re.sub(
        r'MODEL_PATH\s*=\s*os\.path\.join\(BASE_DIR,\s*"flower_model_\w+\.h5"\)',
        f'MODEL_PATH = os.path.join(BASE_DIR, "{model_filename}")',
        content,
    )
    content = re.sub(
        r'CLASS_INDICES_PATH\s*=\s*os\.path\.join\(BASE_DIR,\s*"class_indices_\w+\.json"\)',
        'CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices_2k.json")',
        content,
    )
    gui_path.write_text(content, encoding="utf-8")
    print(f"[Step 3] predict_gui.py 已更新（{model_filename} / class_indices_2k.json）")


# ══════════════════════════════════════════════════════════════════
# Step 4：训练模型（EfficientNetB3，运行时数据增强，均衡样本）
# ══════════════════════════════════════════════════════════════════
def train_model(
    num_classes: int,
    arch: str = "efficientnet_b3",
    use_se: bool = True,
    use_multiscale_head: bool = True,
    flower_variant: str = "small",
    flower_block: str = "mbconv",
    flower_attn: str = "se",
    flower_head: str = "multiscale",
    # ---------- FlowerNet：预处理已在上方按 arch 分支；以下为「容量 + 训练策略」计划参数 ----------
    flower_label_smoothing: float = 0.05,
    flower_p1_epochs: int = 35,
    flower_p1_lr: float = 3e-4,
    flower_p2_epochs: int = 30,
    flower_p2_lr: float = 5e-5,
    flower_p3_epochs: int = 15,
    flower_p3_lr: float = 1e-5,
    use_mixup: bool = False,
    use_cutmix: bool = False,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    use_focal: bool = False,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    # ---------- 从已有权重继续微调（提升准确率常用：更小学习率 + 若干 epoch）----------
    resume_from=None,
    resume_epochs: int = 60,
    resume_lr: float = 2e-5,
    resume_min_lr: float = 1e-9,
    resume_warmup: int = 2,
    resume_patience: int = 18,
    batch_size: int | None = None,
    target_val_acc: float | None = None,
):
    print("\n" + "=" * 65)
    print(f"[Step 4] 开始训练 {num_classes} 类模型（arch={arch}）")
    print(f"  每类 {TARGET} 张，train/val/test = 70/15/15")
    print("=" * 65)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.applications import EfficientNetB3
    from tensorflow.keras import layers, Model
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        CSVLogger,
        ReduceLROnPlateau,
    )
    from tensorflow.keras.losses import CategoricalCrossentropy
    from sklearn.utils.class_weight import compute_class_weight
    from custom_flower_model_framework import build_flowernet, build_flowernet_v2

    # 旧版 TF/Keras 保存的 .h5 里 BatchNormalization 含 renorm* 字段，Keras 3 反序列化会报错
    class BatchNormalizationCompat(layers.BatchNormalization):
        @classmethod
        def from_config(cls, config):
            cfg = {
                k: v
                for k, v in dict(config).items()
                if k not in ("renorm", "renorm_clipping", "renorm_momentum")
            }
            return super().from_config(cfg)

    class DenseCompat(layers.Dense):
        """旧 .h5 可能含 quantization_config，Keras 3 Dense 不再接受。"""

        @classmethod
        def from_config(cls, config):
            cfg = dict(config)
            cfg.pop("quantization_config", None)
            return super().from_config(cfg)

    def _load_custom_objects(extra=None):
        out = {
            "BatchNormalization": BatchNormalizationCompat,
            "Dense": DenseCompat,
        }
        if extra:
            out.update(extra)
        return out

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:
            print(f"  [提示] GPU 显存按需增长设置未生效：{e}")
        print(
            f"  [设备] 已检测到 {len(gpus)} 个 GPU："
            "主要计算在 GPU，数据加载与预处理多在 CPU（TensorFlow 默认行为）。"
        )
    else:
        _win = sys.platform.startswith("win")
        print(
            "  [设备] 未检测到可用 GPU，当前为 CPU 训练。"
            + (
                " 若在 Windows 上需 NVIDIA CUDA GPU，请在 WSL2（Ubuntu）中安装 TensorFlow 并在此环境运行本脚本。"
                if _win
                else ""
            )
        )

    bs = int(batch_size) if batch_size is not None else int(BATCH_SIZE)
    print(f"  [batch_size] {bs}")

    # 单批次 MixUp/CutMix 包装器：保持接口与 Sequence 一致，便于直接喂给 model.fit
    class AugmentedTrainSequence(keras.utils.Sequence):
        def __init__(self, base_sequence, enable_mixup=False, enable_cutmix=False,
                     mix_alpha=0.2, cut_alpha=1.0):
            self.base = base_sequence
            self.enable_mixup = enable_mixup
            self.enable_cutmix = enable_cutmix
            self.mix_alpha = max(1e-6, mix_alpha)
            self.cut_alpha = max(1e-6, cut_alpha)

        def __len__(self):
            return len(self.base)

        def on_epoch_end(self):
            if hasattr(self.base, "on_epoch_end"):
                self.base.on_epoch_end()

        @staticmethod
        def _rand_bbox(img_h, img_w, lam):
            cut_ratio = math.sqrt(1.0 - lam)
            cut_w = int(img_w * cut_ratio)
            cut_h = int(img_h * cut_ratio)
            cx = np.random.randint(0, img_w)
            cy = np.random.randint(0, img_h)
            x1 = np.clip(cx - cut_w // 2, 0, img_w)
            y1 = np.clip(cy - cut_h // 2, 0, img_h)
            x2 = np.clip(cx + cut_w // 2, 0, img_w)
            y2 = np.clip(cy + cut_h // 2, 0, img_h)
            return x1, y1, x2, y2

        def __getitem__(self, index):
            x, y = self.base[index]
            if (not self.enable_mixup) and (not self.enable_cutmix):
                return x, y

            x = x.astype(np.float32, copy=True)
            y = y.astype(np.float32, copy=True)
            bs = x.shape[0]
            if bs <= 1:
                return x, y

            perm = np.random.permutation(bs)
            x2 = x[perm]
            y2 = y[perm]

            # 两者都开时随机选择一种，避免扰动过强导致训练不稳定
            if self.enable_mixup and self.enable_cutmix:
                mode = "mixup" if random.random() < 0.5 else "cutmix"
            elif self.enable_mixup:
                mode = "mixup"
            else:
                mode = "cutmix"

            if mode == "mixup":
                lam = np.random.beta(self.mix_alpha, self.mix_alpha)
                x = lam * x + (1.0 - lam) * x2
                y = lam * y + (1.0 - lam) * y2
                return x, y

            # CutMix
            lam = np.random.beta(self.cut_alpha, self.cut_alpha)
            h, w = x.shape[1], x.shape[2]
            x1, y1, x2b, y2b = self._rand_bbox(h, w, lam)
            x[:, y1:y2b, x1:x2b, :] = x2[:, y1:y2b, x1:x2b, :]
            box_area = (x2b - x1) * (y2b - y1)
            lam_adj = 1.0 - (box_area / float(h * w))
            y = lam_adj * y + (1.0 - lam_adj) * y2
            return x, y

    if sys.platform.startswith("win"):
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    elif sys.platform.startswith("darwin"):
        plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC"]
    else:
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 自建 FlowerNet 应使用 [0,1] 归一化；EfficientNet 预训练骨干必须用其官方 preprocess
    if arch == "flowernet":
        def preproc(x):
            return x.astype(np.float32) / 255.0
    else:
        preproc = tf.keras.applications.efficientnet.preprocess_input

    train_gen = ImageDataGenerator(
        preprocessing_function=preproc,
        rotation_range=30,
        width_shift_range=0.20,
        height_shift_range=0.20,
        horizontal_flip=True,
        vertical_flip=False,
        zoom_range=0.20,
        shear_range=0.15,
        brightness_range=[0.75, 1.25],
        channel_shift_range=15.0,  # 降低颜色扰动，保留花卉颜色特征
        fill_mode="reflect",
    )
    val_gen = ImageDataGenerator(preprocessing_function=preproc)

    train_dir = str(OUTPUT_DIR / "train")
    val_dir   = str(OUTPUT_DIR / "val")
    test_dir  = str(OUTPUT_DIR / "test")

    train_generator = train_gen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=bs,
        class_mode="categorical", shuffle=True, seed=SEED,
    )
    val_generator = val_gen.flow_from_directory(
        val_dir, target_size=IMG_SIZE, batch_size=bs,
        class_mode="categorical", shuffle=False,
    )
    test_generator = val_gen.flow_from_directory(
        test_dir, target_size=IMG_SIZE, batch_size=bs,
        class_mode="categorical", shuffle=False,
    )

    # 类别权重（每类张数接近时权重接近，仍计算以防分割后轻微不均）
    labels        = train_generator.classes
    weights       = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    class_weights = dict(enumerate(weights))
    train_data = train_generator
    class_weight_fit = class_weights

    if use_mixup or use_cutmix:
        train_data = AugmentedTrainSequence(
            train_generator,
            enable_mixup=use_mixup,
            enable_cutmix=use_cutmix,
            mix_alpha=mixup_alpha,
            cut_alpha=cutmix_alpha,
        )
        # 混合标签下 class_weight 与样本标签含义不再严格对应，关闭可避免错误加权
        class_weight_fit = None
        print(f"  [增强] 已启用 {'MixUp' if use_mixup else ''}"
              f"{' + ' if use_mixup and use_cutmix else ''}"
              f"{'CutMix' if use_cutmix else ''}。")
    else:
        print("  [增强] 使用基础在线增强（未启用 MixUp/CutMix）。")

    # Cosine Annealing 调度器
    class CosineAnnealingScheduler(keras.callbacks.Callback):
        def __init__(self, total_epochs, max_lr, min_lr=1e-7, warmup=3):
            super().__init__()
            self.total_epochs = total_epochs
            self.max_lr       = max_lr
            self.min_lr       = min_lr
            self.warmup       = warmup

        def on_epoch_begin(self, epoch, logs=None):
            if epoch < self.warmup:
                lr = self.max_lr * (epoch + 1) / self.warmup
            else:
                prog = (epoch - self.warmup) / max(1, self.total_epochs - self.warmup)
                lr   = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * prog))
            try:
                self.model.optimizer.learning_rate.assign(lr)
            except Exception:
                self.model.optimizer.learning_rate = lr

        def on_epoch_end(self, epoch, logs=None):
            try:
                lr = float(self.model.optimizer.learning_rate)
            except Exception:
                lr = self.max_lr
            print(f"  [LR] epoch {epoch+1}: {lr:.2e}")

    class ProgressHintCallback(keras.callbacks.Callback):
        """每个 epoch：先跑完所有 train batch，再整集 val，再可能写 .h5；CPU 上后两段可能很久且条不更新。"""

        def on_test_begin(self, logs=None):
            print(
                "\n  [提示] 本子 epoch 的训练 batch 已全部跑完，正在整集验证（CPU 上可能很慢、"
                "终端像卡住是正常现象）…",
                flush=True,
            )

        def on_test_end(self, logs=None):
            print(
                "  [提示] 验证结束；若本 epoch 的 val_accuracy 为目前最优，"
                "ModelCheckpoint 会写入整个 .h5（数百 MB 时可能再花数分钟）…\n",
                flush=True,
            )

    class TargetValAccuracyCallback(keras.callbacks.Callback):
        """继续训练时：验证准确率达标则结束（省时间）；最优权重仍由 ModelCheckpoint / EarlyStopping 维护。"""

        def __init__(self, target: float):
            super().__init__()
            self.target = float(target)

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            va = logs.get("val_accuracy")
            if va is None:
                return
            if float(va) >= self.target:
                print(
                    f"\n  [目标达成] val_accuracy={float(va):.4f} >= {self.target:.4f} ，"
                    "本 epoch 后停止训练。",
                    flush=True,
                )
                self.model.stop_training = True

    def _efficientnet_backbone_from_model(m):
        for lay in m.layers:
            if isinstance(lay, keras.Model) and "efficientnet" in (lay.name or "").lower():
                return lay
        return None

    custom_objects = {}
    if use_focal:
        try:
            from tensorflow.keras.losses import CategoricalFocalCrossentropy
            loss_fn = CategoricalFocalCrossentropy(alpha=focal_alpha, gamma=focal_gamma)
            print(f"  [Loss] 使用 CategoricalFocalCrossentropy(alpha={focal_alpha}, gamma={focal_gamma})")
        except Exception:
            def focal_loss(y_true, y_pred):
                eps = tf.keras.backend.epsilon()
                y_pred_clip = tf.clip_by_value(y_pred, eps, 1.0 - eps)
                ce = -y_true * tf.math.log(y_pred_clip)
                fl = focal_alpha * tf.pow(1.0 - y_pred_clip, focal_gamma) * ce
                return tf.reduce_mean(tf.reduce_sum(fl, axis=-1))

            loss_fn = focal_loss
            custom_objects["focal_loss"] = focal_loss
            print(f"  [Loss] 使用自定义 Focal Loss(alpha={focal_alpha}, gamma={focal_gamma})")
    else:
        ls = flower_label_smoothing if arch == "flowernet" else 0.1
        loss_fn = CategoricalCrossentropy(label_smoothing=ls)
        print(f"  [Loss] 使用 CategoricalCrossentropy(label_smoothing={ls})")

    base_model = None
    model = None
    resume_path = Path(resume_from) if resume_from else None
    loaded_resume = False

    if resume_path is not None:
        if resume_path.is_file():
            print(f"\n[继续训练] 从权重加载：{resume_path.resolve()}")
            _tg = (
                f"，验证集目标 accuracy ≥ {float(target_val_acc):.4f}"
                if target_val_acc is not None and 0 < float(target_val_acc) <= 1.0
                else ""
            )
            print(
                f"  抛光策略：epoch 上限 {resume_epochs}，初始 lr={resume_lr}，"
                f"val 长期不升则自动降学习率（下限 {resume_min_lr}），"
                f"EarlyStopping patience={resume_patience}{_tg}。"
            )
            co = _load_custom_objects(custom_objects or None)
            model = load_model(str(resume_path), custom_objects=co, compile=False)
            out_dim = int(model.outputs[0].shape[-1])
            if out_dim != num_classes:
                print(
                    f"[错误] 模型输出维度 {out_dim} 与当前类别数 {num_classes} 不一致，"
                    "请使用与训练时相同的类别数与权重文件。"
                )
                sys.exit(1)
            if arch == "efficientnet_b3":
                base_model = _efficientnet_backbone_from_model(model)
                if base_model is None:
                    print("[错误] 未在模型中找到 EfficientNet 骨干，无法解冻微调（请确认 --arch 与权重一致）。")
                    sys.exit(1)
                print(f"  已定位骨干子模型：{base_model.name}")
            loaded_resume = True
        else:
            print(f"[警告] --resume-from 路径不存在：{resume_path}，改为从头训练。")

    if not loaded_resume:
        base_model = None
        if arch == "efficientnet_b3":
            base_model = EfficientNetB3(
                weights="imagenet",
                include_top=False,
                input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            )
            base_model.trainable = False

            inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
            x = base_model(inputs, training=False)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dense(
                1024,
                activation="swish",
                kernel_regularizer=keras.regularizers.l2(1e-4),
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(
                512,
                activation="swish",
                kernel_regularizer=keras.regularizers.l2(1e-4),
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.3)(x)
            outputs = layers.Dense(num_classes, activation="softmax")(x)
            model = Model(inputs=inputs, outputs=outputs)
        elif arch == "flowernet":
            if flower_attn == "se":
                flower_attn = "se" if use_se else "none"
            if flower_head == "multiscale":
                flower_head = "multiscale" if use_multiscale_head else "gap"

            if (
                flower_variant == "small"
                and flower_block == "mbconv"
                and flower_attn in {"se", "none"}
                and flower_head in {"multiscale", "gap"}
            ):
                model = build_flowernet(
                    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                    num_classes=num_classes,
                    width_mult=1.0,
                    depth_mult=1.0,
                    use_se=(flower_attn == "se"),
                    use_multiscale_head=(flower_head == "multiscale"),
                    drop_connect_rate=0.1,
                )
            else:
                model = build_flowernet_v2(
                    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                    num_classes=num_classes,
                    variant=flower_variant,
                    block_type=flower_block,
                    attention_type=flower_attn,
                    head_type=flower_head,
                )
            print(
                f"  [FlowerNet] variant={flower_variant}, block={flower_block}, "
                f"attn={flower_attn}, head={flower_head}"
            )
        else:
            raise ValueError(f"未知架构 arch={arch}，可选: efficientnet_b3, flowernet")

    save_path = str(FLOWERNET_MODEL_SAVE if arch == "flowernet" else MODEL_SAVE)
    histories = []
    global RUN_DIR
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_DIR = BASE_DIR / "runs" / f"train_{run_stamp}"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if CLASS_JSON.exists():
        try:
            shutil.copy2(CLASS_JSON, RUN_DIR / "classes.json")
        except Exception:
            pass
    metrics_csv = RUN_DIR / "metrics.csv"
    run_config_path = RUN_DIR / "run_config.json"
    keras_detail_csv = RUN_DIR / "keras_training_log.csv"
    global_epoch = [0]

    run_cfg = {
        "run_id": run_stamp,
        "arch": arch,
        "num_classes": num_classes,
        "batch_size": bs,
        "img_size": list(IMG_SIZE),
        "target_per_class": TARGET,
        "raw_dir": str(RAW_DIR),
        "dataset_dir": str(OUTPUT_DIR),
        "model_save": save_path,
        "resume_from": str(resume_from) if resume_from else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        with open(run_config_path, "w", encoding="utf-8") as f:
            json.dump(run_cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"  [警告] 写入 run_config.json 失败：{e}")

    class EpochMetricsLogger(keras.callbacks.Callback):
        """每 epoch 写入 metrics.csv 并打印一行，便于 VS Code 终端/CSV 实时监控（论文摘录用）。"""

        def __init__(self, phase_name: str, phase_total: int):
            super().__init__()
            self.phase_name = phase_name
            self.phase_total = max(1, int(phase_total))
            self._metrics_header_written = metrics_csv.exists() and metrics_csv.stat().st_size > 0

        def _current_lr(self):
            try:
                return float(self.model.optimizer.learning_rate)
            except Exception:
                try:
                    return float(keras.backend.get_value(self.model.optimizer.learning_rate))
                except Exception:
                    return float("nan")

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            global_epoch[0] += 1
            lr = self._current_lr()
            row = {
                "epoch": global_epoch[0],
                "phase": self.phase_name,
                "phase_epoch": epoch + 1,
                "phase_epochs": self.phase_total,
                "lr": lr,
                "train_loss": logs.get("loss"),
                "train_acc": logs.get("accuracy"),
                "val_loss": logs.get("val_loss"),
                "val_acc": logs.get("val_accuracy"),
            }
            fieldnames = list(row.keys())
            try:
                with open(metrics_csv, "a", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    if not self._metrics_header_written:
                        w.writeheader()
                        self._metrics_header_written = True
                    w.writerow(row)
            except Exception as e:
                print(f"  [警告] 写入 metrics.csv 失败：{e}", flush=True)

            ta = row["train_acc"]
            va = row["val_acc"]
            vl = row["val_loss"]
            ta_s = f"{float(ta):.4f}" if ta is not None else "n/a"
            va_s = f"{float(va):.4f}" if va is not None else "n/a"
            vl_s = f"{float(vl):.4f}" if vl is not None else "n/a"
            print(
                f"epoch {global_epoch[0]:03d} | {self.phase_name} "
                f"{epoch + 1:03d}/{self.phase_total} "
                f"train_acc={ta_s} val_acc={va_s} val_loss={vl_s} lr={lr:.2e}",
                flush=True,
            )

    print(f"\n  [监控] 论文用指标 CSV : {metrics_csv}")
    print(f"  [监控] 运行配置       : {run_config_path}")
    print("         （VS Code 中打开 metrics.csv，保存训练进程时可实时刷新查看）\n")

    csv_log_append = False

    def _callbacks_with_csv(es_patience, phase_epochs, p_lr, min_lr, warmup, phase_name="train"):
        nonlocal csv_log_append
        cbs = [
            ProgressHintCallback(),
            EpochMetricsLogger(phase_name, phase_epochs),
            EarlyStopping(
                monitor="val_accuracy",
                patience=es_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                save_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            CosineAnnealingScheduler(phase_epochs, p_lr, min_lr, warmup),
            CSVLogger(str(keras_detail_csv), append=csv_log_append),
        ]
        csv_log_append = True
        return cbs

    def _callbacks_for_resume(es_patience, min_lr, target_stop):
        """继续训练：不用余弦调度（与 ReduceLROnPlateau 冲突），改用 plateau 降学习率冲高分。"""
        nonlocal csv_log_append
        plateau_pat = max(4, es_patience // 4)
        cbs = [
            ProgressHintCallback(),
            EpochMetricsLogger("resume", resume_epochs),
            EarlyStopping(
                monitor="val_accuracy",
                patience=es_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                save_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_accuracy",
                mode="max",
                factor=0.5,
                patience=plateau_pat,
                min_lr=min_lr,
                min_delta=1e-5,
                verbose=1,
            ),
            CSVLogger(str(keras_detail_csv), append=csv_log_append),
        ]
        if target_stop is not None and 0 < float(target_stop) <= 1.0:
            cbs.append(TargetValAccuracyCallback(float(target_stop)))
        csv_log_append = True
        return cbs

    if loaded_resume:
        print("\n[继续训练] 抛光微调（跳过从头训练的 Phase1–3）")
        if arch == "efficientnet_b3" and base_model is not None:
            base_model.trainable = True
            for layer in base_model.layers:
                if isinstance(layer, layers.BatchNormalization):
                    layer.trainable = False
        else:
            model.trainable = True
        model.compile(optimizer=Adam(learning_rate=resume_lr), loss=loss_fn, metrics=["accuracy"])
        hr = model.fit(
            train_data,
            epochs=resume_epochs,
            validation_data=val_generator,
            class_weight=class_weight_fit,
            callbacks=_callbacks_for_resume(
                resume_patience,
                resume_min_lr,
                target_val_acc,
            ),
        )
        histories.append(hr)
    elif arch == "efficientnet_b3":
        # Phase 1：冻结主干，训练分类头（论文：20 epoch，lr=5e-4，patience=7）
        p1_ep, p1_lr = 20, 5e-4
        print(f"\nPhase 1: 训练分类头（主干冻结），{p1_ep} epochs，lr={p1_lr}")
        model.compile(optimizer=Adam(learning_rate=p1_lr), loss=loss_fn, metrics=["accuracy"])
        h1 = model.fit(
            train_data,
            epochs=p1_ep,
            validation_data=val_generator,
            class_weight=class_weight_fit,
            callbacks=_callbacks_with_csv(7, p1_ep, p1_lr, 1e-6, 3, "efficientnet_p1"),
        )
        histories.append(h1)

        # Phase 2：解冻后 60 层精调（论文：25 epoch，lr=1e-4，patience=8）
        p2_ep, p2_lr = 25, 1e-4
        print(f"\nPhase 2: 解冻后 60 层，{p2_ep} epochs，lr={p2_lr}")
        base_model.trainable = True
        for layer in base_model.layers[:-60]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=Adam(learning_rate=p2_lr), loss=loss_fn, metrics=["accuracy"])
        h2 = model.fit(
            train_data,
            epochs=p2_ep,
            validation_data=val_generator,
            class_weight=class_weight_fit,
            callbacks=_callbacks_with_csv(8, p2_ep, p2_lr, 1e-7, 2, "efficientnet_p2"),
        )
        histories.append(h2)

        # Phase 3：全量微调（BN 仍冻结；论文：20 epoch，lr=5e-6，patience=8）
        p3_ep, p3_lr = 20, 5e-6
        print(f"\nPhase 3: 全量微调，{p3_ep} epochs，lr={p3_lr}")
        base_model.trainable = True
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=Adam(learning_rate=p3_lr), loss=loss_fn, metrics=["accuracy"])
        h3 = model.fit(
            train_data,
            epochs=p3_ep,
            validation_data=val_generator,
            class_weight=class_weight_fit,
            callbacks=_callbacks_with_csv(8, p3_ep, p3_lr, 1e-8, 2, "efficientnet_p3"),
        )
        histories.append(h3)
    else:
        # FlowerNet 训练策略（计划）：阶段1 主力拟合 → 阶段2 降学习率精调 → 阶段3 可选极低学习率抛光
        phases = [
            ("flowernet_p1", "FlowerNet 阶段1（主力）", flower_p1_epochs, flower_p1_lr, 1e-7, 3, 10),
            ("flowernet_p2", "FlowerNet 阶段2（精调）", flower_p2_epochs, flower_p2_lr, 1e-8, 2, 10),
        ]
        if flower_p3_epochs and flower_p3_epochs > 0:
            phases.append(
                ("flowernet_p3", "FlowerNet 阶段3（抛光）", flower_p3_epochs, flower_p3_lr, 1e-9, 2, 8),
            )
        for phase_id, title, ep, lr, min_lr, warmup, patience in phases:
            if ep <= 0:
                continue
            print(f"\n{title}，epochs={ep}, lr={lr}")
            model.compile(optimizer=Adam(learning_rate=lr), loss=loss_fn, metrics=["accuracy"])
            h = model.fit(
                train_data,
                epochs=ep,
                validation_data=val_generator,
                class_weight=class_weight_fit,
                callbacks=_callbacks_with_csv(patience, ep, lr, min_lr, warmup, phase_id),
            )
            histories.append(h)

    # 测试集评估
    try:
        co = _load_custom_objects(custom_objects or None)
        model = load_model(save_path, custom_objects=co)
    except Exception:
        # 若某些 TF 版本对自定义 loss 的序列化不兼容，则退回当前内存模型评估
        print("  [提示] 重新加载模型失败，改为使用当前内存模型进行测试评估。")
    print("\n在测试集上评估 ...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=1)
    print(f"\n{'='*55}")
    print(f"  测试集 Loss    : {test_loss:.4f}")
    print(f"  测试集 Accuracy: {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"{'='*55}")

    # 训练曲线
    acc      = sum([h.history["accuracy"]     for h in histories], [])
    val_acc  = sum([h.history["val_accuracy"] for h in histories], [])
    loss     = sum([h.history["loss"]         for h in histories], [])
    val_loss = sum([h.history["val_loss"]     for h in histories], [])
    ep = range(1, len(acc) + 1)
    p1 = len(histories[0].history["accuracy"])
    p2 = p1 + (len(histories[1].history["accuracy"]) if len(histories) > 1 else 0)

    curve_suffix = "（继续训练）" if loaded_resume else ""
    curve_title = (
        f"FlowerNet {num_classes}类（{TARGET}张/类）训练曲线{curve_suffix}"
        if arch == "flowernet"
        else f"EfficientNetB3 {num_classes}类（{TARGET}张/类）训练曲线{curve_suffix}"
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(curve_title, fontsize=14)
    ax = axes[0]
    ax.plot(ep, acc,     "b-o", label="训练准确率", markersize=3)
    ax.plot(ep, val_acc, "r-o", label="验证准确率", markersize=3)
    if len(histories) > 1:
        ax.axvline(x=p1, color="green",  linestyle="--", alpha=0.6, label="Phase2 开始")
    if len(histories) > 2:
        ax.axvline(x=p2, color="orange", linestyle="--", alpha=0.6, label="Phase3 开始")
    ax.set_title("准确率"); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(True)
    ax = axes[1]
    ax.plot(ep, loss,     "b-o", label="训练损失", markersize=3)
    ax.plot(ep, val_loss, "r-o", label="验证损失", markersize=3)
    if len(histories) > 1:
        ax.axvline(x=p1, color="green",  linestyle="--", alpha=0.6, label="Phase2 开始")
    if len(histories) > 2:
        ax.axvline(x=p2, color="orange", linestyle="--", alpha=0.6, label="Phase3 开始")
    ax.set_title("损失"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True)
    plt.tight_layout()
    curve_path = BASE_DIR / ("training_curves_2k_flowernet.png" if arch == "flowernet" else "training_curves_2k.png")
    plt.savefig(curve_path, dpi=200)
    plt.close()
    print(f"训练曲线已保存：{curve_path}")
    print(f"每 epoch 论文指标 CSV：{metrics_csv}")
    print(f"Keras 详细日志 CSV   ：{keras_detail_csv}")
    _print_generalization_summary(acc, val_acc, loss, val_loss, test_acc, test_loss)
    return model, Path(save_path), bs


def run_auto_evaluate_and_log(args, model_path: Path):
    """
    训练后自动调用 evaluate_model.py，并将关键指标汇总到 CSV。
    """
    eval_script = BASE_DIR / "evaluate_model.py"
    if not eval_script.exists():
        print(f"[后处理] 未找到 {eval_script.name}，跳过自动评估与CSV记录。")
        return

    eval_dir = BASE_DIR / "eval_results"
    eval_dir.mkdir(exist_ok=True)
    summary_json = eval_dir / "latest_eval_summary.json"
    eval_pp = "rescale" if "flowernet" in model_path.name.lower() else "efficientnet"

    cmd = [
        sys.executable,
        str(eval_script),
        "--model", str(model_path),
        "--json", str(CLASS_JSON),
        "--dataset", str(OUTPUT_DIR / "test"),
        "--batch", str(getattr(args, "train_batch_size", BATCH_SIZE)),
        "--worst", "10",
        "--preprocess", eval_pp,
        "--summary-json", str(summary_json),
    ]

    print("\n[后处理] 开始自动评估并汇总实验结果 ...")
    print("  命令:", " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"  [警告] evaluate_model.py 退出码 {result.returncode}，跳过 CSV 写入。")
            return
    except Exception as e:
        print(f"  [警告] 调用 evaluate_model.py 失败：{e}")
        return

    if not summary_json.exists():
        print(f"  [警告] 未生成摘要文件：{summary_json}")
        return

    try:
        with open(summary_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
    except Exception as e:
        print(f"  [警告] 读取摘要文件失败：{e}")
        return

    row = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": str(model_path),
        "dataset_test_path": str(OUTPUT_DIR / "test"),
        "arch": str(args.arch),
        "use_se": int(bool(getattr(args, "use_se", True))),
        "use_multiscale_head": int(bool(getattr(args, "use_multiscale_head", True))),
        "flower_variant": str(getattr(args, "flower_variant", "small")),
        "flower_block": str(getattr(args, "flower_block", "mbconv")),
        "flower_attn": str(getattr(args, "flower_attn", "se")),
        "flower_head": str(getattr(args, "flower_head", "multiscale")),
        "flower_label_smoothing": float(getattr(args, "flower_label_smoothing", 0.05)),
        "flower_p1_epochs": int(getattr(args, "flower_p1_epochs", 35)),
        "flower_p1_lr": float(getattr(args, "flower_p1_lr", 3e-4)),
        "flower_p2_epochs": int(getattr(args, "flower_p2_epochs", 30)),
        "flower_p2_lr": float(getattr(args, "flower_p2_lr", 5e-5)),
        "flower_p3_epochs": int(getattr(args, "flower_p3_epochs", 15)),
        "flower_p3_lr": float(getattr(args, "flower_p3_lr", 1e-5)),
        "mixup": int(bool(args.mixup)),
        "cutmix": int(bool(args.cutmix)),
        "mixup_alpha": float(args.mixup_alpha),
        "cutmix_alpha": float(args.cutmix_alpha),
        "focal_loss": int(bool(args.focal_loss)),
        "focal_gamma": float(args.focal_gamma),
        "focal_alpha": float(args.focal_alpha),
        "top1_acc": float(summary.get("top1_acc", 0.0)),
        "top3_acc": float(summary.get("top3_acc", 0.0)),
        "top5_acc": float(summary.get("top5_acc", 0.0)),
        "eval_test_loss": float(summary.get("test_loss", 0.0)),
        "macro_f1": float(summary.get("macro_f1", 0.0)),
        "weighted_f1": float(summary.get("weighted_f1", 0.0)),
        "worst10_mean_acc": float(summary.get("worst_n_mean_acc", 0.0)),
        "num_classes": int(summary.get("num_classes", 0)),
        "total_samples": int(summary.get("total_samples", 0)),
    }

    headers = list(row.keys())
    write_header = not EXPERIMENT_CSV.exists()
    try:
        with open(EXPERIMENT_CSV, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"  [完成] 已追加实验记录到：{EXPERIMENT_CSV}")
    except Exception as e:
        print(f"  [警告] 写入实验 CSV 失败：{e}")


# ══════════════════════════════════════════════════════════════════
# 主程序
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="花卉多类（默认 102 类）训练流程")
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="可写输出目录（模型/CSV/runs）；默认 daima/",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="已划分的 dataset_2k 路径；默认 <work-dir>/dataset_2k",
    )
    parser.add_argument(
        "--code-dir",
        type=str,
        default=None,
        help="含 custom_flower_model_framework.py 的目录；默认 daima/",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help=f"原始图根目录；默认 {PROJECT_ROOT / 'raw_flowers_102'}",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=None,
        help="每类目标张数（默认 60）。可设为 50；论文大规模实验可设为 2000。",
    )
    parser.add_argument("--skip-train", action="store_true", help="仅准备数据集，跳过训练")
    parser.add_argument(
        "--dataset-ready",
        action="store_true",
        help="仅使用已有 dataset_2k/（train,val,test），跳过 raw_flowers_102 检查与增强/分割；"
             "适用于 Kaggle 等只上传代码+分割后数据的场景。",
    )
    parser.add_argument("--arch", type=str, default="efficientnet_b3",
                        choices=["efficientnet_b3", "flowernet"],
                        help="模型架构：efficientnet_b3 或 flowernet（自建）")
    parser.add_argument("--ablate-se", action="store_true",
                        help="仅对 flowernet 生效：关闭 SE 注意力（用于消融）")
    parser.add_argument("--ablate-mshead", action="store_true",
                        help="仅对 flowernet 生效：关闭多尺度分类头 GAP+GMP（用于消融）")
    parser.add_argument("--flower-variant", type=str, default="small",
                        choices=["tiny", "small", "base"],
                        help="仅对 flowernet 生效：模型规模")
    parser.add_argument("--flower-block", type=str, default="mbconv",
                        choices=["mbconv", "fused_mbconv", "convnext"],
                        help="仅对 flowernet 生效：主干 block 类型")
    parser.add_argument("--flower-attn", type=str, default="se",
                        choices=["none", "se", "eca", "cbam"],
                        help="仅对 flowernet 生效：注意力类型")
    parser.add_argument("--flower-head", type=str, default="multiscale",
                        choices=["gap", "multiscale"],
                        help="仅对 flowernet 生效：分类头类型")
    parser.add_argument("--flower-label-smoothing", type=float, default=0.05,
                        help="仅 flowernet + 交叉熵：label smoothing（EfficientNet 路径固定 0.1）")
    parser.add_argument("--flower-p1-epochs", type=int, default=35, help="FlowerNet 阶段1 epoch 数")
    parser.add_argument("--flower-p1-lr", type=float, default=3e-4, help="FlowerNet 阶段1 峰值学习率")
    parser.add_argument("--flower-p2-epochs", type=int, default=30, help="FlowerNet 阶段2 epoch 数")
    parser.add_argument("--flower-p2-lr", type=float, default=5e-5, help="FlowerNet 阶段2 峰值学习率")
    parser.add_argument("--flower-p3-epochs", type=int, default=15,
                        help="FlowerNet 阶段3 epoch 数；设为 0 则跳过阶段3")
    parser.add_argument("--flower-p3-lr", type=float, default=1e-5, help="FlowerNet 阶段3 峰值学习率")
    parser.add_argument("--mixup", action="store_true", help="训练时启用 MixUp")
    parser.add_argument("--cutmix", action="store_true", help="训练时启用 CutMix")
    parser.add_argument("--mixup-alpha", type=float, default=0.2, help="MixUp beta 分布 alpha 参数")
    parser.add_argument("--cutmix-alpha", type=float, default=1.0, help="CutMix beta 分布 alpha 参数")
    parser.add_argument("--focal-loss", action="store_true", help="使用 Focal Loss 替代交叉熵")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal Loss gamma 参数")
    parser.add_argument("--focal-alpha", type=float, default=0.25, help="Focal Loss alpha 参数")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="从已有 .h5 继续微调（须与 --arch 一致）；使用 ReduceLROnPlateau + 可选 --target-val-acc 达标即停。",
    )
    parser.add_argument("--resume-epochs", type=int, default=60, help="继续训练的 epoch 上限")
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=2e-5,
        help="继续训练初始学习率（Adam；val 不降时会由 ReduceLROnPlateau 自动减半）",
    )
    parser.add_argument(
        "--resume-min-lr",
        type=float,
        default=1e-9,
        help="继续训练时学习率下限（ReduceLROnPlateau 的 min_lr）",
    )
    parser.add_argument(
        "--resume-warmup",
        type=int,
        default=2,
        help="保留参数；继续训练当前使用 ReduceLROnPlateau，不再使用余弦 warmup。",
    )
    parser.add_argument("--resume-patience", type=int, default=18, help="继续训练 EarlyStopping patience")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="训练/验证/测试 DataGenerator 的 batch_size；默认脚本内 BATCH_SIZE（有 GPU 时可适当增大）",
    )
    parser.add_argument(
        "--target-val-acc",
        type=float,
        default=0.80,
        help="与 --resume-from 联用：val_accuracy≥该值时提前结束（默认 0.80）；设为 0 关闭",
    )
    args = parser.parse_args()

    configure_paths(
        work_dir=args.work_dir,
        data_dir=args.data_dir,
        code_dir=args.code_dir,
        raw_dir=args.raw_dir,
        target_per_class=args.target_per_class,
    )

    print("=" * 65)
    print("花卉分类模型 —— 均衡数据集 + FlowerNet/EfficientNet 训练")
    print("=" * 65)

    if args.dataset_ready:
        validate_dataset_2k_ready()
    else:
        check_raw()
        augment_to_2000()
        split_dataset()
    num_classes, class_indices = build_class_indices()
    selected_model = FLOWERNET_MODEL_SAVE if args.arch == "flowernet" else MODEL_SAVE
    update_predict_gui(class_indices, model_filename=selected_model.name)

    if not args.skip_train:
        args.train_batch_size = args.batch_size if args.batch_size is not None else BATCH_SIZE
        _tgt = None if args.target_val_acc <= 0 else float(args.target_val_acc)
        model, saved_model_path, _ = train_model(
            num_classes,
            arch=args.arch,
            use_se=(not args.ablate_se),
            use_multiscale_head=(not args.ablate_mshead),
            flower_variant=args.flower_variant,
            flower_block=args.flower_block,
            flower_attn=args.flower_attn,
            flower_head=args.flower_head,
            flower_label_smoothing=args.flower_label_smoothing,
            flower_p1_epochs=args.flower_p1_epochs,
            flower_p1_lr=args.flower_p1_lr,
            flower_p2_epochs=args.flower_p2_epochs,
            flower_p2_lr=args.flower_p2_lr,
            flower_p3_epochs=args.flower_p3_epochs,
            flower_p3_lr=args.flower_p3_lr,
            use_mixup=args.mixup,
            use_cutmix=args.cutmix,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            use_focal=args.focal_loss,
            focal_gamma=args.focal_gamma,
            focal_alpha=args.focal_alpha,
            resume_from=args.resume_from,
            resume_epochs=args.resume_epochs,
            resume_lr=args.resume_lr,
            resume_min_lr=args.resume_min_lr,
            resume_warmup=args.resume_warmup,
            resume_patience=args.resume_patience,
            batch_size=args.batch_size,
            target_val_acc=_tgt,
        )
        args.use_se = not args.ablate_se
        args.use_multiscale_head = not args.ablate_mshead
        if args.flower_attn == "se":
            args.flower_attn = "se" if args.use_se else "none"
        if args.flower_head == "multiscale":
            args.flower_head = "multiscale" if args.use_multiscale_head else "gap"
        run_auto_evaluate_and_log(args, saved_model_path)

    print("\n[完成]")
    print(f"  数据集  : {OUTPUT_DIR}")
    print(f"  类别索引: {CLASS_JSON}")
    if not args.skip_train:
        print(f"  模型文件: {selected_model}")
