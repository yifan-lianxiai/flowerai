"""
花卉分类模型 —— 测试集评估脚本

输出与指标：
  1. 基础：Top-1 / Top-3 / Top-5 准确率；宏平均与加权平均的精确率、召回率、F1
  2. 每类：sklearn classification_report（精确率 / 召回率 / F1）
  3. 混淆矩阵：保存 .npy；可选保存按行归一化热力图 .png（类数多时可 --skip-confusion-plot）
  4. 损失：在测试集上 model.evaluate 得到 loss（与训练时相同损失定义）
  5. 泛化相关摘要：最差 N 类的平均准确率 worst_n_mean_acc（写入 JSON 供训练实验 CSV 使用）

结果目录：eval_results/（报告、混淆矩阵、latest_eval_summary.json）
"""

import os
import sys
import json
import argparse
import time
import numpy as np
from pathlib import Path
from datetime import datetime

# ── 中英文映射（与 predict_gui.py 保持一致） ────────────────────────────────
EN_TO_CN = {
    "alpine_sea_holly": "高山刺芹", "anthurium": "红掌花",
    "artichoke": "菜蓟", "azalea": "杜鹃花",
    "ball_moss": "球苔", "balloon_flower": "气球花",
    "barbeton_daisy": "芭比顿雏菊", "bearded_iris": "鸢尾花",
    "bee_balm": "蜜蜂花", "bird_of_paradise": "天堂鸟花",
    "bishop_of_llandaff": "兰达夫主教", "black-eyed_susan": "黑眼苏珊",
    "blackberry_lily": "黑莓百合", "blanket_flower": "毯花",
    "bolero_deep_blue": "波莱罗深蓝", "bougainvillea": "三角梅",
    "bromelia": "凤梨科", "buttercup": "毛茛",
    "californian_poppy": "加州罂粟", "camellia": "山茶花",
    "canna_lily": "美人蕉", "canterbury_bells": "风铃草",
    "cape_flower": "好望角花", "carnation": "康乃馨",
    "cautleya_spicata": "穗序虎头蕉", "clematis": "铁线莲",
    "colts_foot": "款冬", "columbine": "耧斗菜",
    "common_dandelion": "蒲公英", "corn_poppy": "虞美人",
    "cyclamen": "仙客来", "daffodil": "水仙花",
    "desert-rose": "沙漠玫瑰", "english_marigold": "金盏花",
    "fire_lily": "火百合", "foxglove": "毛地黄",
    "frangipani": "鸡蛋花", "fritillary": "贝母",
    "garden_phlox": "天蓝绣球", "gaura": "山桃草",
    "gazania": "勋章菊", "geranium": "天竺葵",
    "giant_white_arum_lily": "白鹤芋", "globe-flower": "球花",
    "globe_thistle": "蓝刺头", "grape_hyacinth": "葡萄风信子",
    "great_masterwort": "大星芹", "hard-leaved_pocket_orchid": "硬叶兜兰",
    "hibiscus": "木槿", "hippeastrum": "朱顶红",
    "japanese_anemone": "秋牡丹", "king_protea": "帝王花",
    "lenten_rose": "圣诞玫瑰", "lotus": "荷花",
    "love_in_the_mist": "黑种草", "magnolia": "玉兰花",
    "mallow": "锦葵", "marigold": "万寿菊",
    "mexican_aster": "墨西哥紫菀", "mexican_petunia": "墨西哥矮牵牛",
    "monkshood": "乌头", "moon_orchid": "月兰",
    "morning_glory": "牵牛花", "orange_dahlia": "橙色大丽花",
    "osteospermum": "非洲雏菊", "oxeye_daisy": "春白菊",
    "passion_flower": "西番莲", "pelargonium": "天竺葵属",
    "peruvian_lily": "六出花", "petunia": "矮牵牛",
    "pincushion_flower": "针垫花", "pink-yellow_dahlia_": "粉黄大丽花",
    "pink_primrose": "粉色报春花", "poinsettia": "一品红",
    "primula": "报春花", "prince_of_wales_feathers": "威尔士王子羽",
    "purple_coneflower": "紫锥花", "red_ginger": "红姜花",
    "rose": "玫瑰", "ruby-lipped_cattleya": "红唇卡特兰",
    "siam_tulip": "暹罗郁金香", "silverbush": "银叶菊",
    "snapdragon": "金鱼草", "spear_thistle": "蓟花",
    "spring_crocus": "番红花", "stemless_gentian": "无茎龙胆",
    "sunflower": "向日葵", "sweet_pea": "香豌豆",
    "sweet_william": "美洲石竹", "sword_lily": "剑兰",
    "thorn_apple": "曼陀罗", "tiger_lily": "卷丹",
    "toad_lily": "蟾蜍百合", "tree_mallow": "树锦葵",
    "tree_poppy": "树罂粟", "trumpet_creeper": "凌霄花",
    "wallflower": "桂竹香", "water_lily": "睡莲",
    "watercress": "水芹", "wild_pansy": "三色堇",
    "windflower": "银莲花", "yellow_iris": "黄鸢尾",
    "lilac": "紫丁香", "chinese_rose": "月季",
}

# ══════════════════════════════════════════════════════════════════════════════
# 参数解析
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    BASE = Path(__file__).parent
    parser = argparse.ArgumentParser(description="花卉识别模型准确率评估")
    parser.add_argument("--model",   default=str(BASE / "flower_model_2k.h5"),
                        help="模型文件路径 (.h5)")
    parser.add_argument("--json",    default=str(BASE / "class_indices_2k.json"),
                        help="类别索引 JSON 文件路径")
    parser.add_argument("--dataset", default=str(BASE / "dataset_2k" / "test"),
                        help="测试集目录（ImageFolder 格式：每个子目录为一个类别）")
    parser.add_argument("--batch",   type=int, default=32, help="推理批次大小")
    parser.add_argument("--worst",   type=int, default=10, help="显示准确率最低的前 N 个类别")
    parser.add_argument("--preprocess", default="efficientnet",
                        choices=["efficientnet", "rescale"],
                        help="图片预处理方式：efficientnet（EfficientNet标准化）或 rescale（/255）")
    parser.add_argument("--summary-json", default=None,
                        help="评估完成后将摘要指标写入此 JSON 文件路径（供训练脚本读取）")
    parser.add_argument(
        "--skip-confusion-plot",
        action="store_true",
        help="不生成混淆矩阵 PNG（仍会保存 .npy，类数很多时可略省时间）",
    )
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════════════
def load_class_names(json_path):
    """从 class_indices_104.json 读取类别名列表（按索引排序）"""
    with open(json_path, "r", encoding="utf-8") as f:
        ci = json.load(f)
    sorted_items = sorted(ci.items(), key=lambda x: x[1])
    en_names = [k for k, _ in sorted_items]
    cn_names = [EN_TO_CN.get(k, k) for k in en_names]
    return en_names, cn_names


def build_test_generator(test_dir, img_size, batch_size, preprocess="efficientnet"):
    """用 Keras ImageDataGenerator 构建测试集 generator（不做数据增强）"""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    if preprocess == "efficientnet":
        from tensorflow.keras.applications.efficientnet import preprocess_input
        datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    gen = datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,          # 保持顺序，方便对齐真实标签
    )
    return gen


def top_k_accuracy(y_true_idx, y_pred_probs, k=5):
    """计算 Top-K 准确率"""
    top_k_preds = np.argsort(y_pred_probs, axis=1)[:, -k:]
    correct = sum(y_true_idx[i] in top_k_preds[i] for i in range(len(y_true_idx)))
    return correct / len(y_true_idx)


def print_ranked_accuracy(en_names, cn_names, per_class_acc, sample_counts):
    """将所有类别按准确率从高到低排序并打印"""
    ranked = sorted(
        zip(en_names, cn_names, per_class_acc, sample_counts),
        key=lambda x: x[2],
        reverse=True,
    )
    print()
    print("=" * 78)
    print("  各花卉类别准确率排名（从高到低）")
    print("=" * 78)
    print(f"  {'排名':<5} {'类别(中文)':<12} {'类别(英文)':<35} {'样本数':>6}  {'准确率':>8}  进度条")
    print("  " + "-" * 78)
    for rank, (en, cn, acc, cnt) in enumerate(ranked, 1):
        bar = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
        print(f"  {rank:<5} {cn:<12} {en:<35} {cnt:>6}  {acc:>7.2%}  [{bar}]")
    print("=" * 78)
    return ranked


# ══════════════════════════════════════════════════════════════════════════════
# 主评估流程
# ══════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()
    BASE = Path(__file__).parent
    REPORT_DIR = BASE / "eval_results"
    REPORT_DIR.mkdir(exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("  花卉识别模型 —— 分类指标评估（准确率 / 精确率 / 召回率 / F1 / 混淆矩阵 / Loss）")
    print("=" * 60)
    print(f"  模型路径   : {args.model}")
    print(f"  类别索引   : {args.json}")
    print(f"  测试集目录 : {args.dataset}")
    print(f"  批次大小   : {args.batch}")
    print(f"  预处理方式 : {args.preprocess}")
    print()

    # ── 1. 检查路径 ──────────────────────────────────────────────────────────
    for path, label in [(args.model, "模型文件"), (args.json, "类别索引JSON"),
                        (args.dataset, "测试集目录")]:
        if not os.path.exists(path):
            print(f"[错误] {label} 不存在：{path}")
            sys.exit(1)

    # ── 2. 加载 TensorFlow / Keras ───────────────────────────────────────────
    print("[1/6] 加载 TensorFlow 和模型 ...")
    t0 = time.time()
    import tensorflow as tf
    from model_load_compat import load_keras_h5
    model = load_keras_h5(args.model, compile=True)
    img_size = model.input_shape[1:3]   # 自动读取训练时尺寸，如 (300, 300)
    print(f"      模型加载完成，输入尺寸：{img_size}，耗时 {time.time()-t0:.1f}s")

    # ── 3. 加载类别名 ─────────────────────────────────────────────────────────
    print("[2/6] 加载类别索引 ...")
    en_names, cn_names = load_class_names(args.json)
    num_classes = len(en_names)
    print(f"      共 {num_classes} 个类别")

    # ── 4. 构建测试集 generator ──────────────────────────────────────────────
    print("[3/6] 构建测试集 generator ...")
    gen = build_test_generator(args.dataset, img_size, args.batch, args.preprocess)
    total_samples = gen.samples
    print(f"      测试样本总数：{total_samples}")

    # 对齐 generator 的类别顺序与 JSON 的类别顺序
    gen_ci   = gen.class_indices                        # {en_name: gen_label}
    json_ci  = {en: idx for idx, en in enumerate(en_names)}

    # 检查类别是否一致
    gen_classes  = set(gen_ci.keys())
    json_classes = set(json_ci.keys())
    if gen_classes != json_classes:
        missing_in_gen  = json_classes - gen_classes
        missing_in_json = gen_classes  - json_classes
        if missing_in_gen:
            print(f"  [警告] 以下类别在测试目录中缺失：{missing_in_gen}")
        if missing_in_json:
            print(f"  [警告] 以下类别在 JSON 中缺失：{missing_in_json}")

    # 构造 remap 数组：gen_label → json_label
    remap = np.zeros(num_classes, dtype=int)
    for en, gen_label in gen_ci.items():
        remap[gen_label] = json_ci.get(en, gen_label)

    # ── 5. 推理 ───────────────────────────────────────────────────────────────
    print("[4/6] 开始推理（可能需要几分钟）...")
    gen.reset()
    t_infer = time.time()

    all_probs = []
    steps = len(gen)
    for step in range(steps):
        batch_x, _ = next(gen)
        probs = model.predict(batch_x, verbose=0)
        all_probs.append(probs)
        done = min((step + 1) * args.batch, total_samples)
        pct  = done / total_samples * 100
        bar  = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        print(f"\r      [{bar}] {done}/{total_samples} ({pct:.1f}%)", end="", flush=True)

    print(f"\n      推理完成，耗时 {time.time()-t_infer:.1f}s")

    all_probs  = np.concatenate(all_probs, axis=0)[:total_samples]
    y_true_gen = gen.classes[:total_samples]
    y_true     = remap[y_true_gen]
    y_pred     = np.argmax(all_probs, axis=1)

    # ── 6. 分类指标（准确率 / 精确率 / 召回率 / F1、混淆矩阵） ─────────────────
    print("[5/6] 计算分类指标与混淆矩阵 ...")
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    top1_acc = accuracy_score(y_true, y_pred)
    top3_acc = top_k_accuracy(y_true, all_probs, k=3)
    top5_acc = top_k_accuracy(y_true, all_probs, k=5)

    labels_list = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    cm_npy = REPORT_DIR / f"confusion_matrix_{ts}.npy"
    np.save(cm_npy, cm)

    pr_macro, rc_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=labels_list, zero_division=0
    )
    pr_w, rc_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", labels=labels_list, zero_division=0
    )

    per_class_acc = np.zeros(num_classes)
    per_class_count = np.zeros(num_classes, dtype=int)
    for c in range(num_classes):
        mask = y_true == c
        per_class_count[c] = int(mask.sum())
        if mask.sum() > 0:
            per_class_acc[c] = (y_pred[mask] == c).sum() / mask.sum()

    report = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=en_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=en_names,
        zero_division=0,
        output_dict=True,
    )

    worst_idx = np.argsort(per_class_acc)[: args.worst]
    worst_classes = [(en_names[i], cn_names[i], per_class_acc[i]) for i in worst_idx]
    worst_n_mean_acc = float(np.mean([per_class_acc[i] for i in worst_idx])) if len(worst_idx) else 0.0

    # ── 7. 测试集损失（与 compile 时 loss 一致） ─────────────────────────────
    print("[6/6] 在测试集上计算 loss（model.evaluate）...")
    gen.reset()
    test_loss, test_keras_acc = model.evaluate(gen, verbose=1, steps=len(gen))

    # ── 8. 混淆矩阵热力图（按真实类行归一化，对角线即该类召回） ───────────────
    confusion_png_path = None
    if not args.skip_confusion_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        row_sum = cm.sum(axis=1, keepdims=True).astype(np.float64)
        cm_norm = np.divide(
            cm.astype(np.float64),
            row_sum,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sum > 0,
        )
        side = float(max(12.0, min(36.0, 0.12 * num_classes + 8.0)))
        fig, ax = plt.subplots(figsize=(side, side * 0.92), dpi=110)
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", aspect="auto", vmin=0, vmax=1)
        ax.set_xlabel("预测类别 (class index)")
        ax.set_ylabel("真实类别 (class index)")
        ax.set_title("混淆矩阵（按行归一化，对角线为各类召回）")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        tick_step = max(1, num_classes // 25)
        ticks = np.arange(0, num_classes, tick_step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        plt.tight_layout()
        confusion_png_path = REPORT_DIR / f"confusion_matrix_normalized_{ts}.png"
        plt.savefig(confusion_png_path, dpi=120)
        plt.close()
        print(f"  ✓ 混淆矩阵图 → {confusion_png_path}")
    print(f"  ✓ 混淆矩阵计数 .npy → {cm_npy}")

    # ── 9. 打印整体摘要 ───────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  ★  评 估 结 果 摘 要  ★")
    print("=" * 60)
    print(f"  测试样本总数 : {total_samples}")
    print(f"  测试集 Loss   : {test_loss:.6f}  （model.evaluate，与训练损失一致）")
    print(f"  测试集 Acc    : {test_keras_acc:.4f}  （与 Top-1 {top1_acc:.4f} 数值应接近）")
    print(f"  Top-1 准确率 : {top1_acc:.4f}  ({top1_acc:.2%})")
    print(f"  Top-3 准确率 : {top3_acc:.4f}  ({top3_acc:.2%})")
    print(f"  Top-5 准确率 : {top5_acc:.4f}  ({top5_acc:.2%})")
    print(f"  宏平均 精确率 / 召回率 / F1 : {pr_macro:.4f} / {rc_macro:.4f} / {f1_macro:.4f}")
    print(f"  加权平均 精确率 / 召回率 / F1 : {pr_w:.4f} / {rc_w:.4f} / {f1_w:.4f}")
    print(f"  最差 {args.worst} 类平均准确率 (worst_n_mean_acc): {worst_n_mean_acc:.4f}")
    print(f"  类别数       : {num_classes}")
    print()
    print("  （各类别精确率/召回率/F1 全文见报告文件中的 classification_report）")
    macro_line = report_dict.get("macro avg", {})
    weighted_line = report_dict.get("weighted avg", {})
    if macro_line and weighted_line:
        print(f"  macro avg    : P={macro_line.get('precision', 0):.4f} R={macro_line.get('recall', 0):.4f} F1={macro_line.get('f1-score', 0):.4f}")
        print(f"  weighted avg : P={weighted_line.get('precision', 0):.4f} R={weighted_line.get('recall', 0):.4f} F1={weighted_line.get('f1-score', 0):.4f}")

    # ── 10. 按准确率从高到低排序输出全部类别 ─────────────────────────────────
    ranked = print_ranked_accuracy(en_names, cn_names, per_class_acc, per_class_count)

    # ── 11. 打印最差 N 个类别 ─────────────────────────────────────────────────
    print()
    print(f"  ▼ 准确率最低的 {args.worst} 个类别：")
    print(f"  {'类别(英文)':<35} {'类别(中文)':<12} {'准确率':>8}")
    print("  " + "-" * 60)
    for en, cn, acc in worst_classes:
        bar = "▓" * int(acc * 20) + "░" * (20 - int(acc * 20))
        print(f"  {en:<35} {cn:<12} {acc:>7.2%}  [{bar}]")
    print("=" * 60)

    # ── 12. 保存文本报告 ──────────────────────────────────────────────────────
    report_txt = REPORT_DIR / f"evaluation_report_{ts}.txt"
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("花卉识别模型 —— 分类评估报告\n")
        f.write(f"生成时间  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"模型路径  : {args.model}\n")
        f.write(f"测试集    : {args.dataset}\n")
        f.write(f"样本总数  : {total_samples}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"测试集 Loss (evaluate) : {test_loss:.6f}\n")
        f.write(f"测试集 Acc (evaluate)  : {test_keras_acc:.6f}\n")
        f.write(f"Top-1 准确率 : {top1_acc:.4f} ({top1_acc:.2%})\n")
        f.write(f"Top-3 准确率 : {top3_acc:.4f} ({top3_acc:.2%})\n")
        f.write(f"Top-5 准确率 : {top5_acc:.4f} ({top5_acc:.2%})\n")
        f.write(f"宏平均  P/R/F1 : {pr_macro:.4f} / {rc_macro:.4f} / {f1_macro:.4f}\n")
        f.write(f"加权平均 P/R/F1 : {pr_w:.4f} / {rc_w:.4f} / {f1_w:.4f}\n")
        f.write(f"最差 {args.worst} 类平均准确率 : {worst_n_mean_acc:.4f}\n")
        f.write(f"混淆矩阵 .npy : {cm_npy}\n")
        if confusion_png_path:
            f.write(f"混淆矩阵图   : {confusion_png_path}\n")
        f.write("\n" + "=" * 70 + "\n")
        f.write("各花卉类别准确率排名（从高到低）\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'排名':<5} {'类别(中文)':<12} {'类别(英文)':<35} {'样本数':>6}  {'准确率':>8}\n")
        f.write("-" * 70 + "\n")
        for rank, (en, cn, acc, cnt) in enumerate(ranked, 1):
            f.write(f"{rank:<5} {cn:<12} {en:<35} {cnt:>6}  {acc:>8.2%}\n")
        f.write("\n" + "=" * 70 + "\n")
        f.write(f"准确率最低的 {args.worst} 个类别\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'类别(英文)':<35} {'类别(中文)':<12} {'准确率':>8}\n")
        f.write("-" * 58 + "\n")
        for en, cn, acc in worst_classes:
            f.write(f"{en:<35} {cn:<12} {acc:>8.2%}\n")
        f.write("\n" + "=" * 70 + "\n")
        f.write("各类别详细报告（精确率 / 召回率 / F1-score）\n")
        f.write("=" * 70 + "\n")
        f.write(report)
    print(f"\n  ✓ 文字报告 → {report_txt}")

    # ── 13. 写出摘要 JSON（供训练脚本读取） ──────────────────────────────────
    if args.summary_json:
        summary = {
            "model": str(args.model),
            "dataset": str(args.dataset),
            "preprocess": args.preprocess,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples": int(total_samples),
            "num_classes": int(num_classes),
            "test_loss": round(float(test_loss), 8),
            "test_keras_acc": round(float(test_keras_acc), 8),
            "top1_acc": round(float(top1_acc), 6),
            "top3_acc": round(float(top3_acc), 6),
            "top5_acc": round(float(top5_acc), 6),
            "macro_precision": round(float(pr_macro), 6),
            "macro_recall": round(float(rc_macro), 6),
            "macro_f1": round(float(f1_macro), 6),
            "weighted_precision": round(float(pr_w), 6),
            "weighted_recall": round(float(rc_w), 6),
            "weighted_f1": round(float(f1_w), 6),
            "worst_n_mean_acc": round(float(worst_n_mean_acc), 6),
            "confusion_matrix_npy": str(cm_npy),
            "confusion_matrix_png": str(confusion_png_path) if confusion_png_path else None,
            "worst_classes": [
                {"en": en, "cn": cn, "acc": round(float(acc), 6)}
                for en, cn, acc in worst_classes
            ],
        }
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"  ✓ 摘要 JSON → {summary_path}")

    print()
    print(f"  所有结果已保存至：{REPORT_DIR}")
    print("  评估完成！")


if __name__ == "__main__":
    main()
