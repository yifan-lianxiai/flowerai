import tkinter as tk
from tkinter import filedialog, messagebox
import os
import json
import sys
import subprocess
from datetime import datetime
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
from model_load_compat import load_keras_h5

EN_TO_CN = {
    "alpine_sea_holly":           "高山刺芹",
    "anthurium":                  "红掌花",
    "artichoke":                  "菜蓟",
    "azalea":                     "杜鹃花",
    "ball_moss":                  "球苔",
    "balloon_flower":             "气球花",
    "barbeton_daisy":             "芭比顿雏菊",
    "bearded_iris":               "鸢尾花",
    "bee_balm":                   "蜜蜂花",
    "bird_of_paradise":           "天堂鸟花",
    "bishop_of_llandaff":         "兰达夫主教",
    "black-eyed_susan":           "黑眼苏珊",
    "blackberry_lily":            "黑莓百合",
    "blanket_flower":             "毯花",
    "bolero_deep_blue":           "波莱罗深蓝",
    "bougainvillea":              "三角梅",
    "bromelia":                   "凤梨科",
    "buttercup":                  "毛茛",
    "californian_poppy":          "加州罂粟",
    "camellia":                   "山茶花",
    "canna_lily":                 "美人蕉",
    "canterbury_bells":           "风铃草",
    "cape_flower":                "好望角花",
    "carnation":                  "康乃馨",
    "cautleya_spicata":           "穗序虎头蕉",
    "clematis":                   "铁线莲",
    "colts_foot":                 "款冬",
    "columbine":                  "耧斗菜",
    "common_dandelion":           "蒲公英",
    "corn_poppy":                 "虞美人",
    "cyclamen":                   "仙客来",
    "daffodil":                   "水仙花",
    "desert-rose":                "沙漠玫瑰",
    "english_marigold":           "金盏花",
    "fire_lily":                  "火百合",
    "foxglove":                   "毛地黄",
    "frangipani":                 "鸡蛋花",
    "fritillary":                 "贝母",
    "garden_phlox":               "天蓝绣球",
    "gaura":                      "山桃草",
    "gazania":                    "勋章菊",
    "geranium":                   "天竺葵",
    "giant_white_arum_lily":      "白鹤芋",
    "globe-flower":               "球花",
    "globe_thistle":              "蓝刺头",
    "grape_hyacinth":             "葡萄风信子",
    "great_masterwort":           "大星芹",
    "hard-leaved_pocket_orchid":  "硬叶兜兰",
    "hibiscus":                   "木槿",
    "hippeastrum":                "朱顶红",
    "japanese_anemone":           "秋牡丹",
    "king_protea":                "帝王花",
    "lenten_rose":                "圣诞玫瑰",
    "lotus":                      "荷花",
    "love_in_the_mist":           "黑种草",
    "magnolia":                   "玉兰花",
    "mallow":                     "锦葵",
    "marigold":                   "万寿菊",
    "mexican_aster":              "墨西哥紫菀",
    "mexican_petunia":            "墨西哥矮牵牛",
    "monkshood":                  "乌头",
    "moon_orchid":                "月兰",
    "morning_glory":              "牵牛花",
    "orange_dahlia":              "橙色大丽花",
    "osteospermum":               "非洲雏菊",
    "oxeye_daisy":                "春白菊",
    "passion_flower":             "西番莲",
    "pelargonium":                "天竺葵属",
    "peruvian_lily":              "六出花",
    "petunia":                    "矮牵牛",
    "pincushion_flower":          "针垫花",
    "pink-yellow_dahlia_":        "粉黄大丽花",
    "pink_primrose":              "粉色报春花",
    "poinsettia":                 "一品红",
    "primula":                    "报春花",
    "prince_of_wales_feathers":   "威尔士王子羽",
    "purple_coneflower":          "紫锥花",
    "red_ginger":                 "红姜花",
    "rose":                       "玫瑰",
    "ruby-lipped_cattleya":       "红唇卡特兰",
    "siam_tulip":                 "暹罗郁金香",
    "silverbush":                 "银叶菊",
    "snapdragon":                 "金鱼草",
    "spear_thistle":              "蓟花",
    "spring_crocus":              "番红花",
    "stemless_gentian":           "无茎龙胆",
    "sunflower":                  "向日葵",
    "sweet_pea":                  "香豌豆",
    "sweet_william":              "美洲石竹",
    "sword_lily":                 "剑兰",
    "thorn_apple":                "曼陀罗",
    "tiger_lily":                 "卷丹",
    "toad_lily":                  "蟾蜍百合",
    "tree_mallow":                "树锦葵",
    "tree_poppy":                 "树罂粟",
    "trumpet_creeper":            "凌霄花",
    "wallflower":                 "桂竹香",
    "water_lily":                 "睡莲",
    "watercress":                 "水芹",
    "wild_pansy":                 "三色堇",
    "windflower":                 "银莲花",
    "yellow_iris":                "黄鸢尾",
    "lilac":                      "紫丁香",
    "chinese_rose":               "月季",
}

FLOWER_INTRO = {
    "玫瑰": "玫瑰是蔷薇科蔷薇属植物，花色丰富、香气明显，常用于观赏、切花与香料提取。栽培时宜保证充足光照与良好通风。",
    "月季": "月季有“花中皇后”之称，四季多次开花，园艺品种极多。其形态与玫瑰相近，但现代园艺中月季更常见于景观与盆栽。",
    "向日葵": "向日葵为菊科一年生草本，花序大且具有明显向光性。除观赏价值外，其种子可食用并可榨油。",
    "荷花": "荷花为睡莲科多年生水生植物，是常见观赏水生花卉。其叶、花、莲子和藕均有较高利用价值。",
    "睡莲": "睡莲是典型水生观赏植物，叶片常漂浮于水面，花型优雅。适合静水环境，常用于园林水景配置。",
    "杜鹃花": "杜鹃花花色艳丽、品种繁多，是重要的观赏灌木。其适宜在酸性、疏松且排水良好的土壤中生长。",
    "山茶花": "山茶花为常绿灌木，花型端庄，花期较长。喜温暖湿润与半阴环境，园林和盆栽应用广泛。",
    "康乃馨": "康乃馨为石竹科植物，花瓣边缘常呈波浪状，是常见切花之一。不同花色在园艺与礼仪场景中有不同寓意。",
    "郁金香": "郁金香属百合科球根花卉，花色和花型变化丰富。其对低温春化有一定要求，常用于春季景观布置。",
    "鸢尾花": "鸢尾花花型独特，花被裂片具有明显层次感。许多品种适应性强，是园林中常见的宿根花卉。",
    "百合": "百合花姿高雅、香气浓郁，常见于切花和庭院观赏。球根栽培时需注意基质透气性与积水控制。",
    "牡丹": "牡丹被称为“花中之王”，花大色艳，观赏价值高。栽培上常强调充足光照与冬季休眠条件。",
    "菊花": "菊花品种数量众多，花型和花色变化极大。其耐修剪、观赏期长，常用于秋季景观和盆景造型。",
    "兰花": "兰花通常指兰科观赏植物，花形精致、品种丰富。多数兰花对空气湿度和通风条件要求较高。",
}

FLOWER_META = {
    "玫瑰": {"family": "蔷薇科", "genus": "蔷薇属", "bloom": "5-6月（部分品种可多季开花）", "key": "花香明显，花瓣层数较多，枝条常具刺"},
    "月季": {"family": "蔷薇科", "genus": "蔷薇属", "bloom": "4-10月（多季开花）", "key": "重复开花能力强，花型变化大，园艺栽培广泛"},
    "向日葵": {"family": "菊科", "genus": "向日葵属", "bloom": "7-9月", "key": "头状花序大，中央盘花明显，具向光性"},
    "荷花": {"family": "睡莲科", "genus": "莲属", "bloom": "6-9月", "key": "水生，叶片盾形，花朵挺出水面"},
    "睡莲": {"family": "睡莲科", "genus": "睡莲属", "bloom": "5-10月", "key": "叶片多漂浮水面，花多贴近或略高于水面"},
    "杜鹃花": {"family": "杜鹃花科", "genus": "杜鹃花属", "bloom": "3-5月", "key": "灌木花量大，花色丰富，叶片较密"},
    "山茶花": {"family": "山茶科", "genus": "山茶属", "bloom": "10月至次年4月", "key": "花形端庄，叶革质有光泽"},
    "康乃馨": {"family": "石竹科", "genus": "石竹属", "bloom": "4-9月", "key": "花瓣边缘多具褶皱或锯齿感"},
    "鸢尾花": {"family": "鸢尾科", "genus": "鸢尾属", "bloom": "4-6月", "key": "花被裂片层次明显，叶片多剑形", "habit": "多年生宿根，喜阳光充足，耐寒性较好"},
}

def _infer_family_genus(en_name: str):
    """根据类别英文名推断科属（用于全量自动补全）。"""
    key = en_name.lower()
    if any(w in key for w in ["rose", "cherry", "peach", "apple", "mallow"]):
        return "蔷薇科", "相关属"
    if any(w in key for w in ["iris", "lily", "tulip", "hyacinth", "crocus", "orchid"]):
        return "单子叶观赏花卉类", "相关属"
    if any(w in key for w in ["daisy", "sunflower", "marigold", "thistle", "aster"]):
        return "菊科", "相关属"
    if any(w in key for w in ["lotus", "water_lily"]):
        return "睡莲科", "相关属"
    if "camellia" in key:
        return "山茶科", "山茶属"
    if "azalea" in key:
        return "杜鹃花科", "杜鹃花属"
    if "hibiscus" in key:
        return "锦葵科", "木槿属"
    if "carnation" in key:
        return "石竹科", "石竹属"
    return "被子植物门（观赏花卉）", "相关属"


def _infer_bloom_period(en_name: str):
    """根据类别关键词给出大致花期描述。"""
    key = en_name.lower()
    if any(w in key for w in ["spring", "crocus", "daffodil", "tulip"]):
        return "春季为主（3-5月）"
    if any(w in key for w in ["summer", "sunflower", "lily", "lotus", "rose"]):
        return "夏季为主（6-9月）"
    if any(w in key for w in ["autumn", "chrysanthemum", "marigold"]):
        return "夏秋季（7-10月）"
    return "多在春夏季开花（具体因品种与地区而异）"


def _infer_habit(en_name: str):
    """根据类别关键词生成习性说明。"""
    key = en_name.lower()
    if any(w in key for w in ["lotus", "water_lily", "watercress"]):
        return "偏水生或湿生，喜光照充足与稳定水体环境"
    if any(w in key for w in ["rose", "camellia", "azalea", "hibiscus", "lilac"]):
        return "多为灌木或半木本，喜通风与充足散射光，忌长期积水"
    if any(w in key for w in ["orchid"]):
        return "喜温暖湿润和良好通风，对空气湿度要求较高"
    if any(w in key for w in ["sunflower", "daisy", "marigold", "thistle", "aster"]):
        return "多为阳性草本，耐光性强，适合光照充足环境"
    return "多为草本观赏花卉，喜光照与疏松排水基质，需避免长期积水"


def _infer_identify_key(en_name: str, cn_name: str):
    """生成识别要点文案。"""
    key = en_name.lower()
    if "rose" in key or "chinese_rose" in key:
        return "重点观察花瓣层数、花形轮廓和枝条刺特征。"
    if "lily" in key:
        return "重点观察花被裂片形态、花丝位置和叶片狭长特征。"
    if "daisy" in key or "sunflower" in key:
        return "重点观察头状花序中心盘与舌状花的颜色和比例。"
    if "orchid" in key:
        return "重点观察唇瓣结构、花柱形态和花朵对称性。"
    return f"可结合{cn_name}的花瓣形态、颜色分布、叶片纹理和花序结构综合识别。"


def _build_default_meta(en_name: str, cn_name: str):
    family, genus = _infer_family_genus(en_name)
    return {
        "family": family,
        "genus": genus,
        "bloom": _infer_bloom_period(en_name),
        "habit": _infer_habit(en_name),
        "key": _infer_identify_key(en_name, cn_name),
    }


# 为所有类别补齐结构化字段，保证 104 类都可展示“简介 + 习性 + 花期 + 识别要点”
for _en_name, _cn_name in EN_TO_CN.items():
    if _cn_name not in FLOWER_META:
        FLOWER_META[_cn_name] = _build_default_meta(_en_name, _cn_name)
    else:
        # 兼容已有手工条目，补齐缺失字段
        _default_meta = _build_default_meta(_en_name, _cn_name)
        for _k, _v in _default_meta.items():
            FLOWER_META[_cn_name].setdefault(_k, _v)


def cn_to_en(cn_name: str) -> str:
    """根据中文名反查英文类别名。"""
    for en_name, mapped_cn in EN_TO_CN.items():
        if mapped_cn == cn_name:
            return en_name
    return "unknown"


def get_flower_intro(cn_name: str) -> str:
    """返回花卉简介；若无专属条目，使用通用说明。"""
    intro = FLOWER_INTRO.get(cn_name)
    if intro:
        return intro
    return (
        f"{cn_name} 是本系统可识别的花卉类别之一。"
        "该类别在形态上通常可从花瓣形状、花色分布、叶片特征以及花序结构进行区分。"
        "在实际识别中，建议使用清晰、光照均匀且主体完整的图像以获得更稳定结果。"
    )


def get_flower_profile_fields(cn_name: str, profiles_data=None) -> dict:
    """返回结构化字段，供 GUI 卡片展示。"""
    profiles_data = profiles_data or {}
    p = profiles_data.get(cn_name, {})
    meta = FLOWER_META.get(cn_name, {})
    en_name = p.get("en_name", cn_to_en(cn_name))
    return {
        "cn": cn_name,
        "en": en_name,
        "family": p.get("family", meta.get("family", "未标注")),
        "genus": p.get("genus", meta.get("genus", "未标注")),
        "bloom": p.get("bloom", meta.get("bloom", "未标注")),
        "habit": p.get("habit", meta.get("habit", "喜光照和通风，避免长期积水。")),
        "key": p.get("key", meta.get("key", "可结合花瓣形态、色彩和叶片特征进行识别。")),
        "intro": p.get("intro", get_flower_intro(cn_name)),
        "source": p.get("data_source", "系统内置资料"),
    }


def get_flower_profile(cn_name: str, profiles_data=None) -> str:
    """生成结构化花卉介绍文本（适合导出与论文截图）。"""
    f = get_flower_profile_fields(cn_name, profiles_data)
    return (
        f"中文名：{f['cn']}\n"
        f"英文名：{f['en']}\n"
        f"科属：{f['family']} / {f['genus']}\n"
        f"花期：{f['bloom']}\n"
        f"习性：{f['habit']}\n"
        f"识别要点：{f['key']}\n"
        f"资料来源：{f['source']}\n\n"
        f"简介：{f['intro']}"
    )


# ===================== 配置项 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "flower_model_2k.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices_2k.json")
EVAL_SUMMARY_PATH = os.path.join(BASE_DIR, "eval_results", "latest_eval_summary.json")
EVAL_SCRIPT_PATH = os.path.join(BASE_DIR, "evaluate_model.py")
FLOWER_PROFILES_PATH = os.path.join(BASE_DIR, "flower_profiles.json")
IMG_SIZE = (300, 300)  # 与训练时保持一致（EfficientNetB3）
GUI_PREVIEW_SIZE = 360  # 界面左侧预览区边长（小于原 500，为右侧介绍区腾出空间）

# ===================== 加载模型和类别，将英文转为中文 =====================
def load_model_and_classes():
    """加载训练好的模型和类别映射，将英文转换为中文"""
    # 加载模型
    model = load_keras_h5(MODEL_PATH, compile=True)

    # 加载类别索引（格式为 {"类别名": 整数索引}）
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_indices = json.load(f)

    # 按索引排序，获取英文类别名，再转换为中文
    sorted_classes = sorted(class_indices.items(), key=lambda x: x[1])
    # 若某个类别名不在 EN_TO_CN 中，则回退显示英文名，避免 KeyError 崩溃
    class_names_cn = [EN_TO_CN.get(en_name, en_name) for en_name, idx in sorted_classes]

    return model, class_names_cn


def load_eval_summary():
    """加载评估摘要（若存在），用于在 GUI 中展示模型整体指标。"""
    if not os.path.exists(EVAL_SUMMARY_PATH):
        return None
    try:
        with open(EVAL_SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _build_all_profiles():
    """构建全量花卉资料（104类），用于导出 JSON。"""
    profiles = {}
    for en_name, cn_name in EN_TO_CN.items():
        meta = FLOWER_META.get(cn_name, _build_default_meta(en_name, cn_name))
        profiles[cn_name] = {
            "en_name": en_name,
            "cn_name": cn_name,
            "family": meta.get("family", "未标注"),
            "genus": meta.get("genus", "未标注"),
            "bloom": meta.get("bloom", "未标注"),
            "habit": meta.get("habit", "喜光照和通风，避免长期积水。"),
            "key": meta.get("key", "可结合花瓣形态、色彩和叶片特征进行识别。"),
            "intro": FLOWER_INTRO.get(cn_name, get_flower_intro(cn_name)),
            "data_source": "auto_inferred_v1",
        }
    return profiles


def export_flower_profiles_json(path=FLOWER_PROFILES_PATH):
    """导出全量花卉资料到 JSON 文件，便于论文追溯。"""
    payload = {
        "meta": {
            "version": "v1",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_classes": len(EN_TO_CN),
            "description": "Flower category profiles for GUI display and thesis traceability.",
        },
        "profiles": _build_all_profiles(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_flower_profiles(path=FLOWER_PROFILES_PATH):
    """
    加载 flower_profiles.json。
    若文件不存在或格式异常，则自动重建并回退到内存构建结果。
    """
    if not os.path.exists(path):
        export_flower_profiles_json(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        profiles = data.get("profiles", {})
        if not isinstance(profiles, dict) or len(profiles) == 0:
            raise ValueError("profiles 字段为空或格式错误")
        return profiles
    except Exception:
        export_flower_profiles_json(path)
        return _build_all_profiles()


def generate_eval_summary():
    """自动运行 evaluate_model.py 生成 latest_eval_summary.json。"""
    if not os.path.exists(EVAL_SCRIPT_PATH):
        return False, f"未找到评估脚本：{EVAL_SCRIPT_PATH}"
    os.makedirs(os.path.dirname(EVAL_SUMMARY_PATH), exist_ok=True)
    eval_pp = "rescale" if "flowernet" in os.path.basename(MODEL_PATH).lower() else "efficientnet"
    cmd = [
        sys.executable,
        EVAL_SCRIPT_PATH,
        "--model", MODEL_PATH,
        "--json", CLASS_INDICES_PATH,
        "--dataset", os.path.join(BASE_DIR, "dataset_2k", "test"),
        "--preprocess", eval_pp,
        "--summary-json", EVAL_SUMMARY_PATH,
    ]
    try:
        proc = subprocess.run(cmd, check=False)
    except Exception as e:
        return False, f"调用评估脚本失败：{e}"
    if proc.returncode != 0:
        return False, f"评估脚本执行失败（退出码 {proc.returncode}）。"
    if not os.path.exists(EVAL_SUMMARY_PATH):
        return False, "评估脚本已执行，但未生成摘要文件。"
    return True, "评估摘要已生成。"

# ===================== 预测函数 =====================
def predict_image(model, class_names_cn, img_path):
    """预测图片类别，仅返回中文类别名。"""
    # 图片预处理：使用 EfficientNetB3 专用预处理函数，与训练完全一致
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.array(img, dtype=np.float32)
    # FlowerNet（自建 CNN）用 [0,1]；EfficientNet 系列用官方 preprocess
    if "flowernet" in os.path.basename(MODEL_PATH).lower():
        img_array = img_array.astype(np.float32) / 255.0
    else:
        img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    
    # 模型预测（不修改逻辑）
    predictions = model.predict(img_array, verbose=0)[0]
    
    # 获取最高概率的类别（中文）
    top_idx = np.argmax(predictions)
    top_class = class_names_cn[top_idx]
    return top_class

# ===================== GUI界面 =====================
class FlowerRecognitionGUI:
    def __init__(self, root, model, class_names_cn, eval_summary=None):
        self.root = root
        self.root.title("校园花卉种类识别系统")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        self.root.configure(bg="#F5F7FB")

        self.model = model
        self.class_names_cn = class_names_cn
        self.eval_summary = eval_summary or {}
        self.flower_profiles = load_flower_profiles()
        self.current_img_path = None

        # 统一主题色
        self.colors = {
            "bg": "#F5F7FB",
            "card_bg": "#FFFFFF",
            "title": "#1F2A44",
            "text": "#344054",
            "muted": "#667085",
            "accent": "#2F80ED",
            "success": "#22A06B",
            "intro_bg": "#F0FDF4",
            "intro_border": "#BBF7D0",
            "tag_bg": "#ECFDF3",
        }

        # 顶部标题
        self.header = tk.Frame(root, bg=self.colors["bg"], padx=20, pady=14)
        self.header.pack(side=tk.TOP, fill=tk.X)
        self.label_title = tk.Label(
            self.header,
            text="校园花卉种类识别系统",
            font=("微软雅黑", 20, "bold"),
            fg=self.colors["title"],
            bg=self.colors["bg"],
        )
        self.label_title.pack(anchor=tk.W)
        self.label_subtitle = tk.Label(
            self.header,
            text="上传图片后快速识别花卉类别，并查看测试集整体准确率",
            font=("微软雅黑", 10),
            fg=self.colors["muted"],
            bg=self.colors["bg"],
        )
        self.label_subtitle.pack(anchor=tk.W, pady=(2, 0))

        self.root.minsize(1000, 720)

        # 主体左右布局
        self.content = tk.Frame(root, bg=self.colors["bg"], padx=20, pady=8)
        self.content.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.content.grid_columnconfigure(0, weight=2)
        self.content.grid_columnconfigure(1, weight=5)
        self.content.grid_rowconfigure(0, weight=1)

        # 左侧：图片卡片（收窄）
        self.frame_left = tk.Frame(
            self.content,
            bg=self.colors["card_bg"],
            bd=1,
            relief="solid",
            padx=14,
            pady=14,
        )
        self.frame_left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.label_img_title = tk.Label(
            self.frame_left,
            text="待识别图片",
            font=("微软雅黑", 14, "bold"),
            fg=self.colors["title"],
            bg=self.colors["card_bg"],
        )
        self.label_img_title.pack(anchor=tk.W)
        self._preview_center = GUI_PREVIEW_SIZE // 2
        self.canvas = tk.Canvas(
            self.frame_left,
            bg="#F9FAFB",
            width=GUI_PREVIEW_SIZE,
            height=GUI_PREVIEW_SIZE,
            bd=0,
            highlightthickness=1,
            highlightbackground="#D0D5DD",
        )
        self.canvas.pack(pady=(12, 0))

        # 图片区下方：主操作按钮（与底部栏功能相同，确保始终可见）
        self.frame_left_actions = tk.Frame(self.frame_left, bg=self.colors["card_bg"])
        self.frame_left_actions.pack(fill=tk.X, pady=(12, 0))
        self.btn_select_left = tk.Button(
            self.frame_left_actions,
            text="选择 / 上传图片",
            command=self.select_image,
            font=("微软雅黑", 11, "bold"),
            width=18,
            height=1,
            bg="#22A06B",
            fg="white",
            relief="flat",
            activebackground="#1C8A5C",
            activeforeground="white",
            cursor="hand2",
        )
        self.btn_select_left.pack(side=tk.LEFT, padx=(0, 10))
        self.btn_predict_left = tk.Button(
            self.frame_left_actions,
            text="开始识别",
            command=self.predict_current_image,
            font=("微软雅黑", 11, "bold"),
            width=14,
            height=1,
            bg="#2F80ED",
            fg="white",
            relief="flat",
            activebackground="#2469C8",
            activeforeground="white",
            cursor="hand2",
        )
        self.btn_predict_left.pack(side=tk.LEFT)

        # 右侧：结果卡片
        self.frame_right = tk.Frame(
            self.content,
            bg=self.colors["card_bg"],
            bd=1,
            relief="solid",
            padx=14,
            pady=14,
        )
        self.frame_right.grid(row=0, column=1, sticky="nsew")
        self.frame_right.grid_rowconfigure(1, weight=1)
        self.frame_right.grid_columnconfigure(0, weight=1)

        # 右侧上半：识别结果 + 测试集摘要（固定高度，不抢占介绍区）
        self.frame_right_upper = tk.Frame(self.frame_right, bg=self.colors["card_bg"])
        self.frame_right_upper.grid(row=0, column=0, sticky="ew")

        # 右侧下半：花卉介绍（占据剩余空间，可滚轮浏览）
        self.intro_section = tk.Frame(self.frame_right, bg=self.colors["card_bg"])
        self.intro_section.grid(row=1, column=0, sticky="nsew", pady=(8, 0))

        self.label_result_title = tk.Label(
            self.frame_right_upper,
            text="识别结果",
            font=("微软雅黑", 14, "bold"),
            fg=self.colors["title"],
            bg=self.colors["card_bg"],
        )
        self.label_result_title.pack(anchor=tk.W)

        self.label_top_class = tk.Label(
            self.frame_right_upper,
            text="花卉名称",
            font=("微软雅黑", 11),
            fg=self.colors["muted"],
            bg=self.colors["card_bg"],
        )
        self.label_top_class.pack(anchor=tk.W, pady=(16, 4))
        self.top_class_var = tk.StringVar()
        self.top_class_var.set("等待识别")
        self.label_top_class_result = tk.Label(
            self.frame_right_upper,
            textvariable=self.top_class_var,
            font=("微软雅黑", 20, "bold"),
            fg=self.colors["success"],
            bg=self.colors["card_bg"],
        )
        self.label_top_class_result.pack(anchor=tk.W, pady=(0, 10))

        self.selected_path_var = tk.StringVar(value="当前未选择图片")
        self.label_selected_path = tk.Label(
            self.frame_right_upper,
            textvariable=self.selected_path_var,
            font=("微软雅黑", 9),
            fg=self.colors["muted"],
            bg=self.colors["card_bg"],
            wraplength=420,
            justify=tk.LEFT,
        )
        self.label_selected_path.pack(anchor=tk.W, pady=(0, 14))

        # 模型整体评估指标展示
        self.metrics_title_row = tk.Frame(self.frame_right_upper, bg=self.colors["card_bg"])
        self.metrics_title_row.pack(anchor=tk.W, fill=tk.X, pady=(10, 2))
        self.label_metrics_title = tk.Label(
            self.metrics_title_row,
            text="测试集摘要（默认展示）",
            font=("微软雅黑", 12, "bold"),
            fg=self.colors["title"],
            bg=self.colors["card_bg"],
        )
        self.label_metrics_title.pack(side=tk.LEFT)
        self.btn_metrics_help = tk.Button(
            self.metrics_title_row,
            text="?",
            command=self.show_topk_help,
            font=("微软雅黑", 9, "bold"),
            width=2,
            bg="#E8F1FF",
            fg=self.colors["accent"],
            relief="flat",
            activebackground="#DCEAFF",
            activeforeground=self.colors["accent"],
            cursor="hand2",
        )
        self.btn_metrics_help.pack(side=tk.LEFT, padx=(8, 0))
        self.label_metrics_intro = tk.Label(
            self.frame_right_upper,
            text=(
                "指标说明：\n"
                "Top-1：模型第1名预测正确的比例。\n"
                "Top-3：真实类别出现在模型前3名预测中的比例。\n"
                "Top-5：真实类别出现在模型前5名预测中的比例。\n"
                "数值越高，模型在测试集上的整体识别能力越好。"
            ),
            font=("微软雅黑", 9),
            fg=self.colors["muted"],
            bg=self.colors["card_bg"],
            justify=tk.LEFT,
            anchor=tk.W,
            wraplength=420,
        )
        self.label_metrics_intro.pack(anchor=tk.W, pady=(0, 8))
        self.metrics_var = tk.StringVar()
        self.label_metrics = tk.Label(
            self.frame_right_upper,
            textvariable=self.metrics_var,
            font=("Consolas", 11),
            justify=tk.LEFT,
            anchor=tk.W,
            fg=self.colors["text"],
            bg="#F9FAFB",
            padx=10,
            pady=8,
            bd=1,
            relief="solid",
        )
        self.label_metrics.pack(anchor=tk.W, fill=tk.X, pady=(0, 10))
        self._render_metrics()
        self.btn_refresh_metrics = tk.Button(
            self.frame_right_upper,
            text="刷新评估指标",
            command=self.refresh_eval_metrics,
            font=("微软雅黑", 10),
            width=16,
            bg="#607D8B",
            fg="white",
            relief="flat",
            activebackground="#546E7A",
            activeforeground="white",
            cursor="hand2",
        )
        self.btn_refresh_metrics.pack(anchor=tk.W, pady=(0, 10))
        self.btn_export_profiles = tk.Button(
            self.frame_right_upper,
            text="导出花卉资料JSON",
            command=self.export_profiles_for_thesis,
            font=("微软雅黑", 10),
            width=16,
            bg="#5E35B1",
            fg="white",
            relief="flat",
            activebackground="#512DA8",
            activeforeground="white",
            cursor="hand2",
        )
        self.btn_export_profiles.pack(anchor=tk.W, pady=(0, 4))

        # 花卉介绍区域（加大 + 鼠标滚轮滚动）
        self.intro_section.grid_rowconfigure(1, weight=1)
        self.intro_section.grid_columnconfigure(0, weight=1)

        intro_header = tk.Frame(self.intro_section, bg=self.colors["card_bg"])
        intro_header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        tk.Label(
            intro_header, text="花卉种类介绍", font=("微软雅黑", 13, "bold"),
            fg=self.colors["title"], bg=self.colors["card_bg"],
        ).pack(side=tk.LEFT)
        tk.Label(
            intro_header, text="（可滚动查看）", font=("微软雅黑", 9),
            fg=self.colors["muted"], bg=self.colors["card_bg"],
        ).pack(side=tk.LEFT, padx=(8, 0))

        self.intro_outer = tk.Frame(
            self.intro_section, bg=self.colors["intro_border"],
            padx=1, pady=1,
        )
        self.intro_outer.grid(row=1, column=0, sticky="nsew")

        self.intro_canvas = tk.Canvas(
            self.intro_outer, bg=self.colors["intro_bg"], highlightthickness=0,
        )
        self.intro_scroll = tk.Scrollbar(
            self.intro_outer, orient=tk.VERTICAL, command=self.intro_canvas.yview,
        )
        self.intro_body = tk.Frame(self.intro_canvas, bg=self.colors["intro_bg"])
        self.intro_body.bind(
            "<Configure>",
            lambda _e: self.intro_canvas.configure(
                scrollregion=self.intro_canvas.bbox("all")
            ),
        )
        self._intro_canvas_win = self.intro_canvas.create_window(
            (0, 0), window=self.intro_body, anchor=tk.NW,
        )
        self.intro_canvas.bind(
            "<Configure>",
            lambda e: self.intro_canvas.itemconfig(
                self._intro_canvas_win, width=e.width
            ),
        )
        self.intro_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.intro_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.intro_canvas.configure(yscrollcommand=self.intro_scroll.set)
        self._bind_intro_mousewheel()

        self._profile_value_labels = {}
        self._build_intro_placeholder()

        # 初始化图片
        self.display_default_image()

    def _bind_intro_mousewheel(self):
        """鼠标移入介绍区时，滚轮可上下滚动内容（Windows / Linux）。"""
        def _in_intro_tree(widget):
            w = widget
            while w is not None:
                if w in (self.intro_section, self.intro_outer):
                    return True
                w = getattr(w, "master", None)
            return False

        def _on_wheel(event):
            if getattr(event, "delta", 0):
                self.intro_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            return "break"

        def _on_wheel_up(_event):
            self.intro_canvas.yview_scroll(-3, "units")
            return "break"

        def _on_wheel_down(_event):
            self.intro_canvas.yview_scroll(3, "units")
            return "break"

        def _bind_enter(_e):
            self.root.bind_all("<MouseWheel>", _on_wheel, add="+")
            self.root.bind_all("<Button-4>", _on_wheel_up, add="+")
            self.root.bind_all("<Button-5>", _on_wheel_down, add="+")

        def _bind_leave(event):
            nxt = self.root.winfo_containing(event.x_root, event.y_root)
            if not _in_intro_tree(nxt):
                self.root.unbind_all("<MouseWheel>")
                self.root.unbind_all("<Button-4>")
                self.root.unbind_all("<Button-5>")

        for widget in (self.intro_section, self.intro_outer, self.intro_canvas, self.intro_scroll):
            widget.bind("<Enter>", _bind_enter)
            widget.bind("<Leave>", _bind_leave)
        self.intro_body.bind("<Enter>", _bind_enter)
        self.intro_body.bind("<Leave>", _bind_leave)
    
    def display_default_image(self):
        """显示默认图片"""
        sz = GUI_PREVIEW_SIZE
        default_img = Image.new("RGB", (sz, sz), color="#F9FAFB")
        self.tk_img = ImageTk.PhotoImage(default_img)
        self.canvas.delete("all")
        self.canvas.create_image(self._preview_center, self._preview_center, image=self.tk_img)
    
    def select_image(self):
        """选择图片文件"""
        file_path = filedialog.askopenfilename(
            title="选择花卉图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        if file_path:
            self.current_img_path = file_path
            self.selected_path_var.set(f"已选择：{os.path.basename(file_path)}")
            # 显示图片
            img = Image.open(file_path)
            img.thumbnail((GUI_PREVIEW_SIZE, GUI_PREVIEW_SIZE))
            self.tk_img = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(
                self._preview_center, self._preview_center, image=self.tk_img,
            )
            # 清空之前的结果
            self.clear_results()
    
    def clear_results(self):
        """清空识别结果"""
        self.top_class_var.set("等待识别")
        self._build_intro_placeholder()

    def _clear_intro_body(self):
        for w in self.intro_body.winfo_children():
            w.destroy()
        self._profile_value_labels.clear()

    def _build_intro_placeholder(self):
        self._clear_intro_body()
        ph = tk.Frame(self.intro_body, bg=self.colors["intro_bg"], padx=16, pady=24)
        ph.pack(fill=tk.BOTH, expand=True)
        tk.Label(
            ph, text="🌿", font=("Segoe UI Emoji", 32), bg=self.colors["intro_bg"],
        ).pack()
        tk.Label(
            ph, text="识别后将在此展示花卉百科卡片",
            font=("微软雅黑", 11), fg=self.colors["muted"], bg=self.colors["intro_bg"],
        ).pack(pady=(8, 0))

    def _add_profile_row(self, parent, icon: str, label: str, value: str, wraplength: int = 440):
        row = tk.Frame(parent, bg="#FFFFFF", padx=12, pady=8)
        row.pack(fill=tk.X, pady=(0, 6))
        left = tk.Frame(row, bg="#FFFFFF")
        left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(
            left, text=f"{icon}  {label}", font=("微软雅黑", 9, "bold"),
            fg=self.colors["muted"], bg="#FFFFFF", anchor=tk.W,
        ).pack(anchor=tk.W)
        val_lbl = tk.Label(
            left, text=value, font=("微软雅黑", 10),
            fg=self.colors["text"], bg="#FFFFFF", anchor=tk.W,
            wraplength=wraplength, justify=tk.LEFT,
        )
        val_lbl.pack(anchor=tk.W, pady=(2, 0))
        return val_lbl

    def _intro_wraplength(self) -> int:
        w = self.intro_canvas.winfo_width()
        return max(360, w - 48) if w > 1 else 440

    def _render_flower_profile(self, cn_name: str):
        """卡片式展示花卉资料。"""
        self._clear_intro_body()
        if not cn_name or cn_name == "等待识别":
            self._build_intro_placeholder()
            return

        fields = get_flower_profile_fields(cn_name, self.flower_profiles)
        pad = tk.Frame(self.intro_body, bg=self.colors["intro_bg"], padx=12, pady=12)
        pad.pack(fill=tk.BOTH, expand=True)

        banner = tk.Frame(pad, bg=self.colors["success"], padx=14, pady=12)
        banner.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            banner, text=fields["cn"], font=("微软雅黑", 16, "bold"),
            fg="white", bg=self.colors["success"],
        ).pack(anchor=tk.W)
        tk.Label(
            banner, text=fields["en"], font=("微软雅黑", 10),
            fg="#E8FFF3", bg=self.colors["success"],
        ).pack(anchor=tk.W, pady=(2, 0))

        grid = tk.Frame(pad, bg=self.colors["intro_bg"])
        grid.pack(fill=tk.X)
        wl = self._intro_wraplength()
        self._add_profile_row(grid, "🏷", "科属", f"{fields['family']} · {fields['genus']}", wl)
        self._add_profile_row(grid, "📅", "花期", fields["bloom"], wl)
        self._add_profile_row(grid, "☀", "习性", fields["habit"], wl)
        self._add_profile_row(grid, "🔍", "识别要点", fields["key"], wl)

        intro_box = tk.Frame(
            pad, bg="#FFFFFF", padx=12, pady=10,
            highlightbackground=self.colors["intro_border"], highlightthickness=1,
        )
        intro_box.pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            intro_box, text="📖  简介", font=("微软雅黑", 9, "bold"),
            fg=self.colors["success"], bg="#FFFFFF", anchor=tk.W,
        ).pack(anchor=tk.W)
        tk.Label(
            intro_box, text=fields["intro"], font=("微软雅黑", 10),
            fg=self.colors["text"], bg="#FFFFFF", anchor=tk.W,
            wraplength=wl, justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(6, 0))

        tk.Label(
            pad, text=f"资料来源：{fields['source']}",
            font=("微软雅黑", 8), fg=self.colors["muted"], bg=self.colors["intro_bg"],
        ).pack(anchor=tk.E, pady=(8, 0))

        self.intro_body.update_idletasks()
        self.intro_canvas.configure(scrollregion=self.intro_canvas.bbox("all"))
        self.intro_canvas.yview_moveto(0)

    def _render_metrics(self):
        """将评估指标渲染为多行文本。"""
        s = self.eval_summary
        if not s:
            self.metrics_var.set(
                "暂无评估摘要。\n"
                "请先运行 evaluate_model.py\n"
                "或训练脚本完成自动评估后再打开 GUI。"
            )
            return
        try:
            lines = [
                f"Top-1 Accuracy : {float(s.get('top1_acc', 0.0)) * 100:.2f}%",
                f"Top-3 Accuracy : {float(s.get('top3_acc', 0.0)) * 100:.2f}%",
                f"Top-5 Accuracy : {float(s.get('top5_acc', 0.0)) * 100:.2f}%",
            ]
            self.metrics_var.set("\n".join(lines))
        except Exception:
            self.metrics_var.set("评估摘要格式异常，请重新运行 evaluate_model.py。")

    def show_topk_help(self):
        """弹窗展示 Top-K 指标说明。"""
        messagebox.showinfo(
            "Top-K 指标说明",
            (
                "Top-1 / Top-3 / Top-5 是分类模型在测试集上的整体准确率指标。\n\n"
                "1) Top-1：模型第1名预测就是正确类别的比例。\n"
                "2) Top-3：正确类别出现在模型前3名预测中的比例。\n"
                "3) Top-5：正确类别出现在模型前5名预测中的比例。\n\n"
                "例子：某张图真实类别是“玫瑰”，模型预测前3名为\n"
                "“月季、玫瑰、山茶花”。\n"
                "- Top-1 记错（第1名不是玫瑰）\n"
                "- Top-3 记对（玫瑰在前3名里）\n"
                "- Top-5 也记对\n\n"
                "一般来说：Top-1 最严格，Top-5 最宽松；数值越高越好。"
            ),
        )

    def refresh_eval_metrics(self):
        """重新加载评估摘要并刷新显示。"""
        summary = load_eval_summary()
        if summary is None:
            if messagebox.askyesno(
                "提示",
                "未找到评估摘要文件。\n是否现在自动运行评估并生成指标？\n\n"
                "（首次评估可能需要几分钟）",
            ):
                ok, msg = generate_eval_summary()
                if not ok:
                    self.eval_summary = {}
                    self._render_metrics()
                    messagebox.showerror("错误", msg)
                    return
                summary = load_eval_summary()
                if summary is None:
                    self.eval_summary = {}
                    self._render_metrics()
                    messagebox.showerror("错误", "摘要文件生成后读取失败。")
                    return
            else:
                self.eval_summary = {}
                self._render_metrics()
                return
        self.eval_summary = summary
        self._render_metrics()
        messagebox.showinfo("提示", "评估指标已刷新。")

    def export_profiles_for_thesis(self):
        """手动导出/覆盖花卉资料 JSON。"""
        try:
            out = export_flower_profiles_json()
            self.flower_profiles = load_flower_profiles(out)
            messagebox.showinfo("提示", f"花卉资料已导出：\n{out}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{e}")
    
    def predict_current_image(self):
        """识别当前选择的图片"""
        if not self.current_img_path:
            messagebox.showwarning("警告", "请先选择一张图片！")
            return
        
        try:
            # 预测
            top_class = predict_image(self.model, self.class_names_cn, self.current_img_path)
            
            # 【修改：显示中文结果】
            self.top_class_var.set(top_class)
            self._render_flower_profile(top_class)
        
        except Exception as e:
            messagebox.showerror("错误", f"识别失败：{str(e)}")

# ===================== 【主程序】 =====================
def _launch_main_app(root: tk.Tk):
    """加载模型并进入主界面。"""
    root.title("校园花卉种类识别系统")
    root.geometry("1200x800")
    root.resizable(True, True)

    loading = tk.Label(
        root, text="正在加载模型，请稍候…", font=("微软雅黑", 14),
        fg="#667085", bg="#F5F7FB",
    )
    loading.pack(expand=True)
    root.update()

    print("正在加载模型...")
    model, class_names_cn = load_model_and_classes()
    eval_summary = load_eval_summary()
    print("模型加载完成！")

    loading.destroy()
    FlowerRecognitionGUI(root, model, class_names_cn, eval_summary=eval_summary)


if __name__ == "__main__":
    root = tk.Tk()
    _launch_main_app(root)
    root.mainloop()