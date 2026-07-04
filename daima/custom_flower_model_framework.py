"""
custom_flower_model_framework.py
================================
【整体说明】
这个文件定义了一个用于花卉图像分类的深度学习模型框架，叫做 FlowerNet。

【核心思路 - 用大白话解释神经网络在做什么】
想象你在教一个孩子认花：
  1. 先看整体形状（茎、叶、花瓣的大致轮廓）→ 浅层特征
  2. 再看细节（花瓣纹理、颜色分布、花蕊形状）→ 深层特征
  3. 最后综合判断："这是玫瑰！"→ 分类头

神经网络做的事情完全一样，只不过用数学运算代替了人眼：
  - 输入：一张 300×300 的彩色图片（3个颜色通道 R/G/B）
  - 中间：一层层"卷积"提取越来越抽象的特征
  - 输出：104个数字，每个数字代表"是这种花"的概率

【什么是卷积（Conv2D）？】
用一个小"滤镜"（比如3×3的矩阵）在图片上滑动，
每次计算滤镜覆盖区域的加权和，得到一个新的数值。
多个不同的滤镜 = 多个"通道"，每个通道检测不同的特征（边缘、颜色、纹理等）。

【什么是批归一化（BatchNormalization）？】
训练时每层输出数值范围可能差异很大，导致训练不稳定。
BatchNorm 把每批数据的输出归一化到均值为0、方差为1，让训练更稳定、收敛更快。

【什么是激活函数（Activation）？】
神经网络如果只有线性运算，无论多少层都等价于一层。
激活函数引入"非线性"，让网络能学习复杂的模式。
这里主要用 Swish（x * sigmoid(x)），比 ReLU 效果更好。

【文件结构】
单一实现：多种 Block、注意力与分类头；build_flowernet() 为兼容入口，build_flowernet_v2() 为完整工厂。

【使用方法】
    from custom_flower_model_framework import build_flowernet
    model = build_flowernet(input_shape=(300, 300, 3), num_classes=104)
"""

from __future__ import annotations  # 允许类型注解中使用字符串形式的类名（Python 3.10以下兼容性）

from dataclasses import dataclass   # dataclass：自动生成 __init__ 等方法，让配置类更简洁
import math                          # 数学函数库，用 math.ceil（向上取整）和 math.log2
from typing import Dict, List, Tuple # 类型注解工具（Dict=字典, List=列表, Tuple=元组）

import tensorflow as tf              # TensorFlow：Google开发的深度学习框架
from tensorflow.keras import Model, layers  # Keras高级API：Model=模型类, layers=各种网络层


# ===================================================================
# 【配置结构】
# 同一个网络结构，通过调整"宽度"和"深度"可以得到不同大小的模型：
#   tiny（小）：参数少，速度快，精度稍低
#   small（中）：平衡版本，论文默认使用
#   base（大）：参数多，速度慢，精度更高
# 这种"复合缩放"思路来自 EfficientNet 论文（Google, 2019）
# ===================================================================


@dataclass(frozen=True)  # frozen=True：配置创建后不可修改，防止意外改动
class FlowerNetConfig:
    """
    模型配置数据类，存储一个 FlowerNet 变体的所有超参数。

    字段解释：
      name:             配置名称，如 "tiny" / "small" / "base"
      width_mult:       宽度倍数，控制每层的通道数（越大模型越"宽"，能学更多特征）
      depth_mult:       深度倍数，控制每阶段重复的Block数（越大模型越"深"）
      stem_channels:    第一个卷积层（Stem）的输出通道数
      top_channels:     最后一个卷积层（Top）的输出通道数
      drop_connect_rate: 随机深度的最大丢弃概率（防止过拟合的正则化手段）
    """
    name: str
    width_mult: float
    depth_mult: float
    stem_channels: int
    top_channels: int
    drop_connect_rate: float


# 三种预设配置：tiny（轻量）/ small（标准）/ base（较大）
FLOWERNET_CONFIGS: Dict[str, FlowerNetConfig] = {
    "tiny":  FlowerNetConfig("tiny",  0.75, 0.75, 32, 192, 0.08),  # 通道数×0.75，层数×0.75
    "small": FlowerNetConfig("small", 1.00, 1.00, 40, 256, 0.10),  # 标准版本，论文基准
    "base":  FlowerNetConfig("base",  1.20, 1.20, 48, 320, 0.12),  # 通道数×1.2，层数×1.2
}

# 网络各阶段的默认配置，每个元组含义：
# (expand_ratio, out_channels, repeats, kernel_size, stride)
#  扩展比例      输出通道数    重复次数   卷积核大小   步长
# stride=2 表示该阶段会把特征图尺寸缩小一半（下采样）
DEFAULT_STAGE_CFG: List[Tuple[int, int, int, int, int]] = [
    (1,  24, 2, 3, 1),  # 阶段1：不扩展，24通道，重复2次，3×3卷积，不下采样
    (4,  32, 3, 3, 2),  # 阶段2：扩展4倍，32通道，重复3次，3×3卷积，下采样
    (4,  48, 3, 5, 2),  # 阶段3：扩展4倍，48通道，重复3次，5×5卷积，下采样
    (6,  96, 4, 3, 2),  # 阶段4：扩展6倍，96通道，重复4次，3×3卷积，下采样
    (6, 136, 4, 5, 1),  # 阶段5：扩展6倍，136通道，重复4次，5×5卷积，不下采样
    (6, 192, 5, 5, 2),  # 阶段6：扩展6倍，192通道，重复5次，5×5卷积，下采样
]


# ===================================================================
# 【工具函数】
# ===================================================================


def round_filters(filters: int, width_mult: float, divisor: int = 8) -> int:
    """
    EfficientNet 风格的通道数缩放函数。

    【为什么要缩放通道数？】
    当 width_mult=0.75 时，原本32个通道应该变成 32×0.75=24 个。
    但通道数最好是8的倍数（GPU计算效率更高），所以需要取整。

    【参数】
    filters:    原始通道数
    width_mult: 宽度倍数（如 0.75, 1.0, 1.2）
    divisor:    对齐到这个数的倍数（默认8，GPU友好）
    """
    if width_mult == 1.0:
        return filters  # 不缩放时直接返回原值
    scaled = filters * width_mult
    # 四舍五入到 divisor 的倍数
    new_filters = int(scaled + divisor / 2) // divisor * divisor
    new_filters = max(divisor, new_filters)  # 至少保留 divisor 个通道
    # 如果取整后缩水超过10%，补一个 divisor
    if new_filters < 0.9 * scaled:
        new_filters += divisor
    return int(new_filters)


def round_repeats(repeats: int, depth_mult: float) -> int:
    """
    EfficientNet 风格的深度缩放函数。

    depth_mult=0.75 时，原本重复3次的Block变成 3×0.75=2.25 次。
    用 math.ceil 向上取整，确保至少保留足够的层数。
    """
    return int(math.ceil(repeats * depth_mult))


def stochastic_depth(x, drop_rate: float, name: str):
    """
    随机深度（Stochastic Depth）正则化。

    【原理】
    训练时，以 drop_rate 的概率随机"跳过"整个Block（把输出置零）。
    这迫使网络不依赖任何单一层，提高泛化能力，类似 Dropout 但作用于整个Block。

    noise_shape=(None, 1, 1, 1) 表示：
      同一张图片的所有像素位置要么全部丢弃，要么全部保留（按样本丢弃，不是按像素）。

    推理时（training=False）Dropout 自动关闭，不影响预测结果。
    """
    if drop_rate <= 0.0:
        return x  # 不丢弃时直接返回
    return layers.Dropout(drop_rate, noise_shape=(None, 1, 1, 1), name=name)(x)


def conv_bn_act(
    x,
    filters: int,
    kernel_size: int,
    strides: int = 1,
    activation: str = "swish",
    use_bias: bool = False,
    name_prefix: str = "conv",
):
    """
    卷积 + 批归一化 + 激活函数 的标准三件套。

    【为什么这三个总是一起用？】
    1. Conv2D：提取空间特征（检测边缘、纹理等）
    2. BatchNormalization：归一化输出，稳定训练（有BN时不需要偏置，use_bias=False）
    3. Activation(swish)：引入非线性，让网络能学习复杂模式

    【参数】
    x:           输入特征图（形状：[batch, height, width, channels]）
    filters:     输出通道数（即滤镜数量）
    kernel_size: 卷积核大小（如3表示3×3）
    strides:     步长（2表示输出尺寸减半，即下采样）
    activation:  激活函数名称（默认swish）
    """
    x = layers.Conv2D(
        filters,
        kernel_size,
        strides=strides,
        padding="same",              # "same"填充：输出尺寸 = 输入尺寸 / strides
        use_bias=use_bias,
        kernel_initializer="he_normal",  # He初始化：适合Swish/ReLU的权重初始化方法
        name=f"{name_prefix}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
    x = layers.Activation(activation, name=f"{name_prefix}_{activation}")(x)
    return x


# ===================================================================
# 【注意力模块】
#
# 【什么是注意力机制？】
# 人眼看图片时，会自动"关注"重要区域（比如花朵本身），忽略背景。
# 注意力机制让神经网络也能做到这一点：
#   - 给"重要"的特征通道/位置分配更高的权重（接近1）
#   - 给"不重要"的特征分配接近0的权重
#
# 这里提供三种注意力模块，复杂度依次增加：
#   SE   → 只关注"哪些通道重要"（通道注意力，参数较多）
#   ECA  → 只关注"哪些通道重要"（通道注意力，参数极少）
#   CBAM → 同时关注"哪些通道重要"和"哪些位置重要"（双重注意力）
# ===================================================================


def se_block(x, se_ratio: float = 0.25, name_prefix: str = "se"):
    """
    SE（Squeeze-and-Excitation）通道注意力模块。
    论文：Squeeze-and-Excitation Networks（Hu et al., 2018）

    【原理 - 三步走】
    1. Squeeze（压缩）：全局平均池化，把每个通道的空间信息压缩成一个数
       [batch, H, W, C] → [batch, C]（每个通道的"全局平均强度"）

    2. Excitation（激励）：用两个1×1卷积学习通道间的依赖关系
       先压缩到 C/4 个通道，再恢复到 C 个通道，最后用 sigmoid 归一化到 [0,1]

    3. Scale（缩放）：把学到的权重乘回原始特征图
       重要通道权重接近1（保留），不重要通道权重接近0（抑制）

    se_ratio: 中间层的压缩比例（0.25表示压缩到原通道数的1/4）
    """
    channels = int(x.shape[-1])
    reduced = max(1, int(channels * se_ratio))  # 中间层通道数，至少为1

    # Step 1: Squeeze - 全局平均池化，把 [H,W,C] 压缩成 [1,1,C]
    z = layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    z = layers.Reshape((1, 1, channels), name=f"{name_prefix}_reshape")(z)

    # Step 2: Excitation - 两个1×1卷积学习通道权重
    z = layers.Conv2D(reduced, 1, activation="swish", name=f"{name_prefix}_reduce")(z)    # 压缩
    z = layers.Conv2D(channels, 1, activation="sigmoid", name=f"{name_prefix}_expand")(z) # 恢复+归一化

    # Step 3: Scale - 通道加权（广播乘法）
    return layers.Multiply(name=f"{name_prefix}_scale")([x, z])


def eca_block(x, gamma: int = 2, b: int = 1, name_prefix: str = "eca"):
    """
    ECA（Efficient Channel Attention）通道注意力模块。
    论文：ECA-Net: Efficient Channel Attention（Wang et al., 2020）

    【与SE的区别】
    SE用两个全连接层（参数较多），ECA只用一个1D卷积（参数极少）。
    核心思想：相邻通道之间的关系比远距离通道更重要，
    所以用局部1D卷积（而不是全连接）来捕获通道间依赖。

    卷积核大小 k 根据通道数 C 自动计算，通道数越多感受野越大。
    """
    channels = int(x.shape[-1])
    # 根据通道数自适应计算1D卷积核大小（必须是奇数，至少为3）
    t = int(abs((math.log2(channels) + b) / gamma))
    k = t if t % 2 else t + 1
    k = max(3, k)

    # 全局平均池化后在通道维度做局部1D卷积
    z = layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    z = layers.Reshape((channels, 1), name=f"{name_prefix}_reshape1")(z)
    z = layers.Conv1D(1, kernel_size=k, padding="same", use_bias=False, name=f"{name_prefix}_conv1d")(z)
    z = layers.Activation("sigmoid", name=f"{name_prefix}_sigmoid")(z)
    z = layers.Reshape((1, 1, channels), name=f"{name_prefix}_reshape2")(z)
    return layers.Multiply(name=f"{name_prefix}_scale")([x, z])


def cbam_block(x, ratio: int = 16, name_prefix: str = "cbam"):
    """
    CBAM（Convolutional Block Attention Module）双重注意力模块。
    论文：CBAM: Convolutional Block Attention Module（Woo et al., 2018）

    【原理 - 两阶段注意力】
    阶段1：通道注意力（Channel Attention）
      - 同时用全局平均池化和全局最大池化提取通道统计信息
      - 两路特征经过共享的全连接层后相加，sigmoid归一化
      - 结果：每个通道一个权重，告诉网络"哪些通道重要"

    阶段2：空间注意力（Spatial Attention）
      - 在通道维度上分别做平均和最大，得到两张空间热力图
      - 拼接后用7×7卷积融合，sigmoid归一化
      - 结果：每个空间位置一个权重，告诉网络"哪些位置重要"
    """
    channels = int(x.shape[-1])
    hidden = max(8, channels // ratio)  # 全连接层的隐藏维度

    # ---- 阶段1：通道注意力 ----
    avg_pool = layers.GlobalAveragePooling2D(name=f"{name_prefix}_cavg")(x)
    max_pool = layers.GlobalMaxPooling2D(name=f"{name_prefix}_cmax")(x)

    # 两路共享同一对全连接层（共享权重，减少参数量）
    shared_fc1 = layers.Dense(hidden, activation="relu", name=f"{name_prefix}_fc1")
    shared_fc2 = layers.Dense(channels, name=f"{name_prefix}_fc2")

    avg_attn = shared_fc2(shared_fc1(avg_pool))
    max_attn = shared_fc2(shared_fc1(max_pool))
    c_attn = layers.Add(name=f"{name_prefix}_cadd")([avg_attn, max_attn])
    c_attn = layers.Activation("sigmoid", name=f"{name_prefix}_csigmoid")(c_attn)
    c_attn = layers.Reshape((1, 1, channels), name=f"{name_prefix}_creshape")(c_attn)

    x = layers.Multiply(name=f"{name_prefix}_cscale")([x, c_attn])  # 通道加权

    # ---- 阶段2：空间注意力 ----
    # 在通道维度做平均和最大，得到两张 [H,W,1] 的热力图
    avg_map = layers.Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True), name=f"{name_prefix}_savg")(x)
    max_map = layers.Lambda(lambda t: tf.reduce_max(t, axis=-1, keepdims=True), name=f"{name_prefix}_smax")(x)
    s = layers.Concatenate(axis=-1, name=f"{name_prefix}_sconcat")([avg_map, max_map])  # 拼接成 [H,W,2]
    s = layers.Conv2D(1, kernel_size=7, padding="same", activation="sigmoid", name=f"{name_prefix}_sconv")(s)
    return layers.Multiply(name=f"{name_prefix}_sscale")([x, s])  # 空间加权


def apply_attention(x, attention_type: str, name_prefix: str):
    """
    注意力模块的统一调度函数。

    根据 attention_type 字符串选择对应的注意力模块：
      "none" → 不使用注意力（直接返回原特征，用于消融实验对比）
      "se"   → SE 通道注意力
      "eca"  → ECA 高效通道注意力
      "cbam" → CBAM 双重注意力（通道+空间）
    """
    if attention_type == "none":
        return x
    if attention_type == "se":
        return se_block(x, name_prefix=f"{name_prefix}_se")
    if attention_type == "eca":
        return eca_block(x, name_prefix=f"{name_prefix}_eca")
    if attention_type == "cbam":
        return cbam_block(x, name_prefix=f"{name_prefix}_cbam")
    raise ValueError(f"Unsupported attention_type={attention_type}")


# ===================================================================
# 【基础 Block】
#
# 【什么是 Block？】
# Block 是网络的基本构建单元，就像乐高积木。
# 把多个 Block 堆叠起来，就构成了整个网络的"主干"（Backbone）。
#
# 这里提供三种 Block，可以在消融实验中互相替换对比效果：
#   MBConv      → 来自 EfficientNet，先扩展通道再深度卷积再压缩
#   FusedMBConv → 来自 EfficientNetV2，把扩展和深度卷积合并成普通卷积
#   ConvNeXt    → 来自 ConvNeXt，借鉴 Transformer 的设计思路
# ===================================================================


def mbconv_block(
    x,
    out_channels: int,
    expand_ratio: int,
    kernel_size: int,
    stride: int,
    drop_rate: float,
    attention_type: str,
    name_prefix: str,
):
    """
    MBConv（Mobile Inverted Bottleneck Convolution）Block。
    来自 MobileNetV2 / EfficientNet，是移动端高效网络的核心模块。

    【结构流程】
    输入 → [1×1扩展卷积] → 深度卷积(DWConv) → [注意力] → 1×1投影卷积 → (+残差)

    【为什么叫"倒置瓶颈"？】
    传统瓶颈：宽→窄→宽（先压缩再扩展）
    MBConv：  窄→宽→窄（先扩展再压缩），所以叫"倒置"

    【深度卷积（DepthwiseConv2D）是什么？】
    普通卷积：每个滤镜同时处理所有通道（参数多）
    深度卷积：每个滤镜只处理一个通道（参数极少，速度快）
    两者组合（深度可分离卷积）可以大幅减少计算量。

    【残差连接（Residual Connection）】
    当 stride=1 且输入输出通道数相同时，把输入直接加到输出上。
    好处：梯度可以直接从输出流回输入，解决深层网络的梯度消失问题。
    """
    in_channels = int(x.shape[-1])
    hidden_dim = in_channels * expand_ratio  # 扩展后的通道数
    identity = x  # 保存输入，用于后面的残差连接

    # Step 1: 扩展（expand_ratio=1时跳过，避免无意义的1×1卷积）
    if expand_ratio != 1:
        x = conv_bn_act(
            x, filters=hidden_dim, kernel_size=1, strides=1,
            activation="swish", name_prefix=f"{name_prefix}_expand",
        )

    # Step 2: 深度卷积（每个通道独立卷积，提取空间特征）
    x = layers.DepthwiseConv2D(
        kernel_size, strides=stride, padding="same", use_bias=False,
        depthwise_initializer="he_normal", name=f"{name_prefix}_dw",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_dw_bn")(x)
    x = layers.Activation("swish", name=f"{name_prefix}_dw_swish")(x)

    # Step 3: 注意力（可选，根据 attention_type 决定用哪种）
    x = apply_attention(x, attention_type=attention_type, name_prefix=name_prefix)

    # Step 4: 投影（压缩回目标通道数，无激活函数）
    x = layers.Conv2D(
        out_channels, 1, padding="same", use_bias=False,
        kernel_initializer="he_normal", name=f"{name_prefix}_project",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_project_bn")(x)

    # Step 5: 残差连接（仅当尺寸不变且通道数相同时才能相加）
    if stride == 1 and in_channels == out_channels:
        x = stochastic_depth(x, drop_rate, name=f"{name_prefix}_sd")
        x = layers.Add(name=f"{name_prefix}_add")([identity, x])
    return x


def fused_mbconv_block(
    x,
    out_channels: int,
    expand_ratio: int,
    kernel_size: int,
    stride: int,
    drop_rate: float,
    attention_type: str,
    name_prefix: str,
):
    """
    Fused-MBConv Block。
    来自 EfficientNetV2，将 MBConv 的"扩展1×1卷积 + 深度卷积"融合成一个普通卷积。

    【与 MBConv 的区别】
    MBConv：      1×1扩展 → 深度卷积(k×k) → 1×1投影
    FusedMBConv： k×k普通卷积（扩展+空间特征一步完成） → 1×1投影

    【什么时候用 FusedMBConv 更好？】
    在网络的浅层（特征图较大时），FusedMBConv 比 MBConv 更快，
    因为深度卷积在大特征图上的内存访问效率较低。
    EfficientNetV2 在前几个阶段用 FusedMBConv，后几个阶段用 MBConv。
    """
    in_channels = int(x.shape[-1])
    identity = x
    hidden_dim = in_channels * expand_ratio

    if expand_ratio == 1:
        # expand_ratio=1 时直接用一个 k×k 卷积完成所有操作
        x = conv_bn_act(
            x, filters=out_channels, kernel_size=kernel_size, strides=stride,
            activation="swish", name_prefix=f"{name_prefix}_fused",
        )
    else:
        # 先用 k×k 普通卷积扩展通道（同时提取空间特征）
        x = conv_bn_act(
            x, filters=hidden_dim, kernel_size=kernel_size, strides=stride,
            activation="swish", name_prefix=f"{name_prefix}_expand",
        )
        x = apply_attention(x, attention_type=attention_type, name_prefix=name_prefix)
        # 再用 1×1 卷积投影到目标通道数
        x = layers.Conv2D(
            out_channels, 1, padding="same", use_bias=False,
            kernel_initializer="he_normal", name=f"{name_prefix}_project",
        )(x)
        x = layers.BatchNormalization(name=f"{name_prefix}_project_bn")(x)

    if stride == 1 and in_channels == out_channels:
        x = stochastic_depth(x, drop_rate, name=f"{name_prefix}_sd")
        x = layers.Add(name=f"{name_prefix}_add")([identity, x])
    return x


def convnext_block(
    x,
    out_channels: int,
    kernel_size: int,
    stride: int,
    drop_rate: float,
    name_prefix: str,
):
    """
    轻量 ConvNeXt-like Block。
    来自 ConvNeXt（Liu et al., 2022），借鉴了 Vision Transformer 的设计思路。

    【结构流程】
    输入 → 深度卷积(k×k) → LayerNorm → 1×1扩展(×4) → 1×1压缩 → (+残差)

    【与 MBConv 的主要区别】
    1. 用 LayerNorm 替代 BatchNorm（更接近 Transformer 的归一化方式）
    2. 用 GELU 激活函数替代 Swish
    3. 扩展比例固定为4（中间层通道数 = 输出通道数 × 4）
    4. 没有独立的注意力模块（ConvNeXt 认为大卷积核本身就有注意力效果）

    【LayerNorm vs BatchNorm】
    BatchNorm：对一批数据的同一通道归一化（依赖batch size）
    LayerNorm：对单个样本的所有通道归一化（不依赖batch size，更稳定）
    """
    in_channels = int(x.shape[-1])
    identity = x

    # 当尺寸或通道数改变时，残差分支也需要做相应变换（shortcut projection）
    if stride > 1 or in_channels != out_channels:
        identity = layers.Conv2D(out_channels, 1, strides=stride, padding="same", name=f"{name_prefix}_skip")(identity)
        identity = layers.BatchNormalization(name=f"{name_prefix}_skip_bn")(identity)

    # 深度卷积：提取局部空间特征（大卷积核捕获更大感受野）
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, padding="same", name=f"{name_prefix}_dw")(x)
    # LayerNorm：在通道维度归一化（ConvNeXt 的标志性设计）
    x = layers.LayerNormalization(epsilon=1e-6, name=f"{name_prefix}_ln")(x)
    # 两个 1×1 卷积：先扩展到 4×out_channels，再压缩回 out_channels（类似 FFN）
    x = layers.Conv2D(4 * out_channels, 1, activation="gelu", name=f"{name_prefix}_pw1")(x)
    x = layers.Conv2D(out_channels, 1, name=f"{name_prefix}_pw2")(x)
    x = stochastic_depth(x, drop_rate, name=f"{name_prefix}_sd")
    x = layers.Add(name=f"{name_prefix}_add")([identity, x])
    return x


# ===================================================================
# 【分类头（Classification Head）】
#
# 【什么是分类头？】
# 主干网络（Backbone）输出的是一个三维特征图 [H, W, C]，
# 分类头把它转换成一个一维向量，再映射到 num_classes 个类别概率。
#
# 【GAP vs GMP】
# GAP（全局平均池化）：对每个通道求所有位置的平均值
#   → 捕获"整体"特征，对噪声不敏感
# GMP（全局最大池化）：对每个通道取所有位置的最大值
#   → 捕获"最显著"特征，对局部突出特征更敏感
# 两者拼接（multiscale）= 同时保留整体信息和局部显著信息
# ===================================================================


def flower_head(
    x,
    num_classes: int,
    head_type: str = "multiscale",
    dropout: float = 0.35,
):
    """
    自定义分类头，将特征图转换为分类概率。

    head_type 选项：
      "gap"        → 仅全局平均池化（简单基线）
      "multiscale" → GAP + GMP 拼接（多尺度融合，论文创新点）

    【全连接层的作用】
    两个 Dense 层（512→256）逐步压缩特征维度，
    学习特征之间的高阶组合关系，最终映射到类别空间。

    【Dropout 的作用】
    训练时随机关闭一部分神经元（第一层35%，第二层约25%），
    防止模型过度依赖某些特征，提高泛化能力。

    【softmax 输出】
    最后一层用 softmax 激活，把 104 个原始分数转换成概率分布
    （所有类别概率之和 = 1），概率最大的类别就是预测结果。
    """
    if head_type == "gap":
        feat = layers.GlobalAveragePooling2D(name="head_gap")(x)
    elif head_type == "multiscale":
        gap = layers.GlobalAveragePooling2D(name="head_gap")(x)
        gmp = layers.GlobalMaxPooling2D(name="head_gmp")(x)
        feat = layers.Concatenate(name="head_concat")([gap, gmp])  # 拼接，特征维度翻倍
    else:
        raise ValueError(f"Unsupported head_type={head_type}")

    # 全连接层1：512个神经元，swish激活
    feat = layers.Dense(512, activation="swish", name="head_fc1")(feat)
    feat = layers.BatchNormalization(name="head_bn1")(feat)
    feat = layers.Dropout(dropout, name="head_drop1")(feat)

    # 全连接层2：256个神经元，swish激活
    feat = layers.Dense(256, activation="swish", name="head_fc2")(feat)
    feat = layers.BatchNormalization(name="head_bn2")(feat)
    feat = layers.Dropout(dropout * 0.7, name="head_drop2")(feat)  # 第二层dropout稍小

    # 输出层：num_classes个神经元，softmax输出概率分布
    return layers.Dense(num_classes, activation="softmax", name="pred")(feat)


# ===================================================================
# 【模型工厂函数】
#
# 工厂函数负责把所有模块"组装"成一个完整的模型。
# 就像汽车工厂：零件（Block、注意力、分类头）都准备好了，
# 工厂函数按照设计图把它们拼装成一辆完整的车。
# ===================================================================


def build_flowernet(
    input_shape=(300, 300, 3),
    num_classes: int = 104,
    width_mult: float = 1.0,
    depth_mult: float = 1.0,
    use_se: bool = True,
    use_multiscale_head: bool = True,
    drop_connect_rate: float = 0.1,
) -> Model:
    """
    兼容旧接口的简化工厂函数（内部调用 build_flowernet_v2）。

    【参数说明】
    input_shape:        输入图片尺寸，默认 (300, 300, 3) 即300×300的RGB图
    num_classes:        分类数量，花卉数据集默认104种
    width_mult:         宽度倍数，控制通道数（1.0=标准，>1.0=更宽更强）
    depth_mult:         深度倍数，控制层数（1.0=标准，>1.0=更深更强）
    use_se:             是否使用SE注意力（True=使用，False=不使用，用于消融实验）
    use_multiscale_head: 是否使用多尺度分类头（True=GAP+GMP，False=仅GAP）
    drop_connect_rate:  随机深度的最大丢弃率（越大正则化越强）
    """
    return build_flowernet_v2(
        input_shape=input_shape,
        num_classes=num_classes,
        variant="small",
        block_type="mbconv",
        attention_type=("se" if use_se else "none"),
        head_type=("multiscale" if use_multiscale_head else "gap"),
        width_mult=width_mult,
        depth_mult=depth_mult,
        drop_connect_rate=drop_connect_rate,
    )


def build_flowernet_v2(
    input_shape=(300, 300, 3),
    num_classes: int = 104,
    variant: str = "small",
    block_type: str = "mbconv",
    attention_type: str = "se",
    head_type: str = "multiscale",
    width_mult: float | None = None,
    depth_mult: float | None = None,
    drop_connect_rate: float | None = None,
    stage_cfg: List[Tuple[int, int, int, int, int]] | None = None,
) -> Model:
    """
    完整的模型构建函数（论文消融实验推荐使用这个）。

    【参数说明】
    variant:        模型规模，"tiny" / "small" / "base"
    block_type:     主干Block类型，"mbconv" / "fused_mbconv" / "convnext"
    attention_type: 注意力类型，"none" / "se" / "eca" / "cbam"
    head_type:      分类头类型，"gap" / "multiscale"
    width_mult:     覆盖 variant 的宽度倍数（None=使用variant默认值）
    depth_mult:     覆盖 variant 的深度倍数（None=使用variant默认值）
    drop_connect_rate: 覆盖 variant 的随机深度率（None=使用variant默认值）
    stage_cfg:      自定义阶段配置（None=使用DEFAULT_STAGE_CFG）

    【模型构建流程】
    1. 读取配置（variant → FlowerNetConfig）
    2. 计算实际通道数和层数（应用 width_mult / depth_mult）
    3. 构建 Stem（第一个卷积层，快速降低分辨率）
    4. 逐阶段堆叠 Block（6个阶段，每阶段重复若干次）
    5. 构建 Top（最后一个卷积层，提升通道数）
    6. 接分类头，输出概率
    """
    if variant not in FLOWERNET_CONFIGS:
        raise ValueError(f"Unknown variant={variant}, choose from {list(FLOWERNET_CONFIGS)}")
    cfg = FLOWERNET_CONFIGS[variant]

    # 优先使用传入的参数，否则使用 variant 的默认值
    w = cfg.width_mult if width_mult is None else width_mult
    d = cfg.depth_mult if depth_mult is None else depth_mult
    dc = cfg.drop_connect_rate if drop_connect_rate is None else drop_connect_rate
    stem = round_filters(cfg.stem_channels, w)   # Stem 层通道数（缩放后）
    top = round_filters(cfg.top_channels, w)     # Top 层通道数（缩放后）
    stages = DEFAULT_STAGE_CFG if stage_cfg is None else stage_cfg

    # ---- 构建模型 ----
    inputs = layers.Input(shape=input_shape, name="input")

    # Stem：第一个卷积，stride=2 把 300×300 → 150×150，快速降低计算量
    x = conv_bn_act(inputs, stem, kernel_size=3, strides=2, activation="swish", name_prefix="stem")

    # 计算总Block数，用于线性递增随机深度率
    # 越靠近输出的Block，drop_rate越大（浅层更重要，不能丢太多）
    total_blocks = sum(round_repeats(rep, d) for _, _, rep, _, _ in stages)
    block_id = 0

    # 逐阶段构建主干
    for stage_idx, (expand, out_ch, repeats, kernel, stride) in enumerate(stages):
        out_ch = round_filters(out_ch, w)    # 应用宽度缩放
        reps = round_repeats(repeats, d)     # 应用深度缩放
        for i in range(reps):
            # 每个阶段只有第一个Block使用原始stride（下采样），后续Block stride=1
            cur_stride = stride if i == 0 else 1
            # 随机深度率线性递增：第一个Block=0，最后一个Block=dc
            cur_drop = dc * block_id / max(1, total_blocks - 1)
            name = f"s{stage_idx + 1}_b{i + 1}"  # 命名规则：s1_b1, s1_b2, s2_b1, ...

            if block_type == "mbconv":
                x = mbconv_block(x, out_channels=out_ch, expand_ratio=expand,
                                 kernel_size=kernel, stride=cur_stride,
                                 drop_rate=cur_drop, attention_type=attention_type,
                                 name_prefix=name)
            elif block_type == "fused_mbconv":
                x = fused_mbconv_block(x, out_channels=out_ch, expand_ratio=expand,
                                       kernel_size=kernel, stride=cur_stride,
                                       drop_rate=cur_drop, attention_type=attention_type,
                                       name_prefix=name)
            elif block_type == "convnext":
                x = convnext_block(x, out_channels=out_ch, kernel_size=kernel,
                                   stride=cur_stride, drop_rate=cur_drop,
                                   name_prefix=name)
            else:
                raise ValueError(f"Unsupported block_type={block_type}")
            block_id += 1

    # Top：1×1卷积提升通道数，为分类头准备更丰富的特征
    x = conv_bn_act(x, top, kernel_size=1, strides=1, activation="swish", name_prefix="top")

    # 分类头：把特征图转换成类别概率
    outputs = flower_head(x, num_classes=num_classes, head_type=head_type, dropout=0.35)

    # 模型名称包含所有关键配置，方便实验记录
    name = f"FlowerNet_{variant}_{block_type}_{attention_type}_{head_type}"
    return Model(inputs, outputs, name=name)


def list_flowernet_options():
    """
    返回所有可选配置项，方便训练脚本或命令行工具查询。

    消融实验时，可以遍历这些选项，逐一对比不同配置的效果：
      - 固定其他参数，只改变 block_type → 对比不同Block的效果
      - 固定其他参数，只改变 attention_type → 对比不同注意力的效果
      - 固定其他参数，只改变 head_type → 对比不同分类头的效果
    """
    return {
        "variant":        list(FLOWERNET_CONFIGS.keys()),          # ["tiny", "small", "base"]
        "block_type":     ["mbconv", "fused_mbconv", "convnext"],
        "attention_type": ["none", "se", "eca", "cbam"],
        "head_type":      ["gap", "multiscale"],
    }


if __name__ == "__main__":
    # 直接运行此文件时，构建一个 small 版本的模型并打印结构摘要
    demo = build_flowernet_v2(
        input_shape=(300, 300, 3),
        num_classes=104,
        variant="small",
        block_type="mbconv",
        attention_type="se",
        head_type="multiscale",
    )
    demo.summary()  # 打印每一层的名称、输出形状、参数量
    print("Options:", list_flowernet_options())
