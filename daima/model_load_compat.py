# -*- coding: utf-8 -*-
"""
model_load_compat.py
====================
加载旧版 TensorFlow/Keras 保存的 .h5 模型（Kaggle / TF2 训练常见）。

Keras 3 的 BatchNormalization 不再接受 renorm* 参数，Dense 不再接受 quantization_config，
直接 load_model 会报错。本模块提供与 prepare_and_train_2k.py 一致的 custom_objects。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from tensorflow.keras import layers
from tensorflow.keras.models import load_model as _keras_load_model

_RENORM_KEYS = frozenset({"renorm", "renorm_clipping", "renorm_momentum"})


class BatchNormalizationCompat(layers.BatchNormalization):
    @classmethod
    def from_config(cls, config):
        cfg = {k: v for k, v in dict(config).items() if k not in _RENORM_KEYS}
        return super().from_config(cfg)


class DenseCompat(layers.Dense):
    @classmethod
    def from_config(cls, config):
        cfg = dict(config)
        cfg.pop("quantization_config", None)
        return super().from_config(cfg)


def get_legacy_h5_custom_objects(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "BatchNormalization": BatchNormalizationCompat,
        "Dense": DenseCompat,
    }
    if extra:
        out.update(extra)
    return out


def load_keras_h5(
    filepath: str,
    *,
    compile: bool = True,
    custom_objects: Optional[Dict[str, Any]] = None,
):
    """加载 .h5；自动处理 BatchNormalization renorm 与 Dense quantization_config。"""
    return _keras_load_model(
        filepath,
        custom_objects=get_legacy_h5_custom_objects(custom_objects),
        compile=compile,
    )
