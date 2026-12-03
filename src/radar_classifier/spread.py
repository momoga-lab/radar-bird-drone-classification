"""Extract and standardize the enabled temporal features."""

import numpy as np

def spread_from_centered(centered, mode="both"):
    # 和原始 Std/IQR 提取公式一致，复用 CNN 已完成的中位数中心化。
    values = np.zeros(32, dtype=np.float64)
    if mode == "none":
        return values
    traces = centered.reshape(16, 32, 80).mean(axis=1)
    if mode in ("std", "both"):
        values[:16] = traces.std(axis=1)
    if mode in ("iqr", "both"):
        lower, upper = np.percentile(traces, (25, 75), axis=1, method="linear")
        values[16:] = upper - lower
    return values


def scaled_spread(scaler, features, mode):
    scaled = scaler.transform(features)
    # 缺失槽在标准化空间置零，表示不向对应投影提供任何输入。
    if mode == "std":
        scaled[..., 16:] = 0
    if mode == "iqr":
        scaled[..., :16] = 0
    return scaled
