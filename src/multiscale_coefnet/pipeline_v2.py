# 新版交付管线（v2）：暗通道去面纱 + CNN 剂量（可选）+ 亮度复原
# 为什么换：旧交付档在强反光图上 κ=0.99（几乎不改），肉眼当然看不出效果（探针45）
# 新流程：V̂ 由暗通道给形状 -> 剂量 α 由滑条或 CNN 给 -> 减掉 -> 亮度复原把"发黑"救回来
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
from route4_dcp import veil_estimate
from pixel_restore import restore_luma

DOSE_DEFAULT = 0.4      # 强档默认剂量（探针47：α=0.4、s=0.85 时强子集 +1.84dB）
LUMA_DEFAULT = 0.85     # 亮度复原强度


def restore_v2(I, dose=None, auto=False, luma=LUMA_DEFAULT):
    # dose: None=用 auto 决定；float=固定剂量；ndarray=逐像素剂量图
    V = veil_estimate(I, 15, 5.0, 8.0)
    if dose is None:
        if auto:
            from detector import detect_dose
            amap = np.full(V.shape, detect_dose(I), np.float32)
        else:
            amap = np.full(V.shape, DOSE_DEFAULT, np.float32)
    elif np.isscalar(dose):
        amap = np.full(V.shape, float(dose), np.float32)
    else:
        amap = np.clip(dose, 0, 1).astype(np.float32)
    T = np.clip(I.astype(np.float32) - (amap * V)[:, :, None], 0, 255).astype(np.uint8)
    if float(amap.mean()) > 1e-3 and luma > 0:
        T = restore_luma(T, I, luma)      # 像素复原：把被压暗的画面拉回来
    return {"restored": T, "V": V, "alpha": amap}
