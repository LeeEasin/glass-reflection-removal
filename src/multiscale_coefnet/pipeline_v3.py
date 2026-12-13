# 新版管线 v3：去雾式去面纱（He 2011 公式）+ 检测器门控 + 可选亮度对齐
# 为什么换成"除法"公式：I−αV̂ 只是减光，会把画面压灰；J=(I−A)/t+A 同时去掉加性光并恢复对比饱和度
# 门控：用 CNN 剂量决定"这张图要不要去面纱、去多少"（m=clip(dose/0.35,0,1)），m=0 时输出=输入，零损伤
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2

K = 21
OMEGA = 0.85
T0 = 0.45


def dark_channel(img, k=15):
    return cv2.erode(img.min(axis=2), np.ones((k, k), np.uint8))


def dehaze(I, k=K, omega=OMEGA, t0=T0, guide=60):
    Iu = I.astype(np.float32)
    D = dark_channel(Iu, k)
    n = max(1, int(0.001 * D.size))
    idx = np.argpartition(D.ravel(), -n)[-n:]
    A = np.array([Iu[:, :, c].ravel()[idx].mean() for c in range(3)], np.float32)
    A = np.clip(A, 1, 255)
    norm = np.clip(Iu / A[None, None, :], 0, 1)
    t = 1.0 - omega * dark_channel(norm, k)
    # eps 约定：8U 引导图按 0~255 原值算方差，He 论文的 eps 是 [0,1] 归一化单位，
    # 必须乘 255² 换算；否则 eps≈0 会在近均匀区把 t 病态放大（实测可到 -854~381）。
    t = cv2.ximgproc.guidedFilter(I.astype(np.uint8), t.astype(np.float32), guide,
                                  1e-3 * 255.0 * 255.0)
    t = np.clip(t, t0, 1.0)
    J = (Iu - A[None, None, :]) / t[:, :, None] + A[None, None, :]
    return np.clip(J, 0, 255).astype(np.uint8), t


def luma_offset(O, I, s=1.0):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    a[:, :, 0] = np.clip(a[:, :, 0] + (np.median(b[:, :, 0]) - np.median(a[:, :, 0])) * s, 0, 255)
    return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_LAB2BGR)


def restore_v3(I, m=None, auto=True, offset=0.0):
    # m: 0~1 的手动强度；None 时用"去面纱开关"（CNN 二分类）决定开/关
    # offset: 亮度对齐强度（0=不做）
    if m is None:
        if auto:
            p, tau = gate_prob(I)
            m = 1.0 if p > tau else 0.0
        else:
            m = 1.0
    if m <= 1e-3:
        return {"restored": I.copy(), "t": np.ones(I.shape[:2], np.float32), "m": 0.0}
    J, t = dehaze(I)
    if offset > 0:
        J = luma_offset(J, I, offset)
    O = (I.astype(np.float32) * (1 - m) + J.astype(np.float32) * m)
    return {"restored": np.clip(O, 0, 255).astype(np.uint8), "t": t, "m": float(m)}


# ---------------- 去面纱开关（CNN 二分类，见 stage5e_gate_train.py） ----------------
_gate = None
_W = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\gate_last.pth"
S = 160


def gate_prob(I):
    # 返回 (概率, 阈值)；概率 > 阈值 才动手
    global _gate
    import torch
    from stage5d_dose_train import DoseNet
    if _gate is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(_W, map_location=dev, weights_only=True)
        net = DoseNet().to(dev)
        net.load_state_dict(ck["sd"])
        net.eval()
        _gate = (net, dev, float(ck["tau"]))
    net, dev, tau = _gate
    h, w = I.shape[:2]
    sc = S / min(h, w)                      # 和训练一致：短边缩到 160 再中心裁剪
    J = cv2.resize(I, (max(S, int(round(w * sc))), max(S, int(round(h * sc)))))
    y0 = (J.shape[0] - S) // 2
    x0 = (J.shape[1] - S) // 2
    J = J[y0:y0 + S, x0:x0 + S]
    x = cv2.cvtColor(J, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    with torch.no_grad():
        p = float(net(torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)))
    return p, tau
