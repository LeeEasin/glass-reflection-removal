# 路线4：暗通道加性光分解（Dark-Channel additive-light decomposition）
# 文献依据：He et al. 暗通道先验（TPAMI 2011）把"雾/眩光"看成加性空气光；
#           2023 年 IEEE 的 "Single Image Reflection Removal Based on Dark Channel Sparsity Prior"
#           直接把 l0 暗通道稀疏当作反射先验。
# 本路线思想：
#   玻璃反射在物理上是"加性光" I = T + V，V>=0 且平滑、近似消色差（探针40 实测 V 的三通道差 << 均值）。
#   自然图像有一个统计事实：每个局部窗口里"最暗通道"通常接近 0（暗通道先验）。
#   所以 I 的暗通道比它"本该有的值"高出来的部分，就是加性反射光 V。
# 与路线1/2/3 的区别：那三条都在"梯度/边缘"域做文章，本路线在"颜色/绝对亮度"域，
#   理论上正好补上路线1 的低频死穴（面纱）。
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
from tools import read_img, calc_psnr, save_img


def dark_channel(img, k=15):
    # 暗通道：先取三通道最小，再做 k×k 局部最小（腐蚀）
    m = img.min(axis=2)
    return cv2.erode(m, np.ones((k, k), np.uint8)).astype(np.float32)


def veil_estimate(I, k=15, pct=5.0, sigma=0.0):
    # 估计加性反射层 V̂：暗通道 - 全图低分位基线（基线≈该图透射层本该有的暗通道水平）
    D = dark_channel(I, k)
    base = np.percentile(D, pct)
    V = np.maximum(D - base, 0.0)
    if sigma > 0:
        V = cv2.GaussianBlur(V, (0, 0), sigma)   # 反射是平滑的，抹掉暗通道的块状纹理
    return V


def choose_alpha(I, V, clip_frac=0.02, hi=1.5, step=0.05):
    # 传统剂量规则（不需要真值）：把 α 加大到"开始出现负亮度"为止
    # 物理含义：能从图上减掉的光，最多就是让最暗处刚好到 0 那么多
    If = I.astype(np.float32)
    best = 0.0
    for al in np.arange(0.0, hi + 1e-6, step):
        T = If - al * V[:, :, None]
        frac = float((T < -1.0).any(axis=2).mean())
        if frac <= clip_frac:
            best = al
        else:
            break
    return float(best)


def dcp_remove(I, k=15, pct=5.0, sigma=0.0, clip_frac=0.02):
    V = veil_estimate(I, k, pct, sigma)
    al = choose_alpha(I, V, clip_frac)
    T = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255)
    return T.astype(np.uint8), V, al


# ---------- 路线4 的"剂量"部分：极小回归网络（详见 stage4_alpha_train.py） ----------
_WDIR = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights"
_alpha_net = None


def global_features(I, V):
    # 9 个只用输入图就能算的全局统计量，和 stage4_alpha_data.py 里保持一致
    If = I.astype(np.float32)
    gray = If.mean(axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    hsv = cv2.cvtColor(I, cv2.COLOR_BGR2HSV).astype(np.float32)
    return np.array([V.mean(), V.std(), np.percentile(V, 90),
                     gray.mean(), gray.std(), np.mean(np.abs(gx) + np.abs(gy)),
                     hsv[:, :, 1].mean() / 255.0, hsv[:, :, 2].mean() / 255.0,
                     V.mean() / (gray.mean() + 1e-6)], dtype=np.float32)


def predict_alpha(I, V):
    # 载入小网络，输出剂量 α
    global _alpha_net
    import torch
    if _alpha_net is None:
        from stage4_alpha_train import AlphaNet
        ck = torch.load(os.path.join(_WDIR, "alpha_last.pth"), map_location="cpu", weights_only=True)
        net = AlphaNet()
        net.load_state_dict(ck["sd"])
        net.eval()
        _alpha_net = (net, np.asarray(ck["mu"].numpy(), dtype=np.float32),
                      np.asarray(ck["sd_feat"].numpy(), dtype=np.float32),
                      float(ck["scale"].numpy()[0]))
    net, mu, sd, scale = _alpha_net
    f = (global_features(I, V) - mu) / sd
    import torch as _t
    with _t.no_grad():
        a = float(net(_t.from_numpy(f[None].astype(np.float32))))
    a = a * scale                    # 方差匹配校准（见 stage4_alpha_train.py）
    a = max(0.0, min(1.0, a))
    if a < 0.04:                     # 死区：预测很小就当作"无需去面纱"，保证弱反光图零损伤
        a = 0.0
    return a


def dcp_remove_learned(I, k=15, pct=5.0, sigma=8.0):
    # 形状来自暗通道（物理），剂量来自小网络（学习）
    V = veil_estimate(I, k, pct, sigma)
    al = predict_alpha(I, V)
    T = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255)
    return T.astype(np.uint8), V, al


if __name__ == "__main__":
    BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
    GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
    LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\route4_scan.txt"
    logf = open(LOG, "w", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    names = sorted(os.listdir(BL))
    en = []
    for nm in names:
        I = read_img(os.path.join(BL, nm)).astype(np.float32)
        T = read_img(os.path.join(GT, nm)).astype(np.float32)
        en.append((np.abs(I - T).mean(), nm))
    en.sort(reverse=True)
    cases = [("强", nm) for _, nm in en[:6]] + [("弱", nm) for nm in names[:6]]

    # 扫描三件事：暗通道核 k、基线分位 pct、是否平滑 sigma；剂量用 clip_frac=0.02 的规则
    cfgs = []
    for k in (9, 15, 25):
        for pct in (2.0, 5.0, 10.0):
            for sg in (0.0, 8.0):
                cfgs.append((k, pct, sg))
    log("配置(k,pct,sigma)  强6平均  弱6平均  12图平均   | 逐图α(强6)")
    overall = []
    for (k, pct, sg) in cfgs:
        ps_s, ps_w, als = [], [], []
        for tag, nm in cases:
            I = read_img(os.path.join(BL, nm))
            T = read_img(os.path.join(GT, nm))
            R, V, al = dcp_remove(I, k, pct, sg, 0.02)
            p = calc_psnr(R, T)
            (ps_s if tag == "强" else ps_w).append(p)
            if tag == "强":
                als.append(al)
        m = np.mean(ps_s + ps_w)
        # 参考：输入基线
        overall.append((m, k, pct, sg, np.mean(ps_s), np.mean(ps_w)))
        log("k=%2d pct=%4.1f sg=%4.1f    %.2f    %.2f     %.2f      %s"
            % (k, pct, sg, np.mean(ps_s), np.mean(ps_w), m,
               " ".join("%.2f" % a for a in als)))
    overall.sort(reverse=True)
    log("")
    log("最优配置: %s" % str(overall[0]))
    # 输入基线
    ps_in_s, ps_in_w = [], []
    for tag, nm in cases:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        (ps_in_s if tag == "强" else ps_in_w).append(calc_psnr(I, T))
    log("输入基线: 强=%.2f 弱=%.2f 12图=%.2f"
        % (np.mean(ps_in_s), np.mean(ps_in_w), np.mean(ps_in_s + ps_in_w)))
    logf.close()
