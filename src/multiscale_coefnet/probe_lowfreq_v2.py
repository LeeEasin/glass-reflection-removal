# -*- coding: utf-8 -*-
"""
方案 P7 修正版：解决归一化卷积在反射区内部数值退化的问题

第一版结果 -7~-10 dB，怀疑是 low_ref = blur(I·w)/blur(w) 在反射区中心
（w≈0）时分母趋零导致数值爆炸。本版改两种稳健实现：

  Q1 inpaint 填充低频：先用 cv2.inpaint 把反射区的低频用边界扩散补上，再替换
  Q2 归一化卷积 + 偏差限幅（±20 灰阶）
  Q3 泊松融合：保留 O 的梯度，边界取 inpaint 结果，保证无缝过渡
  Q4 Q3 但只在反射区

同时输出诊断：low_ref 的取值范围，确认是否爆炸。

结论写入 结果/审计/lowfreq_v2.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4
SIGMAS = [40, 80, 120]


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def infer_R(net, I):
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    return R


def get_mask(R, thr=1.5):
    m = (R > thr).astype(np.uint8) * 255
    return m


def q1_inpaint_lowfreq(O, R, sigma):
    """用 inpaint 补低频，再替换"""
    Of = O.astype(np.float32)
    mask = get_mask(R)
    low = np.stack([cv2.GaussianBlur(Of[:, :, c], (0, 0), sigma) for c in range(3)], axis=2)
    low_f = low.copy()
    for c in range(3):
        ch = low[:, :, c].astype(np.uint8)
        low_f[:, :, c] = cv2.inpaint(ch, mask, 25, cv2.INPAINT_TELEA).astype(np.float32)
    ms = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 4)[:, :, None]
    out = Of - ms * (low - low_f)
    return np.clip(out, 0, 255), low, low_f


def q2_normconv_clip(O, R, sigma, clip=20.0):
    """归一化卷积 + 偏差限幅"""
    Of = O.astype(np.float32)
    mask = (R > 1.5).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 4)
    w_out = 1.0 - mask
    low = np.stack([cv2.GaussianBlur(Of[:, :, c], (0, 0), sigma) for c in range(3)], axis=2)
    num = np.stack([cv2.GaussianBlur(Of[:, :, c] * w_out, (0, 0), sigma) for c in range(3)], axis=2)
    den = np.maximum(cv2.GaussianBlur(w_out, (0, 0), sigma), 1e-3)[:, :, None]
    low_ref = num / den
    low_ref = np.clip(low_ref, low - clip, low + clip)     # 限幅，防爆炸
    out = Of - mask[:, :, None] * (low - low_ref)
    return np.clip(out, 0, 255), low, low_ref


def q3_seamless(O, R):
    """泊松融合：保留 O 的梯度，边界取 inpaint 结果"""
    mask = get_mask(R)
    if mask.sum() == 0:
        return np.clip(O, 0, 255)
    Ou = np.clip(O, 0, 255).astype(np.uint8)
    ref = cv2.inpaint(Ou, mask, 25, cv2.INPAINT_TELEA)
    h, w = Ou.shape[:2]
    try:
        out = cv2.seamlessClone(Ou, ref, mask, (w // 2, h // 2), cv2.NORMAL_CLONE)
    except Exception:
        out = Ou
    return out.astype(np.float32)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "lowfreq_v2.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("P7 修正版：三种稳健的低频替换实现")
    P("=" * 80)

    # 训练集选参
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(808)
    pick = rng.choice(len(tf), size=50, replace=False)

    tr = {}
    diag = []
    for i in pick:
        f = tf[i]
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        s = 512
        if h < s or w < s:
            continue
        y0, x0 = np.random.randint(0, h - s + 1), np.random.randint(0, w - s + 1)
        I = I[y0:y0 + s, x0:x0 + s]
        T = T[y0:y0 + s, x0:x0 + s]
        R = infer_R(net, I)
        O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
        p0 = psnr(O.astype(np.uint8), T)

        for sg in SIGMAS:
            out1, low1, lowf1 = q1_inpaint_lowfreq(O, R, sg)
            tr.setdefault(("Q1", sg), []).append(psnr(out1.astype(np.uint8), T) - p0)
            out2, low2, ref2 = q2_normconv_clip(O, R, sg)
            tr.setdefault(("Q2", sg), []).append(psnr(out2.astype(np.uint8), T) - p0)
            if sg == SIGMAS[0]:
                m = R > 1.5
                if m.sum() > 0:
                    diag.append((float(low1[m].mean()), float(lowf1[m].mean()),
                                 float(ref2[m].mean()), float(low2[m].mean()), float(m.mean())))

        out3 = q3_seamless(O, R)
        tr.setdefault(("Q3", 0), []).append(psnr(out3.astype(np.uint8), T) - p0)

    P(f"\n【诊断】反射区内低频的取值（{len(diag)} 张）")
    d = np.array(diag)
    P(f"  O 自身低频 mean        : {d[:, 0].mean():.2f}")
    P(f"  Q1 inpaint 填补后低频  : {d[:, 1].mean():.2f}")
    P(f"  Q2 归一化卷积(限幅)    : {d[:, 2].mean():.2f}")
    P(f"  → 若 Q2 与 O 自身差很远，说明分母退化仍在发生")

    P("\n训练集增益：")
    best, best_g = None, -9e9
    for kk, v in sorted(tr.items()):
        g = float(np.mean(v))
        P(f"  {kk[0]} sigma={kk[1]:3d}: {g:+.4f} dB")
        if g > best_g:
            best_g, best = g, kk
    P(f"  → 最好的是 {best}，{best_g:+.4f} dB")

    # val
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l = [], []
    res = {}
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            R = infer_R(net, I)
            O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            v3_l.append(psnr(O[CROP:-CROP, CROP:-CROP], Tc))
            for sg in SIGMAS:
                o1, _, _ = q1_inpaint_lowfreq(O, R, sg)
                res.setdefault(("Q1", sg), []).append(psnr(o1[CROP:-CROP, CROP:-CROP], Tc))
                o2, _, _ = q2_normconv_clip(O, R, sg)
                res.setdefault(("Q2", sg), []).append(psnr(o2[CROP:-CROP, CROP:-CROP], Tc))
            o3 = q3_seamless(O, R)
            res.setdefault(("Q3", 0), []).append(psnr(o3[CROP:-CROP, CROP:-CROP], Tc))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3a = np.array(v3_l)
    strong = base < 24
    P(f"\n{'=' * 74}")
    P(f"{'方案':28s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 74)
    P(f"{'输入基线':28s} {base.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
    P(f"{'v3 原样':28s} {v3a.mean():9.3f} {(v3a - base).mean():+9.3f} "
      f"{(v3a - base)[strong].mean():+9.3f} {int(((v3a - base) < -0.1).sum()):6d}")
    for kk in sorted(res.keys()):
        a = np.array(res[kk])
        d = a - base
        P(f"{kk[0] + ' sigma=' + str(kk[1]):28s} {a.mean():9.3f} {d.mean():+9.3f} "
          f"{d[strong].mean():+9.3f} {int((d < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()