# -*- coding: utf-8 -*-
"""Li & Brown：hb=I（原版）vs hb=1（放宽上界）——验证约束是否是主因"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, VIN, VGT
from probe_librown import sept_rel_smo, psnr_ab, OUT


def main():
    log = open(os.path.join(OUT, "librown_hb.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith(".jpg"))
    tmp = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        tmp.append((psnr_ab(I[4:-4, 4:-4].astype(np.float64),
                            T[4:-4, 4:-4].astype(np.float64)), f))
    tmp.sort()
    pick = [f for _, f in tmp[::max(1, len(tmp) // 30)][:30]]

    res = {"in": [], "hbI": [], "hb1": []}
    for f in pick:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f)).astype(np.float64)
        Ic = np.clip(I.astype(np.float64) / 255.0, 0, 1)
        res["in"].append(psnr_ab(I[4:-4, 4:-4].astype(np.float64), T[4:-4, 4:-4]))
        for key, hb1 in (("hbI", False), ("hb1", True)):
            if hb1:
                # 把上界改为全 1（不限制 T<=I）
                import probe_librown as PL
                H, W, D = Ic.shape
                L1, _ = _sep_full(Ic, hb=np.ones((H, W, D)))
            else:
                L1, _ = sept_rel_smo(Ic, 50)
            O = np.clip(L1 * 255.0, 0, 255)
            res[key].append(psnr_ab(O[4:-4, 4:-4], T[4:-4, 4:-4]))

    P("30 张 val（λ=50，α=1.0）：")
    for k, nm in (("in", "输入"), ("hbI", "原版 hb=I"), ("hb1", "放宽 hb=1")):
        P(f"  {nm:10s}: {np.mean(res[k]):6.3f}")
    log.close()


def _sep_full(I, hb, lam=50.0, iters=3, thr=0.05):
    """同 sept_rel_smo，但允许自定义上界"""
    H, W, D = I.shape
    lb = np.zeros((H, W, D))
    f1 = np.array([[1.0, -1.0]])
    f2 = np.array([[1.0], [-1.0]])
    f3 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float64)
    from probe_librown import psf2otf, imfilter_circ
    otfFx, otfFy, otfL = psf2otf(f1, (H, W)), psf2otf(f2, (H, W)), psf2otf(f3, (H, W))
    N1 = (np.abs(otfL) ** 2)[..., None] * np.fft.fft2(I, axes=(0, 1))
    D1 = (np.abs(otfL) ** 2)[..., None]
    D2 = (np.abs(otfFx) ** 2 + np.abs(otfFy) ** 2)[..., None]
    L1 = I.copy()
    for it in range(iters):
        beta = 2 ** it / thr
        Den = lam * D1 + beta * D2
        gFx = -imfilter_circ(L1, f1)
        gFy = -imfilter_circ(L1, f2)
        t = (np.abs(gFx).sum(2) < 1.0 / beta)[..., None]
        gFx = np.where(t, 0.0, gFx)
        gFy = np.where(t, 0.0, gFy)
        Nx = np.concatenate([gFx[:, -1:, :] - gFx[:, :1, :], -np.diff(gFx, 1, axis=1)], 1)
        Ny = np.concatenate([gFy[-1:, :, :] - gFy[:1, :, :], -np.diff(gFy, 1, axis=0)], 0)
        F = (lam * N1 + beta * np.fft.fft2(Nx + Ny, axes=(0, 1))) / (Den + 1e-16)
        L1 = np.real(np.fft.ifft2(F, axes=(0, 1)))
        for c in range(D):
            Lt = L1[:, :, c].copy()
            for _ in range(500):
                dt = (Lt[Lt < lb[:, :, c]].sum() + Lt[Lt > hb[:, :, c]].sum()) * 2.0 / Lt.size
                Lt -= dt
                if abs(dt) < 1.0 / Lt.size:
                    break
            L1[:, :, c] = Lt
        L1 = np.clip(L1, lb, hb)
    return L1, I - L1


if __name__ == "__main__":
    main()
