# -*- coding: utf-8 -*-
"""
探针：为什么大部分图"不该动"？

要回答两件事：
  1. 这些图本身是不是真的没有反射（GT 与输入差多少）
  2. 我们用的 V̂ 在这些图上是不是"反射量"（若不是，减它必然伤图）

结果写入 结果/审计/why_no_touch.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def veil_estimate(I, k=15, pct=5.0):
    D = cv2.erode(I.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32)
    return np.maximum(D - np.percentile(D, pct), 0.0)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "why_no_touch.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    rows = []
    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        d = np.abs(I.astype(np.float32) - T.astype(np.float32)).mean()
        V = veil_estimate(I)
        rows.append({
            "f": f,
            "diff": float(d),              # 真实的反射强度（用 GT 才能知道）
            "V_mean": float(V.mean()),     # 我们估计出来的"面纱"
            "V_p95": float(np.percentile(V, 95)),
            "bright": float(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).mean()),
        })

    diff = np.array([r["diff"] for r in rows])
    Vm = np.array([r["V_mean"] for r in rows])
    Vp = np.array([r["V_p95"] for r in rows])
    br = np.array([r["bright"] for r in rows])

    P("=" * 78)
    P(f"val_300 全量 {len(rows)} 张：真实反射强度 vs 我们估的面纱")
    P("=" * 78)
    P(f"\n真实反射强度 mean|I-T|: 均值 {diff.mean():.2f}，中位 {np.median(diff):.2f}，"
      f"最小 {diff.min():.2f}，最大 {diff.max():.2f}")
    P(f"我们估的面纱 V̂ 均值 : 均值 {Vm.mean():.2f}，中位 {np.median(Vm):.2f}")

    P("\n真实反射强度分布：")
    for lo, hi in [(0, 1), (1, 3), (3, 5), (5, 8), (8, 12), (12, 99)]:
        m = (diff >= lo) & (diff < hi)
        if m.sum() == 0:
            continue
        P(f"  {lo:>2}~{hi:<3} 灰阶：{int(m.sum()):3d} 张   "
          f"占 {m.mean() * 100:5.1f}%   该组 V̂ 均值 {Vm[m].mean():6.2f}   "
          f"V̂/真实反射 = {Vm[m].mean() / max(diff[m].mean(), 1e-6):5.1f} 倍")

    P("\n按真实反射强度分三档对比：")
    for name, m in [("几乎无反射 (<1)", diff < 1),
                    ("弱反射 (1~5)", (diff >= 1) & (diff < 5)),
                    ("明显反射 (>=5)", diff >= 5)]:
        if m.sum() == 0:
            continue
        P(f"  {name:16s} {int(m.sum()):3d} 张 | 真实 {diff[m].mean():5.2f} | "
          f"V̂ {Vm[m].mean():6.2f} | V̂ 是真实反射的 {Vm[m].mean() / max(diff[m].mean(), 1e-6):5.1f} 倍 | "
          f"平均亮度 {br[m].mean():5.1f}")

    # 相关性：V̂ 能不能反映真实反射强度
    c = float(np.corrcoef(Vm, diff)[0, 1])
    P(f"\nV̂ 均值 与 真实反射强度 的相关系数 = {c:.3f}")
    P("（若接近 0 或为负，说明 V̂ 测量的根本不是反射，减它就是在赌）")

    # 如果按 V̂ 排序取前 N 张，命中强反射的比例
    P("\n按 V̂ 排序取前 N 张，其中真正有反射(>=5 灰阶)的比例：")
    order = np.argsort(-Vm)
    for n in [20, 50, 100, 150]:
        hit = diff[order[:n]] >= 5
        P(f"  取前 {n:3d} 张 → 命中 {int(hit.sum()):3d} 张 ({hit.mean() * 100:5.1f}%)")

    log.close()


if __name__ == "__main__":
    main()