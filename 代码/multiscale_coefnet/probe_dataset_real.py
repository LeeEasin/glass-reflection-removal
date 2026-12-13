# -*- coding: utf-8 -*-
"""
探针：核查 OpenRR-5k 是否"真实拍摄"，以及 GT 是怎么来的。

只做观测，不改任何数据。结论写进 结果/审计/dataset_real_check.txt

检查五件事：
1. 文件里的 EXIF：机型 / 软件字段（Photoshop、Meitu 之类会直接暴露 GT 生成方式）
2. JPEG 量化表：输入和 GT 若来自同一次拍摄，量化表应一致
3. 输入与 GT 的几何对齐：位移是不是 0
4. 差分 D = I - T 的空间结构：差异是"全图均匀"还是"集中在少数块"
5. 噪声水平：真实传感器噪声在 GT 里应该还在；如果 GT 明显更"干净"，说明被重新处理过
"""
import os
import sys
import json
import numpy as np
import cv2
from PIL import Image

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VAL_IN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VAL_GT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
TRAIN_IN = os.path.join(ROOT, "trian_5k", "blended")
TRAIN_GT = os.path.join(ROOT, "trian_5k", "transmission_layer")
OUT_DIR = r"D:\数字图像处理大作业\反射去除\结果\审计"


def imread_cn(path):
    """中文路径安全读图"""
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def read_exif(path):
    """把 EXIF 里跟'谁拍的、谁改的'相关的字段挑出来"""
    out = {}
    try:
        im = Image.open(path)
        ex = im.getexif()
        if ex:
            for tag, name in [(271, "Make"), (272, "Model"), (305, "Software"),
                              (306, "DateTime"), (274, "Orientation")]:
                if tag in ex:
                    out[name] = str(ex[tag])
    except Exception as e:
        out["_err"] = str(e)
    return out


def jpeg_qtables(path):
    """读 JPEG 的量化表，用来判断是不是同一次编码"""
    try:
        im = Image.open(path)
        q = getattr(im, "quantization", None)
        if not q:
            return {}
        # 只取第一张表的前 8 个数做指纹
        k = sorted(q.keys())[0]
        return {"tables": len(q), "q0_head": list(q[k])[:8]}
    except Exception as e:
        return {"_err": str(e)}


def shift_phase(a, b):
    """相位相关估位移（灰度），返回 (dx, dy)"""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((ga.shape[1], ga.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ga, gb, win)
    return dx, dy, resp


def noise_sigma(img):
    """用中值滤波残差的 MAD 估噪声水平（Immerkaer 思路的简化版）"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    res = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    mad = np.median(np.abs(res - np.median(res)))
    return float(mad / 0.6745)


def block_energy(diff, bs=64):
    """把差分切成块，看能量是否集中在少数块（局部编辑 = 集中）"""
    g = np.abs(diff).mean(axis=2)
    h, w = g.shape
    hs, ws = h // bs, w // bs
    e = g[:hs * bs, :ws * bs].reshape(hs, bs, ws, bs).mean(axis=(1, 3))
    tot = e.sum()
    if tot <= 1e-9:
        return 0.0, 0.0
    p = (e / tot).ravel()
    p = p[p > 0]
    # 归一化熵：1 表示差异均匀铺满全图，接近 0 表示集中在少数块
    ent = -np.sum(p * np.log(p)) / np.log(len(p))
    top5 = np.sort(e.ravel())[-max(1, len(e.ravel()) // 20):].sum() / tot
    return float(ent), float(top5)


def highpass(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 2.0)


def check_pair(ip, gp, tag):
    a, b = imread_cn(ip), imread_cn(gp)
    if a is None or b is None:
        return {"file": tag, "error": "读图失败"}
    if a.shape != b.shape:
        return {"file": tag, "error": f"尺寸不同 {a.shape} vs {b.shape}"}

    d = a.astype(np.float32) - b.astype(np.float32)
    ent, top5 = block_energy(d)
    dx, dy, resp = shift_phase(a, b)

    # 高通相关：若 GT 是在输入上局部编辑得来的，两者高频几乎一致
    ha, hb = highpass(a), highpass(b)
    hc = float(np.corrcoef(ha.ravel(), hb.ravel())[0, 1])

    # 只统计"差异很小"的像素（大概率是没被编辑的背景区）
    mask_bg = np.abs(d).max(axis=2) < 3
    bg_ratio = float(mask_bg.mean())
    bg_res = float(np.abs(d)[mask_bg].std()) if mask_bg.sum() > 1000 else float("nan")

    return {
        "file": tag,
        "shape": list(a.shape),
        "diff_mean_abs": round(float(np.abs(d).mean()), 2),
        "diff_max_abs": round(float(np.abs(d).max()), 1),
        "diff_std": round(float(d.std()), 2),
        "block_energy_norm_entropy": round(ent, 3),
        "top5pct_block_energy_share": round(top5, 3),
        "highpass_corr": round(hc, 4),
        "shift_dx": round(float(dx), 2),
        "shift_dy": round(float(dy), 2),
        "shift_resp": round(float(resp), 4),
        "noise_sigma_in": round(noise_sigma(a), 2),
        "noise_sigma_gt": round(noise_sigma(b), 2),
        "near_identical_pixel_ratio": round(bg_ratio, 3),
        "bg_diff_std": None if np.isnan(bg_res) else round(bg_res, 2),
        "in_bytes": os.path.getsize(ip),
        "gt_bytes": os.path.getsize(gp),
    }


def main():
    lines = []
    P = lines.append
    P("=" * 78)
    P("OpenRR-5k 图像真实性 / GT 来源核查")
    P("=" * 78)

    val_files = sorted(f for f in os.listdir(VAL_IN) if f.lower().endswith((".jpg", ".png")))
    P(f"\n[0] 验证集样本数：{len(val_files)}")

    # ---------- 1. EXIF ----------
    P("\n[1] EXIF 字段（前 6 张）")
    for f in val_files[:6]:
        e_in = read_exif(os.path.join(VAL_IN, f))
        e_gt = read_exif(os.path.join(VAL_GT, f))
        P(f"  {f}")
        P(f"    输入 EXIF = {e_in if e_in else '空'}")
        P(f"    GT   EXIF = {e_gt if e_gt else '空'}")

    # 全量统计 EXIF 非空比例 + 出现过的 Software 值
    sw_set, mk_set, n_has_exif = set(), set(), 0
    for f in val_files:
        for pth in (os.path.join(VAL_IN, f), os.path.join(VAL_GT, f)):
            e = read_exif(pth)
            if e and "_err" not in e:
                n_has_exif += 1
                if "Software" in e:
                    sw_set.add(e["Software"])
                if "Make" in e:
                    mk_set.add(e["Make"] + "|" + e.get("Model", ""))
    P(f"  300 对共 {len(val_files) * 2} 个文件，其中 {n_has_exif} 个带可读 EXIF")
    P(f"  出现过的 Software 值：{sorted(sw_set) if sw_set else '（无）'}")
    P(f"  出现过的相机机型：{sorted(mk_set) if mk_set else '（无）'}")

    # ---------- 2. JPEG 量化表 ----------
    P("\n[2] JPEG 量化表指纹（前 4 张，判断输入/GT 是否同一次编码）")
    for f in val_files[:4]:
        P(f"  {f}")
        P(f"    输入：{jpeg_qtables(os.path.join(VAL_IN, f))}")
        P(f"    GT  ：{jpeg_qtables(os.path.join(VAL_GT, f))}")

    # ---------- 3~5. 配对统计 ----------
    P("\n[3] 配对结构统计（验证集 30 张抽样）")
    rows = []
    for f in val_files[:30]:
        r = check_pair(os.path.join(VAL_IN, f), os.path.join(VAL_GT, f), f)
        rows.append(r)
        if "error" in r:
            P(f"  {f}: {r['error']}")
        else:
            P(f"  {f}: |D|={r['diff_mean_abs']:5.2f}  max={r['diff_max_abs']:5.1f}  "
              f"熵={r['block_energy_norm_entropy']:.3f}  top5%={r['top5pct_block_energy_share']:.3f}  "
              f"高频相关={r['highpass_corr']:.4f}  位移=({r['shift_dx']},{r['shift_dy']})  "
              f"噪声 in/gt={r['noise_sigma_in']:5.2f}/{r['noise_sigma_gt']:5.2f}  "
              f"近同像素占比={r['near_identical_pixel_ratio']:.3f}  体积比={r['gt_bytes'] / r['in_bytes']:.2f}")

    ok = [r for r in rows if "error" not in r]
    if ok:
        arr = lambda k: np.array([r[k] for r in ok], dtype=np.float64)
        P("\n[4] 抽样汇总（均值 ± 标准差）")
        for k in ["diff_mean_abs", "diff_std", "block_energy_norm_entropy",
                  "top5pct_block_energy_share", "highpass_corr",
                  "noise_sigma_in", "noise_sigma_gt", "near_identical_pixel_ratio"]:
            P(f"  {k:32s} = {arr(k).mean():8.4f} ± {arr(k).std():.4f}")
        P(f"  {'位移绝对值':32s} = dx {np.abs(arr('shift_dx')).mean():.3f}, dy {np.abs(arr('shift_dy')).mean():.3f}")
        P(f"  {'GT/输入 文件体积比':32s} = {np.array([r['gt_bytes'] / r['in_bytes'] for r in ok]).mean():.2f}")

    # ---------- 6. 训练集抽查（确认不是只有 val 这样） ----------
    P("\n[5] 训练集抽查 5 张")
    tfiles = sorted(f for f in os.listdir(TRAIN_IN) if f.lower().endswith((".jpg", ".png")))[:5]
    for f in tfiles:
        r = check_pair(os.path.join(TRAIN_IN, f), os.path.join(TRAIN_GT, f), f)
        if "error" in r:
            P(f"  {f}: {r['error']}")
        else:
            P(f"  {f}: |D|={r['diff_mean_abs']:5.2f}  熵={r['block_energy_norm_entropy']:.3f}  "
              f"高频相关={r['highpass_corr']:.4f}  位移=({r['shift_dx']},{r['shift_dy']})  "
              f"噪声 in/gt={r['noise_sigma_in']:5.2f}/{r['noise_sigma_gt']:5.2f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT_DIR, "dataset_real_check.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()