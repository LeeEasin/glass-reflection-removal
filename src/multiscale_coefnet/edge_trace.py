# -*- coding: utf-8 -*-
"""真实边缘追踪原型（调参用，不参与打包）

和 base_final 的区别：不再把"矩形四条边"当灯带，只把行投影峰值当作**搜索起点**，
然后沿真实边缘逐列跟踪，得到一条跟着棱线起伏、被遮挡就断开的分段折线。

  1. 行投影找最强水平线 y0（同上一版）
  2. 在 y0 这一行找强度最大的列，作为跟踪起点
  3. 从起点向左右逐列走，每列只在 y±2 内找 |∂I/∂y| 最大处；
     强度低于阈值就停 → 自然断开，不硬连
  4. 只用追踪出来的折线画霓虹

输出 edge_trace/{name}_trace.png : 原图 | 搜索带 | 追踪出的分段 | 霓虹预览
用法:
    python edge_trace.py
"""
import os
import numpy as np
import cv2

SRC_DIR = r"D:\数字图像处理大作业\反射去除\风格转换样例"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edge_trace")
MAX_SIDE = 760
FONT = cv2.FONT_HERSHEY_SIMPLEX


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(os.path.splitext(p)[1], img)
    if not ok:
        raise IOError(p)
    buf.tofile(p)


def tag(img, text, color=(0, 255, 255)):
    img = img.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    tw = cv2.getTextSize(text, FONT, 0.6, 1)[0][0]
    cv2.rectangle(img, (0, 0), (tw + 14, 30), (20, 20, 20), -1)
    cv2.putText(img, text, (7, 21), FONT, 0.6, color, 1, cv2.LINE_AA)
    return img


def grid(imgs, cols):
    rows = []
    for i in range(0, len(imgs), cols):
        row = list(imgs[i:i + cols])
        while len(row) < cols:
            row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def screen(base, add):
    return 1.0 - (1.0 - np.clip(base, 0, 1)) * (1.0 - np.clip(add, 0, 1))


def gradient_y(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    return np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)), gray


def find_lines(agy, h, w, top_n=2):
    """行投影找最强的若干条水平边（台基顶面前缘、底缘这种真实棱线）"""
    x0, x1 = int(w * 0.15), int(w * 0.85)
    prof = agy[:, x0:x1].mean(axis=1)
    prof = np.convolve(prof, np.ones(5) / 5.0, mode="same")
    roi = prof.copy()
    roi[:int(h * 0.12)] = 0
    roi[int(h * 0.96):] = 0

    pmax = roi.max() + 1e-6
    peaks = []
    for i in np.argsort(roi)[::-1]:
        if roi[i] < pmax * 0.22:
            break
        if all(abs(int(i) - p) > h * 0.035 for p in peaks):
            peaks.append(int(i))
        if len(peaks) >= 6:
            break

    def cov(y):
        band = agy[max(0, y - 2):y + 3, :].max(axis=0)
        th = max(roi[y] * 1.2, agy.mean())
        return float((band > th).sum()) / w

    scored = sorted(((y, roi[y], cov(y)) for y in peaks),
                    key=lambda z: z[1] * z[2], reverse=True)
    return [(int(y), float(s), float(c)) for y, s, c in scored[:top_n]]


def trace(agy, y0, win=5, thr_frac=0.42, min_len=30):
    """逐列在 y0±win 内取 |∂I/∂y| 峰值，再按强度过滤 + 连续性分段。"""
    h, w = agy.shape
    lo, hi = max(0, y0 - win), min(h, y0 + win + 1)
    ys = np.zeros(w, np.float32)
    vs = np.zeros(w, np.float32)
    for x in range(w):
        col = agy[lo:hi, x]
        i = int(np.argmax(col))
        ys[x] = lo + i
        vs[x] = col[i]

    row = agy[max(0, y0 - 2):y0 + 3, :].max(axis=0)
    thr = float(np.median(row)) * thr_frac
    ys_s = cv2.medianBlur(ys.reshape(-1, 1), 5).ravel().astype(np.float32)

    valid = vs > thr
    segs, cur = [], []
    for x in range(w):
        if valid[x] and (not cur or (abs(ys_s[x] - cur[-1][1]) <= 3 and x - cur[-1][0] == 1)):
            cur.append((x, int(ys_s[x])))
        else:
            if len(cur) >= min_len:
                segs.append(cur)
            cur = [(x, int(ys_s[x]))] if valid[x] else []
    if len(cur) >= min_len:
        segs.append(cur)
    return segs, thr


def base_surface_mask(img, y_lo, y_hi, tex_frac=0.78, lum_pct=0):
    """两条棱线之间那一层是不是"平滑的石材表面"（台基），用来裁掉地砖/灌木。
    注意：只留纹理判据，不去卡亮度（台基左侧常被石头投影压暗，卡亮度会把半截台基切掉）。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gb = cv2.GaussianBlur(gray, (5, 5), 1.2)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
    tex = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 6.0)

    a = max(0, y_lo + 5)
    b = min(h, y_hi - 4)
    if b - a < 6:
        return np.ones(w, bool)
    strip = tex[a:b, :].mean(axis=0)
    ok = strip < np.percentile(strip, tex_frac * 100)
    if lum_pct > 0:
        lum = gray[a:b, :].mean(axis=0)
        ok &= lum > np.percentile(lum, lum_pct)
    ok = cv2.morphologyEx(ok.astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE,
                          np.ones((1, max(5, int(w * 0.06))), np.uint8)).ravel().astype(bool)
    return ok


def clip_segments(segs, ok, min_len=40):
    """只保留落在"台基表面"列上的连续段"""
    out = []
    for s in segs:
        cur = []
        for x, y in s:
            if ok[x]:
                cur.append((x, y))
            else:
                if len(cur) >= min_len:
                    out.append(cur)
                cur = []
        if len(cur) >= min_len:
            out.append(cur)
    return out


def keep_main_cluster(segs, w, margin_frac=0.06, min_frac=0.10):
    """同一批段里只留和最长段同一水平簇的那些，去掉远处地砖/灌木上的零碎线。"""
    if not segs:
        return []
    segs = sorted(segs, key=len, reverse=True)
    longest = segs[0]
    lo, hi = longest[0][0], longest[-1][0]
    margin = w * margin_frac
    kept = []
    for s in segs:
        a, b = s[0][0], s[-1][0]
        # 与最长段（外扩 margin）有交叠才保留
        if b < lo - margin or a > hi + margin:
            continue
        if len(s) < w * min_frac and not (a <= hi and b >= lo):
            continue
        kept.append(s)
    return sorted(kept, key=lambda z: z[0][0])


def find_arch(img, verbose=True):
    """找桥拱这类"拱形洞口"：暗、紧凑、接近正方/竖长，且不贴画面边缘。
    返回 (cx, cy, rx, ry) 或 None。灯带沿这个椭圆的上半圈走。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gb = cv2.GaussianBlur(gray, (7, 7), 1.5)
    med = float(np.median(gb))

    dark = (gb < med * 0.62).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k, iterations=2)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)

    n, cc, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    best = None
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        if not (w * 0.05 <= cw <= w * 0.32):
            continue
        if not (h * 0.06 <= ch <= h * 0.45):
            continue
        ar = cw / float(ch)
        if not (0.45 <= ar <= 1.9):
            continue
        fill = area / float(max(cw * ch, 1))
        if fill < 0.42:
            continue
        cx, cy = x + cw // 2, y + ch // 2
        # 只看画面中段（排除左侧梯田挡墙、右侧灌木这类贴边暗块）
        if cx < w * 0.22 or cx > w * 0.78:
            continue
        if cy < h * 0.18 or cy > h * 0.82:
            continue
        score = area * fill
        if best is None or score > best[0]:
            best = (score, x, y, cw, ch, fill)
    if best is None:
        if verbose:
            print("  未找到拱形洞口")
        return None

    _, x, y, cw, ch, fill = best
    cx, cy = x + cw // 2, y + ch // 2
    rx, ry = int(cw * 0.56), int(ch * 0.56)
    kind = "hole" if cy < h * 0.45 and 0.60 <= cw / float(ch) <= 1.65 else "arch"
    if verbose:
        print(f"  洞口 bbox=({x},{y},{cw},{ch}) 填充率 {fill:.2f} "
              f"→ {kind}, r=({rx},{ry})")
    return cx, cy, rx, ry, kind


def shape_points(cx, cy, rx, ry, kind, n=72):
    """hole → 整圈椭圆环；arch → 只要上半圈"""
    if kind == "hole":
        ang = np.linspace(0, 2 * np.pi, n)
    else:
        ang = np.linspace(np.pi, 2 * np.pi, n)
    return [(int(cx + rx * np.cos(t)), int(cy + ry * np.sin(t))) for t in ang]


def neon_preview(img, segs):
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    L = np.clip(L * 0.62, 0, 255)
    A = np.where(A > 0, A * 0.2, A) + 2
    B = np.where(B > 0, B * 0.3, B) - 20
    out = cv2.cvtColor(np.dstack([L, np.clip(A + 128, 0, 255), np.clip(B + 128, 0, 255)]).astype(np.uint8),
                       cv2.COLOR_LAB2BGR).astype(np.float32) / 255.0

    cyan = np.array([1.0, 1.0, 0.0], np.float32)
    magenta = np.array([1.0, 0.0, 1.0], np.float32)
    white = np.array([1.0, 1.0, 1.0], np.float32)
    th = max(3, int(round(min(h, w) * 0.007)))

    for k, seg in enumerate(segs):
        c = np.zeros((h, w), np.uint8)
        cv2.polylines(c, [np.array(seg, np.int32)], False, 255, th, cv2.LINE_AA)
        e = cv2.GaussianBlur(c, (0, 0), max(1.0, th * 0.3)).astype(np.float32) / 255.0
        col = cyan if k % 2 == 0 else magenta
        for sigma, gain in ((70, 0.55), (28, 0.9), (9, 1.25), (3.5, 1.35)):
            out = screen(out, np.clip(cv2.GaussianBlur(e, (0, 0), sigma) * gain, 0, 1)[..., None]
                         * col[None, None, :])
        core = cv2.GaussianBlur(e, (0, 0), 1.5)
        out = screen(out, np.clip(core * 1.6 - 0.45, 0, 1)[..., None] * white[None, None, :])
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def probe(name, path):
    img = imread_cn(path)
    if img is None:
        print(f"[跳过] {path}")
        return
    h0, w0 = img.shape[:2]
    sc = min(1.0, MAX_SIDE / float(max(h0, w0)))
    img = cv2.resize(img, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    print(f"\n===== {name} {w}x{h} =====")

    agy, gray = gradient_y(img)
    lines = find_lines(agy, h, w, top_n=1)
    if not lines:
        print("  未找到结构线")
        return

    # 两条结构线必须"上下成对"才算同一层的上下棱（台基顶缘+底缘）。
    # 隔了大半个画面的是水面反光、远景天际线之类，丢掉。
    if len(lines) > 1 and abs(lines[1][0] - lines[0][0]) > h * 0.30:
        print(f"  丢弃第2条线 y={lines[1][0]}（离第1条太远，不是同一层结构）")
        lines = lines[:1]

    for y0, s, c in lines:
        print(f"  结构线 y={y0} 强度 {s:.1f} 覆盖率 {c*100:.0f}%")

    y_top = lines[0][0]
    y_bot = min(h - 1, y_top + int(h * 0.14))   # 只用来框出"台基这一层"，本身不画灯

    # 两条棱线之间是不是台基那种平滑石材面
    ok = base_surface_mask(img, y_top, y_bot)
    print(f"  台基表面列 {ok.sum()}/{w}")

    all_segs, colors_idx = [], []
    for k, (y0, s, c) in enumerate(lines):
        segs, thr = trace(agy, y0)
        segs = clip_segments(segs, ok)
        segs = keep_main_cluster(segs, w)
        total = sum(len(x) for x in segs)
        print(f"  y={y0} 跟踪阈值 {thr:.1f} → 裁剪后 {len(segs)} 段, {total} 列")
        for i, sg in enumerate(segs):
            xs = [p[0] for p in sg]
            ys = [p[1] for p in sg]
            print(f"    段{i}: x={min(xs)}..{max(xs)}  y={min(ys)}..{max(ys)} 长{len(sg)}列")
            all_segs.append(sg)

    # 拱形洞口（桥拱）：用上半圈弧线补一条
    arc = find_arch(img)
    if arc is not None:
        cx, cy, rx, ry, kind = arc
        pts = shape_points(cx, cy, rx, ry, kind)
        all_segs.append(pts)
        print(f"  {kind} 环 x={cx-rx}..{cx+rx}  y={cy-ry}..{cy+ry}")

    agy_v = np.clip(agy / (agy.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
    agy_c = cv2.applyColorMap(agy_v, cv2.COLORMAP_INFERNO)
    band_vis = agy_c.copy()
    for y0, _, _ in lines:
        cv2.line(band_vis, (0, y0), (w - 1, y0), (0, 255, 0), 1)
        cv2.putText(band_vis, f"y={y0}", (8, max(16, y0 - 6)),
                    FONT, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

    trace_vis = img.copy()
    cols = [(255, 255, 0), (255, 0, 255), (0, 255, 0), (0, 165, 255)]
    for i, sg in enumerate(all_segs):
        cv2.polylines(trace_vis, [np.array(sg, np.int32)], False,
                      cols[i % len(cols)], 3, cv2.LINE_AA)
        cv2.circle(trace_vis, tuple(sg[0]), 4, (0, 0, 255), -1)
        cv2.circle(trace_vis, tuple(sg[-1]), 4, (0, 0, 255), -1)
    cv2.putText(trace_vis, f"{len(all_segs)} segments", (8, h - 12),
                FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    prev = neon_preview(img, all_segs)
    imwrite_cn(os.path.join(OUT_DIR, f"{name}_trace.png"),
               grid([tag(img, "ORIGINAL"),
                     tag(band_vis, f"STRUCTURE LINES ({len(lines)})"),
                     tag(trace_vis, f"TRACED SEGMENTS ({len(all_segs)})"),
                     tag(prev, "NEON ON TRACED EDGE")], 2))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, p in [("stone", os.path.join(SRC_DIR, "石头", "原图.jpg")),
                    ("bridge", os.path.join(SRC_DIR, "桥", "桥.jpg"))]:
        if os.path.exists(p):
            probe(name, p)
        else:
            print(f"[跳过] 不存在 {p}")
    print(f"\n输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
