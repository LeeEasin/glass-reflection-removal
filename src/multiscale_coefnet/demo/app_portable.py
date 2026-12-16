# -*- coding: utf-8 -*-
"""
免安装版 Demo：ONNX 推理 + customtkinter 界面（不依赖 PyTorch / Gradio / 浏览器）

用法：
    python app_portable.py                     # 打开窗口
    python app_portable.py --selftest 图.jpg   # 无界面自检（打包后也用它验证）

功能：打开图片 → 调节去反射强度 → 去反射 → 可切换 4 种风格 → 保存结果。
"""
# ============================================================================
# app_portable.py — “玻璃反射去除与风格转换”免安装桌面 Demo
# 技术栈：customtkinter（Tk 界面）+ onnxruntime（推理）+ OpenCV/NumPy（图像与风格）。
# 整体结构（自上而下）：
#   1. 全局配置与配色（浅色主题色板）          2. 四种风格算子（只依赖 cv2/numpy）
#   3. Remover：ONNX 会话与去反射推理         4. run_gui：界面、交互、后台线程、摄像头实时
#   5. run_selftest：无界面自检（打包后验证）   6. __main__：命令行入口
# 运行方式：
#   python app_portable.py                     打开窗口
#   python app_portable.py --selftest 图.jpg   无界面推理自检
# 打包：见同目录 ReflectionRemover.spec（Windows）/ build_macos.sh + mac spec。
# 约定：模型 model_v5c.onnx 与启动海报 splash.jpg 必须与脚本（打包后为
#   sys._MEIPASS）同目录；模型输入为三通道图 + 6 个尺度高斯基，输出反射层系数。
# ============================================================================
import os
import sys
import time
import argparse
import threading
import ctypes

# numpy/cv2 体积大、导入慢（约 0.9s），推迟到启动海报显示之后再加载，
# 让双击后能尽快看到画面。函数里仍以全局名 np / cv2 使用。
np = None
cv2 = None


# 延迟导入 numpy 与 cv2：导入较慢（约 0.9s），放到启动海报显示后再执行；其他函数直接用全局名 np / cv2。
def load_deps():
    global np, cv2
    if np is None or cv2 is None:
        import numpy
        import cv2 as _cv2
        np, cv2 = numpy, _cv2

SIGMAS = (2, 4, 8, 16, 32, 64)
MODEL_NAME = "model_v5c.onnx"
STRENGTH_REF = 0.7      # 默认档：对应模型完整输出（强度 1.0 约为它的 1.4 倍）

# ---------- 配色（浅色主题） ----------
BG = "#EEF1F5"        # 窗口底
WHITE = "#FFFFFF"     # 卡片/栏
INSET = "#F3F5F8"     # 图片区
BORDER = "#E5E7EB"
PRIMARY = "#2563EB"
PRIMARY_HOVER = "#1D4ED8"
PRIMARY_DOWN = "#1E40AF"
TEXT = "#111827"
TEXT_MID = "#4B5563"
TEXT_WEAK = "#9CA3AF"
SECONDARY_BORDER = "#D5DBE3"


# 资源根目录：打包后（sys.frozen）取 PyInstaller 临时解压目录 sys._MEIPASS，源码运行取脚本所在目录。
def base_dir():
    """打包后资源在 sys._MEIPASS，源码运行时在脚本目录"""
    if getattr(sys, "frozen", False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


MODEL = os.path.join(base_dir(), MODEL_NAME)

SPLASH_EXTS = ("png", "jpg", "jpeg", "webp", "bmp")


# 启动海报路径：在 base_dir 下按 png/jpg/jpeg/webp/bmp 顺序找 splash.*，找不到返回 None（不显示闪屏直接进主界面）。
def splash_image_path():
    """启动海报：程序目录下的 splash.png / splash.jpg 等，找不到就不显示闪屏"""
    for ext in SPLASH_EXTS:
        p = os.path.join(base_dir(), "splash." + ext)
        if os.path.exists(p):
            return p
    return None


# ---------------- 风格算子（只依赖 cv2/numpy，和 stage4_fengge 一致） ----------------
# 简化 XDoG 线稿：|G_σ - G_{kσ}| 为带通响应（平坦区≈0），dead 以下不画线，sharp 控制锐度；返回 0~1 图（1=无线，0=实线）。
def xdog_lines(gray, sigma=1.0, k=1.6, sharp=14.0, dead=0.02):
    g = gray.astype(np.float64) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), sigma * k)
    d = np.abs(g1 - g2)
    return np.clip(1 - np.maximum(d - dead, 0) * sharp, 0, 1)


def struct_lines(img, lo=40, hi=115, blur=1.8, dil=1, min_len=35, min_area=18):
    """只保留足够长的边缘，滤掉纹理噪点，得到干净的轮廓线"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), blur)
    e = cv2.Canny(g, lo, hi)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(e, 8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        if max(stats[i, 2], stats[i, 3]) >= min_len and stats[i, 4] >= min_area:
            keep[i] = 1
    m = (keep[lab] * 255).astype(np.uint8)
    if dil:
        m = cv2.dilate(m, np.ones((dil, dil), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 0.5).astype(np.float32) / 255.0


def _quantize_lab(img, k=8, sample=360):
    """在 Lab 空间聚类取调色板，得到平涂色块"""
    h, w = img.shape[:2]
    sc = min(1.0, sample / float(max(h, w)))
    small = cv2.resize(img, (max(8, int(w * sc)), max(8, int(h * sc))))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    cv2.setRNGSeed(12345)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    full = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    labels = np.empty(full.shape[0], np.int32)
    for s in range(0, full.shape[0], 200000):
        chunk = full[s:s + 200000]
        labels[s:s + 200000] = (((chunk[:, None, :] - centers[None]) ** 2).sum(-1)).argmin(1)
    return cv2.cvtColor(centers[labels].reshape(h, w, 3).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _tick(progress, v):
    """向界面汇报真实阶段进度（0~1）；没有回调时什么也不做"""
    if progress is not None:
        try:
            progress(float(v))
        except Exception:
            pass


# 油画风格：优先 OpenCV contrib 的 xphoto.oilPainting(5,7) 并回填 35% 高频细节；若当前 OpenCV 不带 contrib，退化为 cv2.stylization。progress 为 0~1 进度回调。
def fengge_youhua(img, progress=None):
    if hasattr(cv2, "xphoto") and hasattr(cv2.xphoto, "oilPainting"):
        _tick(progress, 0.10)
        oil = cv2.xphoto.oilPainting(img, 5, 7)
        _tick(progress, 0.80)
        detail = img.astype(np.float32) - cv2.GaussianBlur(img, (0, 0), 4).astype(np.float32)
        out = np.clip(oil.astype(np.float32) + detail * 0.35, 0, 255).astype(np.uint8)
        _tick(progress, 1.0)
        return out
    _tick(progress, 0.10)
    out = cv2.stylization(img, sigma_s=60, sigma_r=0.45)
    _tick(progress, 1.0)
    return out


def fengge_manhua(img, progress=None):
    """漫画：保边平涂 + 柔和赛璐璐分层 + 主轮廓 + 细线补细节"""
    h, w = img.shape[:2]
    sm = cv2.bilateralFilter(img, 13, 70, 13)
    _tick(progress, 0.18)

    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    l = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(lab[..., 0].astype(np.uint8))
    l = 55.0 + l.astype(np.float32) * 200.0 / 255.0   # 提亮阴影
    lab[..., 0] = np.clip(l, 0, 255)
    lab[..., 1] = np.clip((lab[..., 1] - 128) * 1.5 + 128, 0, 255)
    lab[..., 2] = np.clip((lab[..., 2] - 128) * 1.5 + 128, 0, 255)
    base = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    _tick(progress, 0.30)
    q = _quantize_lab(base, 16).astype(np.float32)          # 16 色，保留更多层次
    _tick(progress, 0.62)

    # 赛璐璐明暗分层：按亮度切四档，幅度收敛，避免暗部糊成块
    lg = cv2.cvtColor(np.clip(q, 0, 255).astype(np.uint8),
                      cv2.COLOR_BGR2GRAY).astype(np.float32)
    bands = np.array([0.92, 0.97, 1.00, 1.03], np.float32)
    fac = bands[np.clip((lg / 64.0).astype(np.int32), 0, 3)][..., None]
    q = np.clip(q * fac, 0, 255)

    lines = struct_lines(img, 45, 120, 1.8, 2, 18)[..., None]
    ink = np.array([26, 28, 34], np.float32)
    out = q * (1 - 0.95 * lines) + ink * (0.95 * lines)
    _tick(progress, 0.86)

    g = cv2.bilateralFilter(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5, 25, 5)
    fine = 1 - xdog_lines(g, 1.1, 1.7, 9.0, 0.05)
    out = out * (1 - 0.25 * fine[..., None])
    _tick(progress, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _paper(h, w):
    """宣纸底：暖白纸色 + 纤维噪点 + 低频黄斑，返回 HxWx3 的 0~1 纸面"""
    rng = np.random.RandomState(11)
    fiber = cv2.GaussianBlur(rng.normal(0, 1.0, (h, w)).astype(np.float32), (0, 0), 0.8)
    mottle = cv2.GaussianBlur(rng.normal(0, 1.0, (h, w)).astype(np.float32),
                              (0, 0), max(6.0, min(h, w) * 0.010))
    mottle /= (np.abs(mottle).max() + 1e-6)
    base = np.array([0.875, 0.925, 0.965], np.float32)      # BGR ≈ 暖米白 #F6ECDF
    tex = 1.0 + 0.028 * mottle + 0.009 * fiber
    return np.clip(base[None, None, :] * tex[..., None], 0, 1)


def fengge_shuimo(img, progress=None):
    """水墨：去色 → 墨分五色 → 笔触勾线 → 洇墨 → 淡彩 → 宣纸

    思路是把"照片"换成"用墨浓淡 + 毛笔边缘"：
      1. 双边滤波先做保边抽象（边缘清晰、内部柔和）
      2. 亮度反转成墨量，并压掉中间调（信息密度远低于照片）
      3. 五级色调分离模拟焦/浓/重/淡/清
      4. XDoG 提笔触，边缘强弱决定浓墨还是飞白
      5. 噪声扰动位移做宣纸洇墨的毛边
      6. 保留少量原色做淡彩，最后铺暖白宣纸纹理
    """
    h, w = img.shape[:2]

    # ---- 1. 保边抽象 + 取感知亮度 ----
    sm = cv2.bilateralFilter(img, 9, 70, 9)
    L = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) / 255.0
    L = cv2.GaussianBlur(L, (0, 0), max(1.0, min(h, w) * 0.0012))   # 抹掉石材碎点
    lo, hi = np.percentile(L, [2, 98])
    t = np.clip((L - lo) / (hi - lo + 1e-6), 0, 1)
    _tick(progress, 0.22)

    # ---- 2. 墨量：暗处为墨，大幅压掉中间调（水墨的信息密度远低于照片）----
    ink = np.clip(1.0 - t, 0, 1) ** 2.40
    ink *= 1.0 - _sstep(0.70, 0.93, t)        # 大片亮部直接留白
    ink *= 0.90

    # 干笔"皴"纹：把石材的细微起伏轻轻带出来，避免内部糊成一块平灰
    detail = np.abs(L - cv2.GaussianBlur(L, (0, 0), max(1.6, min(h, w) * 0.0014)))
    texture = np.clip(detail * 3.8, 0, 1) * 0.13 * (1.0 - _sstep(0.72, 0.95, t))
    ink = np.maximum(ink, texture)
    _tick(progress, 0.34)

    # ---- 3. 墨分五色：焦、浓、重、淡、清 ----
    levels = 5
    q = np.minimum(np.floor(ink * levels) / (levels - 1), 1.0).astype(np.float32)
    ink = q * 0.34 + ink * 0.66               # 只保留一点层次，主要还是连续晕染
    ink = cv2.GaussianBlur(ink, (0, 0), 1.1)  # 湿笔晕开
    _tick(progress, 0.44)

    # ---- 4. 笔触：只勾结构长边（碎纹理全部剔除），再做浓淡变化 ----
    lines = struct_lines(img, 30, 85, max(1.4, min(h, w) * 0.0016), 2,
                         int(max(h, w) * 0.045), int(max(h, w) * 0.015))
    _tick(progress, 0.62)

    # 强梯度层：补上主体剪影这类"边界清楚但很短"的轮廓
    sm_gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm = cv2.magnitude(cv2.Sobel(sm_gray, cv2.CV_32F, 1, 0, ksize=3),
                       cv2.Sobel(sm_gray, cv2.CV_32F, 0, 1, ksize=3))
    gth_lo, gth_hi = np.percentile(gm, [93, 99.7])
    strong = np.clip((gm - gth_lo) / max(gth_hi - gth_lo, 1e-6), 0, 1) ** 0.55
    strong = cv2.GaussianBlur(strong, (0, 0), max(0.7, min(h, w) * 0.0009))
    lines = np.maximum(lines, strong * 0.92)
    # 让线条粗细不匀：用低频噪声调制，模仿运笔的轻重
    rng = np.random.RandomState(31)
    wob = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32),
                           (0, 0), max(3.0, min(h, w) * 0.004))
    wob = 0.72 + 0.28 * np.clip(0.5 + 0.5 * wob / (np.abs(wob).max() + 1e-6), 0, 1)
    ink = np.maximum(ink, lines * wob)
    _tick(progress, 0.72)

    # ---- 5. 洇墨：用低频噪声做小幅位移，让墨块边缘呈宣纸毛边 ----
    rng = np.random.RandomState(23)
    n1 = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3.0)
    n2 = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3.0)
    n1 /= (np.abs(n1).max() + 1e-6)
    n2 /= (np.abs(n2).max() + 1e-6)
    amp = max(1.5, min(h, w) * 0.0022)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shifted = cv2.remap(ink, xx + n1 * amp, yy + n2 * amp,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ink = np.maximum(ink * 0.94, shifted * 0.86)
    ink = np.clip(cv2.GaussianBlur(ink, (0, 0), 0.7), 0, 1)
    _tick(progress, 0.84)

    # ---- 6. 宣纸上落墨 ----
    paper = _paper(h, w)
    ink_col = np.array([0.150, 0.160, 0.165], np.float32)   # BGR，焦墨（略偏冷灰）
    d3 = ink[..., None]
    out = paper * (1 - d3) + ink_col[None, None, :] * d3

    # ---- 7. 淡彩：保留 20% 原色，像浅绛山水那样淡淡染一层 ----
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.30
    wash = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    out = np.clip(out * (0.80 + 0.34 * wash), 0, 1)
    _tick(progress, 1.0)

    return np.clip(out * 255, 0, 255).astype(np.uint8)


def _sstep(a, b, x):
    """平滑阶跃，用于明暗分层过渡"""
    t = np.clip((x - a) / (b - a + 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _screen(base, add):
    """加色混合"""
    return 1.0 - (1.0 - np.clip(base, 0, 1)) * (1.0 - np.clip(add, 0, 1))


def _gradient_map(Ln, stops):
    """按亮度查一维 LUT 做渐变映射。

    stops = [(pos, (r, g, b)), ...]，pos 与 RGB 都是 0~1。
    等价于 PS 的「渐变映射」：用亮度值去查一张色带。
    """
    pos = np.array([s[0] for s in stops], np.float32)
    chans = []
    for c in (2, 1, 0):                      # 输出 BGR，所以按 R→G→B 取色带
        vals = np.array([s[1][c] for s in stops], np.float32)
        chans.append(np.interp(Ln, pos, vals))
    return np.dstack(chans).astype(np.float32)


def fengge_saibo(img, progress=None):
    """赛博朋克：双色调霓虹夜景色调（纯调色流水线，不画任何几何线条）

    流程：夜景压暗 → 双色调渐变映射（深蓝黑→蓝紫→品红→青白）
         → 亮部辉光 → 饱和度/对比增强 → 暗角 → 细微颗粒
    """
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    L = 0.0722 * x[..., 0] + 0.7152 * x[..., 1] + 0.2126 * x[..., 2]

    # ---- 1. 模拟夜景：压暗中间调，保住并推高亮部 ----
    night = np.clip(L, 0, 1) ** 1.32
    hi = _sstep(0.55, 1.00, L)
    night = np.clip(night + hi * 0.22, 0, 1)

    # 白天照片里"大片均匀发亮"的多半是逆光树冠和天空，夜景中该是剪影：
    # 用大半径低通找这类区域，单独压下去（主体是小块中等亮度，不受影响）
    broad = cv2.GaussianBlur(L, (0, 0), max(8.0, min(h, w) * 0.030))
    bg = np.clip((broad - 0.60) / 0.26, 0, 1)
    night = night * (1.0 - 0.72 * bg)
    _tick(progress, 0.25)

    # ---- 2. 双色调渐变映射：暗部到中间调都是蓝，只有高光才转品红/青白 ----
    # 色带锚点（RGB）：深蓝黑 → 藏蓝 → 青蓝为主，紫色只占最亮的一小段
    stops = [
        (0.00, (0.008, 0.018, 0.065)),
        (0.30, (0.022, 0.090, 0.265)),
        (0.60, (0.050, 0.235, 0.550)),
        (0.80, (0.110, 0.420, 0.770)),
        (0.91, (0.230, 0.655, 0.900)),
        (0.965, (0.560, 0.400, 0.950)),
        (1.00, (0.900, 0.880, 1.000)),
    ]
    out = _gradient_map(night, stops)

    # 留一点原图的色彩层次，避免整体糊成一片纯色带（暖色压得更狠）
    cold = x.copy()
    cold[..., 2] *= 0.34
    cold[..., 0] = np.clip(cold[..., 0] * 1.12, 0, 1)
    out = np.clip(out * 0.94 + cold * 0.06, 0, 1)

    # 半强度 S 曲线：加深暗部但保住中间调的纹理，不至于糊成一片
    sc = out * out * (3.0 - 2.0 * out)
    out = np.clip(out * 0.42 + sc * 0.58, 0, 1)
    _tick(progress, 0.45)

    # ---- 3. 辉光：分两层 ----
    #   宽域：整块受光面（石墙、台基）铺一层品红环境霓虹，形状平滑不碎
    #   点状：只取全图最亮的一小撮 + 局部对比强的地方，做青白色高光
    p95, p995 = np.percentile(L, [95, 99.5])
    span = max(p995 - p95, 0.02)

    big_sig = max(6.0, min(h, w) * 0.020)
    lit = np.clip((np.clip(L, 0, 1) ** 1.46 - 0.06) / 0.42, 0, 1)
    amb = cv2.GaussianBlur(lit, (0, 0), big_sig)
    out = _screen(out, (amb * 0.16)[..., None]
                 * np.array([1.00, 0.26, 0.88], np.float32)[None, None, :])

    hp = L - cv2.GaussianBlur(L, (0, 0), max(2.0, min(h, w) * 0.006))
    spec = np.clip((L - p95) / span, 0, 1) ** 1.6 * np.clip((hp - 0.05) / 0.10, 0, 1)
    spec = cv2.GaussianBlur(spec, (0, 0), max(2.0, min(h, w) * 0.0045))
    sig = max(3.0, min(h, w) * 0.012)
    tight = cv2.GaussianBlur(spec, (0, 0), sig)
    wide = cv2.GaussianBlur(spec, (0, 0), sig * 3.2)
    out = _screen(out, (tight * 0.85)[..., None]
                 * np.array([0.72, 1.00, 0.96], np.float32)[None, None, :])
    out = _screen(out, (wide * 0.24)[..., None]
                 * np.array([1.00, 0.34, 0.92], np.float32)[None, None, :])
    _tick(progress, 0.70)

    # ---- 4. 对比增强（非锐化掩模）+ 饱和度提升 ----
    soft = cv2.GaussianBlur(out, (0, 0), max(1.2, min(h, w) * 0.0018))
    out = np.clip(out + 0.40 * (out - soft), 0, 1)

    gray = out.mean(axis=2, keepdims=True)
    out = np.clip(gray + (out - gray) * 1.42, 0, 1)
    _tick(progress, 0.85)

    # ---- 5. 暗角 + 地面霓虹反照 + 暗部颗粒 ----
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / float(max(w, h) ** 2)
    out *= (1 - 0.38 * r2)[..., None]

    # 画面下半部叠一层品红反照，模拟霓虹灯把地面/水面照亮（纯色调，不画形状）
    down = np.clip((yy / float(h) - 0.55) / 0.45, 0, 1)[..., None] ** 1.6
    out = _screen(out, down * 0.30 * np.array([1.00, 0.22, 0.86], np.float32)[None, None, :])

    rng = np.random.RandomState(7)
    grain = rng.normal(0.0, 0.012, (h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.7)
    out = np.clip(out + grain[..., None] * (1.0 - night)[..., None], 0, 1)
    _tick(progress, 1.0)

    return np.clip(out * 255, 0, 255).astype(np.uint8)


STYLES = [("原图", None), ("油画", fengge_youhua), ("漫画", fengge_manhua),
          ("水墨", fengge_shuimo), ("赛博朋克", fengge_saibo)]


# ---------------- ONNX 推理 ----------------
# Remover：封装 ONNX Runtime 会话。输入 BGR uint8 图与强度 strength，返回 (去反射结果 uint8, 反射层 R float32)。
class Remover:
    # 构造：检查模型文件存在后创建 CPUExecutionProvider 的推理会话；模型缺失时抛 FileNotFoundError（附路径）。
    def __init__(self):
        if not os.path.exists(MODEL):
            raise FileNotFoundError("缺少模型文件：%s" % MODEL)
        import onnxruntime as ort          # 延迟导入：让启动海报先出来，模型加载放到首次处理
        self.sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])

    def infer(self, I_bgr, strength=0.7, progress=None):
        """返回（去反射结果, 反射层 R，用于热图）

        progress：可选回调，按真实阶段汇报 0~1 的进度。
        ONNX 推理本身是一次原子调用，无法再细分，所以在那一段之前/之后各报一次。
        """
        _tick(progress, 0.10)
        If = I_bgr.astype(np.float32)
        gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
        basis = np.stack([cv2.GaussianBlur(gray, (0, 0), s) for s in SIGMAS], 0)
        x = (If.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        _tick(progress, 0.32)
        Rb, Rt = self.sess.run(None, {"x": x, "basis6": basis[None].astype(np.float32)})
        _tick(progress, 0.86)
        # 强度按“减去多少估计的反射层”来算：0=原图，0.7=标准档（模型完整输出 Rb+Rt），
        # 1.0≈标准档的 1.43 倍。原来只缩放 Rt（锐基修正，均值约 2 灰阶），
        # 拖动滑杆几乎看不出变化。
        k = max(0.0, float(strength)) / STRENGTH_REF
        R = (Rb[0].transpose(1, 2, 0) + Rt[0].transpose(1, 2, 0)) * k
        O = np.clip(If - R, 0, 255).astype(np.uint8)
        _tick(progress, 1.0)
        return O, R


# 读图（兼容中文路径）：np.fromfile 读字节后 cv2.imdecode，返回 BGR uint8 或 None。
def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)          # 兼容中文路径
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# 存图（兼容中文路径）：按扩展名 cv2.imencode 再 tofile，避免 cv2.imwrite 在中文路径下静默失败。
def write_image(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)                              # 兼容中文路径


# ---------------- 界面 ----------------
# 构建并运行整个窗口程序（主线程）。内部按“配色/组件 → 业务回调 → 布局 → 定时器 → mainloop”组织；后台任务通过 root.after 回主线程更新界面。
def run_gui():
    import tkinter as tk
    from tkinter import filedialog
    import customtkinter as ctk
    from PIL import Image, ImageTk

    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    fam = ("Microsoft YaHei UI" if sys.platform == "win32"
           else "PingFang SC" if sys.platform == "darwin" else "Noto Sans CJK SC")

    # 统一字体构造：CTkFont 的 size 必须是整数，这里先 round 再取整，避免传入小数时 Tk 抛错导致对话框变空白灰窗。
    def F(size, weight="normal"):
        # CTkFont 只接受整数号数，传小数会让 Tk 报 “expected integer but got -11.5”，
        # 导致创建到一半的对话框变成空白灰窗，所以这里统一取整
        size = int(round(float(size)))
        return ctk.CTkFont(family=fam, size=size, weight=weight)

    def fade(win, start, end, ms, after=None):
        """窗口淡入淡出：start/end 为 0~1 的不透明度"""
        steps = max(1, int(ms) // 16)

        # 淡入淡出的一步：按 16ms 间隔从 start 线性插到 end 设置窗口透明度，结束后执行 after 回调（如销毁海报）。
        def step(i=0):
            if not win.winfo_exists():
                return
            win.attributes("-alpha", start + (end - start) * i / float(steps))
            if i >= steps:
                if after is not None:
                    after()
                return
            win.after(16, lambda: step(i + 1))
        step()

    def make_splash(master):
        """启动海报：无边框窗口居中铺满截图尺寸，主界面就绪后淡出"""
        p = splash_image_path()
        if p is None:
            return None
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            return None
        sw, sh = master.winfo_screenwidth(), master.winfo_screenheight()
        iw, ih = im.size
        resample = getattr(Image, "Resampling", Image).LANCZOS
        sc = min(sw * 0.62 / float(iw), sh * 0.62 / float(ih), 1.0)
        dw, dh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        if (dw, dh) != (iw, ih):
            im = im.resize((dw, dh), resample)
        photo = ImageTk.PhotoImage(im)
        win = tk.Toplevel(master)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.geometry("%dx%d+%d+%d" % (dw, dh, max(0, (sw - dw) // 2),
                                      max(0, (sh - dh) // 2)))
        tk.Label(win, image=photo, bd=0, highlightthickness=0,
                 bg="#000000").pack(fill="both", expand=True)
        win.photo = photo                       # 防止图像被回收
        return win

    root = ctk.CTk(fg_color=BG)
    root.withdraw()                             # 先藏主窗口，等闪屏播完再出来
    splash = make_splash(root)
    root.update_idletasks()                     # 先把海报画出来，再加载重依赖
    load_deps()
    root.title("玻璃反射去除与风格转换（免安装版）")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w = min(1180, sw - 80)
    h = min(780, sh - 80)
    root.geometry("%dx%d+%d+%d" % (w, h, max(0, (sw - w) // 2), max(0, (sh - h) // 2)))
    root.minsize(min(980, sw - 40), min(680, sh - 40))
    root.grid_columnconfigure(0, weight=1)
    root.grid_rowconfigure(4, weight=1)

    state = {"I": None, "O": None, "R": None, "styled": None, "path": None,
             "busy": False, "img_l": None, "img_r": None, "remover": None,
             "style": "原图", "style_token": 0, "style_alpha": 1.0,
             "show_heat": False, "show_cmp": False, "from_cam": False}
    style_buttons = {}

    # 模态提示框：标题 + 可换行正文 + “知道了”按钮；transient+grab_set 锁住主窗口，操作完成前不可点主界面。
    def dialog(title, body):
        win = ctk.CTkToplevel(root)
        win.title(title)
        win.geometry("480x330")
        win.resizable(False, False)
        win.transient(root)
        win.grab_set()
        ctk.CTkLabel(win, text=title, font=F(15, "bold"), text_color=TEXT,
                     anchor="w").pack(fill="x", padx=22, pady=(20, 6))
        ctk.CTkLabel(win, text=body, font=F(11.5), text_color=TEXT_MID,
                     justify="left", anchor="nw", wraplength=430).pack(
            fill="both", expand=True, padx=22)
        ctk.CTkButton(win, text="知道了", width=100, height=32, corner_radius=8,
                      fg_color=PRIMARY, hover_color=PRIMARY_HOVER, font=F(12),
                      command=win.destroy).pack(pady=14)

    # 在卡片内创建浅灰圆角图片显示区与居中占位文字标签；用 place 定位避免图片尺寸反过来撑大卡片。返回 (area, lab)。
    def img_area(parent, initial):
        area = ctk.CTkFrame(parent, fg_color=INSET, corner_radius=8)
        area.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        lab = ctk.CTkLabel(area, text=initial, font=F(15), text_color=TEXT_WEAK,
                           fg_color="transparent")
        # 用 place 而不是 pack：图片尺寸不会反过来把卡片撑大（避免布局自激）
        lab.place(relx=0.5, rely=0.5, anchor="center")
        return area, lab

    # 每侧面板的缩放状态：zoom=1 表示整图适配窗口，cx/cy 是画面中心（归一化）
    views = {"L": {"zoom": 1.0, "cx": 0.5, "cy": 0.5},
             "R": {"zoom": 1.0, "cx": 0.5, "cy": 0.5}}
    srcs = {"L": None, "R": None}
    blend = {"base": None}          # 风格预览的混合底图（去反射结果）
    drag = {}

    # 按面板名 'L'/'R' 返回 (显示区, 图片标签, state 中保存 CTkImage 的键名)。
    def panel_widgets(panel):
        return (area_l, lab_l, "img_l") if panel == "L" else (area_r, lab_r, "img_r")

    # 计算图片区可用画布尺寸（扣掉 28px 内边距）；窗口还没完成布局（<80px）时返回 380×380 兜底，避免除零/抖动。
    def canvas_size(area):
        root.update_idletasks()
        aw, ah = area.winfo_width() - 28, area.winfo_height() - 28
        if aw < 80 or ah < 80:
            return 380, 380
        return aw, ah

    def layout(src, panel):
        """按当前缩放/平移算出：可见区域、显示尺寸、裁切起点"""
        area, lab, _ = panel_widgets(panel)
        aw, ah = canvas_size(area)
        h, w = src.shape[:2]
        v = views[panel]
        fit = min(aw / float(w), ah / float(h)) * v["zoom"]
        vw = min(float(w), aw / fit)
        vh = min(float(h), ah / fit)
        dw, dh = max(1, int(round(vw * fit))), max(1, int(round(vh * fit)))
        cx = float(np.clip(v["cx"] * w, vw / 2, w - vw / 2))
        cy = float(np.clip(v["cy"] * h, vh / 2, h - vh / 2))
        x0 = max(0, min(int(round(cx - vw / 2)), w - max(1, int(round(vw)))))
        y0 = max(0, min(int(round(cy - vh / 2)), h - max(1, int(round(vh)))))
        return aw, ah, w, h, fit, vw, vh, dw, dh, cx, cy, x0, y0

    # 绘制单侧画面：按当前缩放/平移从源图裁出可见区域，若在显示风格结果且强度<1 则与去反射底图按比例混合，缩放后包成 CTkImage 贴到标签。注意先把标签切到新图再释放旧 CTkImage，否则 Tk 会报 TclError。
    def draw(panel):
        src = srcs[panel]
        if src is None:
            return
        area, lab, key = panel_widgets(panel)
        aw, ah, w, h, fit, vw, vh, dw, dh, cx, cy, x0, y0 = layout(src, panel)
        hh = max(1, int(round(vh)))
        ww = max(1, int(round(vw)))
        crop = src[y0:y0 + hh, x0:x0 + ww]
        alpha = float(state["style_alpha"])
        base = blend["base"]
        if panel == "R" and base is not None and alpha < 0.999:
            bc = base[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
            if bc.shape == crop.shape:
                crop = np.clip(np.round(bc.astype(np.float32) * (1 - alpha) +
                                        crop.astype(np.float32) * alpha), 0, 255).astype(np.uint8)
        interp = cv2.INTER_AREA if crop.shape[1] > dw else cv2.INTER_CUBIC
        disp = cv2.resize(crop, (dw, dh), interpolation=interp)
        im = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        sc = lab._get_widget_scaling()          # CTkImage 显示时会乘上缩放系数
        size = (max(1, int(round(dw / sc))), max(1, int(round(dh / sc))))
        img = ctk.CTkImage(light_image=im, size=size)
        # 先让标签切到新图，再释放旧 CTkImage：旧图被回收时 Tk 会删掉 pyimageN，
        # 若标签还引用旧名字，下一次 configure 就会报 TclError。
        lab.configure(image=img, text="")
        state[key] = img

    # 设置该面板的源图并立即重绘（保留当前缩放/平移状态）。
    def show_image(panel, bgr):
        srcs[panel] = bgr
        draw(panel)

    # 缩放/平移复位：zoom=1、画面中心回到 (0.5,0.5)（整图适配）。panel=None 时两侧都复位。
    def reset_view(panel=None):
        for p in (("L", "R") if panel is None else (panel,)):
            views[p].update(zoom=1.0, cx=0.5, cy=0.5)

    # 滚轮缩放回调工厂：以鼠标位置为锚点，按 1.2 倍每格缩放（限制 1~16 倍），并反推新的画面中心，保证光标下像素不漂移。
    def on_wheel(panel):
        def handler(e):
            if srcs[panel] is None:
                return
            area, lab, _ = panel_widgets(panel)
            aw, ah, w, h, fit, vw, vh, dw, dh, cx, cy, x0, y0 = layout(srcs[panel], panel)
            lw, lh = max(1, lab.winfo_width()), max(1, lab.winfo_height())
            ox = cx + (e.x - lw / 2.0) / fit       # 光标所指的原始像素位置
            oy = cy + (e.y - lh / 2.0) / fit
            v = views[panel]
            step = 1.2 if e.delta > 0 else 1 / 1.2
            v["zoom"] = min(16.0, max(1.0, v["zoom"] * step))
            fit2 = min(aw / float(w), ah / float(h)) * v["zoom"]
            v["cx"] = min(1.0, max(0.0, ox - (e.x - lw / 2.0) / fit2) / w)
            v["cy"] = min(1.0, max(0.0, oy - (e.y - lh / 2.0) / fit2) / h)
            drag.pop(panel, None)
            draw(panel)
        return handler

    # 左键按下回调工厂：有图时记录拖动起点（相对标签坐标），供 on_move 计算位移。
    def on_press(panel):
        def handler(e):
            if srcs[panel] is not None:
                drag[panel] = (e.x, e.y)
        return handler

    # 左键拖动回调工厂：把鼠标位移除以当前 fit 比例换算成原图像素位移，更新归一化中心并重绘。
    def on_move(panel):
        def handler(e):
            if panel not in drag or srcs[panel] is None:
                return
            px, py = drag[panel]
            aw, ah, w, h, fit, vw, vh, dw, dh, cx, cy, x0, y0 = layout(srcs[panel], panel)
            v = views[panel]
            v["cx"] = min(1.0, max(0.0, (cx - (e.x - px) / fit) / w))
            v["cy"] = min(1.0, max(0.0, (cy - (e.y - py) / fit) / h))
            drag[panel] = (e.x, e.y)
            draw(panel)
        return handler

    # 左键松开回调工厂：清除该面板的拖动状态。
    def on_release(panel):
        def handler(e):
            drag.pop(panel, None)
        return handler

    # 双击回调工厂：复位该面板的缩放/平移并重绘。
    def on_double(panel):
        def handler(e):
            if srcs[panel] is None:
                return
            reset_view(panel)
            draw(panel)
        return handler

    def clear_image(lab, key, text, panel):
        """CTkLabel 传 image=None 不会清掉 Tk 里的图片名，改用一张常驻空白图占位"""
        srcs[panel] = None
        if panel == "R":
            blend["base"] = None
        ph = ctk.CTkImage(light_image=Image.new("RGB", (4, 4), (243, 245, 248)),
                          size=(4, 4))
        lab.configure(image=ph, text=text)
        state[key] = ph

    # ---------- 状态栏 ----------
    # 更新底部状态栏左侧（文件名/尺寸/实时模式）与右侧（就绪、耗时、fps、提示）文字；传 None 表示不改该侧。
    def set_status(left=None, right=None):
        if left is not None:
            left_var.set(left)
        if right is not None:
            right_var.set(right)

    # ---------- 业务 ----------
    # 选择图片文件：先停掉摄像头实时预览→读图→重置状态与视图→左面板显示原图、右面板提示“开始处理”，并清空热图/对比状态。
    def open_file(*_):
        if state["busy"]:
            return
        stop_stream()                     # 实时预览中点“打开图片”先停掉摄像头
        p = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")])
        if not p:
            return
        img = read_image(p)
        if img is None:
            dialog("打开失败", "无法读取这张图片，请换一张 jpg / png 试试。")
            return
        state.update(I=img, O=None, R=None, styled=None, path=p,
                     show_heat=False, show_cmp=False, from_cam=False)
        state["style_token"] += 1          # 丢弃上一张图未完成的风格任务
        heat_btn.configure(state="disabled")
        cmp_btn.configure(state="disabled")
        set_heat_btn(False)
        set_cmp_btn(False)
        reset_view()
        hide_welcome()                     # 打开图片后恢复白底双面板
        show_image("L", img)
        clear_image(lab_r, "img_r", "点击“开始处理”", "R")
        set_style("原图", apply=False)
        set_status("%s · %d×%d" % (os.path.basename(p), img.shape[1], img.shape[0]),
                   "就绪")
        primary.configure(state="normal")

    # 去反射后台线程：首次调用才加载 Remover（约 1s）；按 strength 推理并把进度（0~1）映射到总进度条的 0~55%；完成后回主线程 done()。
    def worker(strength):
        try:
            if state["remover"] is None:
                state["remover"] = Remover()
            t0 = time.time()
            # 去反射占整条进度条的前 55%，风格接着用后 45%
            O, R = state["remover"].infer(
                state["I"], strength, progress=lambda v: prog_cb(v * 0.55))
            root.after(0, done, O, R, time.time() - t0)
        except Exception as e:
            root.after(0, failed, str(e))

    # 开始处理：检查忙碌与图片存在→禁用按钮并显示进度条→启动 worker 线程（强度取滑杆当前值）。
    def start_process(*_):
        if state["busy"] or cam["run"]:
            return
        if state["I"] is None:
            dialog("还没有图片", "先点左上角“打开图片”，或者点左侧的空白区域。")
            return
        state["busy"] = True
        primary.configure(state="disabled", text="处理中…")
        prog_show()
        prog_target(0.08)
        set_status(right="正在处理…")
        threading.Thread(target=worker, args=(float(s_var.get()),), daemon=True).start()

    # 处理完成回调（主线程）：写回结果与反射层、复位热图/对比状态、启用按钮、右面板显示结果，状态栏显示耗时/强度/反射均值；若当前选了风格则继续走风格阶段（进度条后半段），否则收掉进度条。
    def done(O, R, dt):
        state.update(O=O, R=R, styled=None, busy=False, show_heat=False,
                     show_cmp=False, from_cam=False)
        blend["base"] = None
        heat_btn.configure(state="normal")
        cmp_btn.configure(state="normal")
        set_heat_btn(False)
        set_cmp_btn(False)
        show_image("R", O)
        primary.configure(state="normal", text="开始处理")
        set_status(right="%.2fs · 强度 %.2f · 反射均值 %.1f"
                   % (dt, float(s_var.get()), float(np.abs(R).mean())))
        # 如果当前选着某个风格，接着生成风格；此时进度条交给 apply_style_now 继续驱动，
        # 不能在这里收掉（否则风格阶段就看不到进度条了）
        if state["style"] != "原图":
            prog_target(0.55)
            apply_style_now(state["style"], offset=0.55)
        else:
            prog_finish()

    # 处理失败回调：恢复按钮与进度条，状态栏提示“处理失败”并弹错误框。
    def failed(msg):
        state["busy"] = False
        prog_abort()
        primary.configure(state="normal", text="开始处理")
        set_status(right="处理失败")
        dialog("处理失败", msg)

    # 应用风格：未处理时提示先点“开始处理”；“原图”直接显示去反射结果；其他风格开后台线程执行算子，style_token 用于丢弃被新选择取代的过期任务，进度从 offset 到 1。
    def apply_style_now(name, offset=0.0):
        if state["O"] is None:
            set_status(right="先点“开始处理”，再切换风格")
            return
        fn = dict(STYLES)[name]
        base = state["O"]
        state["style_token"] += 1
        token = state["style_token"]
        if fn is None:
            state["styled"] = base
            blend["base"] = None
            show_image("R", base)
            set_status(right="已应用风格：%s" % name)
            prog_finish()
            return
        set_status(right="正在生成风格：%s…" % name)
        prog_show(reset=(offset <= 0.0))
        span = 1.0 - offset

        # 风格后台线程：执行风格算子（带 0~1 progress 回调，映射到进度条 offset~100%），结果回到 style_done。
        def work():
            try:
                out = fn(base, progress=lambda v: prog_cb(offset + v * span))
                root.after(0, style_done, token, name, out)
            except Exception as e:
                root.after(0, style_failed, token, str(e))

        threading.Thread(target=work, daemon=True).start()

    # 风格完成回调：token 过期则丢弃；保存风格图、把去反射结果设为混合底图、右面板显示并更新状态栏。
    def style_done(token, name, out):
        if token != state["style_token"]:
            return                                   # 已被更新的选择取代
        state["styled"] = out
        blend["base"] = state["O"]                   # 按当前强度与去反射结果混合显示
        show_image("R", out)
        prog_finish()
        set_status(right="已应用风格：%s" % name)

    # 风格失败回调：token 过期则忽略；收进度条并弹错误框。
    def style_failed(token, msg):
        if token != state["style_token"]:
            return
        prog_abort()
        set_status(right="风格生成失败")
        dialog("风格生成失败", msg)

    def set_style(name, apply=True):
        """切换风格按钮的选中态；apply=False 时只改状态（打开新图/重置用）"""
        state["style"] = name
        for n, b in style_buttons.items():
            if n == name:
                b.configure(fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
                            text_color=WHITE, border_width=0)
            else:
                b.configure(fg_color=WHITE, hover_color="#F5F7FA",
                            text_color=TEXT_MID, border_width=1,
                            border_color=SECONDARY_BORDER)
        if apply:
            apply_style_now(name)

    # 点击风格按钮：先退出反射层热图与对比视图（两者互斥），再切换到目标风格并立即应用。
    def choose_style(name):
        if state["show_heat"]:
            toggle_heat()               # 先退回结果视图，再套用风格
        if state["show_cmp"]:
            state["show_cmp"] = False
            set_cmp_btn(False)
        set_style(name, apply=True)

    # 重置全部状态：停摄像头、清空图像/结果/路径与热图/对比标志、禁用辅助按钮、复位视图与风格强度、重新显示欢迎卡片。
    def reset_all():
        if state["busy"]:
            return
        stop_stream()                     # 重置时一并关掉摄像头
        state.update(I=None, O=None, R=None, styled=None, path=None,
                     show_heat=False, show_cmp=False, from_cam=False)
        state["style_token"] += 1
        heat_btn.configure(state="disabled")
        cmp_btn.configure(state="disabled")
        set_heat_btn(False)
        set_cmp_btn(False)
        reset_view()
        clear_image(lab_l, "img_l", "点击打开图片", "L")
        clear_image(lab_r, "img_r", "处理结果会显示在这里", "R")
        set_style("原图", apply=False)
        s_var.set(0.7)
        val_var.set("0.70")
        show_welcome()                      # 回到未打开图片时的海报背景
        set_status("未打开图片", "就绪")

    # “对比”按钮样式切换：on=True 蓝底白字表示正在看原图，False 恢复普通态。
    def set_cmp_btn(on):
        if on:
            cmp_btn.configure(fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
                              text_color=WHITE, border_width=0)
        else:
            cmp_btn.configure(fg_color="transparent", hover_color="#F3F5F8",
                              text_color=TEXT_MID, border_width=0)

    # 点击式对比切换：未处理时提示；开→右面板显示原图并高亮按钮（若热图开着先关热图），关→恢复结果视图。
    def toggle_compare():
        if state["O"] is None:
            set_status(right="先点“开始处理”，再对比原图")
            return
        state["show_cmp"] = not state["show_cmp"]
        if state["show_cmp"]:
            if state["show_heat"]:
                state["show_heat"] = False
                set_heat_btn(False)
            blend["base"] = None
            show_image("R", state["I"])
            set_cmp_btn(True)
            set_status(right="对比：原图（再点“对比”恢复结果）")
        else:
            show_result_view()
            set_cmp_btn(False)
            set_status(right="对比结束")

    def heat_bgr():
        """把反射层 R 画成热图：越亮表示该处反射越强"""
        R = state["R"]
        mag = np.abs(R).mean(axis=2)
        vmax = max(float(np.percentile(mag, 99)), 1.0)
        g = np.clip(mag / vmax * 255.0, 0, 255).astype(np.uint8)
        return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)

    # 恢复右面板到结果画面：有风格结果则显示风格图并把去反射结果作为强度混合底图，否则显示去反射结果。
    def show_result_view():
        cur = state["styled"] if state["styled"] is not None else state["O"]
        if cur is not None:
            blend["base"] = state["O"] if state["styled"] is not None else None
            show_image("R", cur)

    # “反射层 / 看结果”按钮文字与激活样式切换。
    def set_heat_btn(on):
        if on:
            heat_btn.configure(text="看结果", fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
                               text_color=WHITE, border_width=1, border_color=PRIMARY)
        else:
            heat_btn.configure(text="反射层", fg_color=WHITE, hover_color="#F5F7FA",
                               text_color=TEXT_MID, border_width=1,
                               border_color=SECONDARY_BORDER)

    # 点击切换反射层热图：与对比互斥；开→右面板显示 heat_bgr() 热图并改按钮为“看结果”，关→恢复结果视图。
    def toggle_heat():
        if state["R"] is None:
            set_status(right="先点“开始处理”，再查看反射层")
            return
        if state["show_cmp"]:
            state["show_cmp"] = False
            set_cmp_btn(False)
        state["show_heat"] = not state["show_heat"]
        if state["show_heat"]:
            blend["base"] = None
            show_image("R", heat_bgr())
            set_heat_btn(True)
            set_status(right="反射层热图：越亮表示该处反射越强")
        else:
            show_result_view()
            set_heat_btn(False)
            set_status(right="已恢复结果视图")

    # 保存结果：无结果时提示；按当前风格强度混合后写出（PNG/JPG）；若是摄像头帧且风格为原图，则用缓存的全分辨率帧重新推理一遍再保存。
    def save_result(*_):
        cur = state["styled"] if state["styled"] is not None else state["O"]
        if cur is None:
            dialog("没有结果", "先打开图片（或打开摄像头）并点“开始处理”。")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png",
                                         filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not p:
            return
        alpha = float(state["style_alpha"])
        if state["styled"] is not None and state["O"] is not None and alpha < 0.999:
            cur = np.clip(np.round(state["styled"].astype(np.float32) * alpha +
                                   state["O"].astype(np.float32) * (1 - alpha)), 0, 255).astype(np.uint8)
        # 摄像头拍下的帧：预览是降采样处理的，保存时按原始分辨率再跑一次，避免存成 512 的小图
        if state["from_cam"] and state["style"] == "原图" and cam["last_full"] is not None:
            set_status(right="正在输出全尺寸结果…")
            root.update_idletasks()
            try:
                if state["remover"] is None:
                    state["remover"] = Remover()
                cur = state["remover"].infer(cam["last_full"], float(s_var.get()))[0]
            except Exception:
                pass
        write_image(p, cur)
        set_status(right="已保存：%s（%d×%d）"
                   % (os.path.basename(p), cur.shape[1], cur.shape[0]))

    # ---------- 实时摄像头（流式输入） ----------
    # 采集线程只留最新一帧，推理线程取最新帧处理后送回界面：刷新率由推理速度决定，
    # 处理不过来的旧帧直接丢弃，所以画面不会越跑越滞后。
    CAM_MAX = 512            # 实时模式处理的最长边：越小刷新越快

    cam = {"cap": None, "run": False, "gen": 0, "frame": None, "done": 0,
           "n": 0, "t0": 0.0, "fps": 0.0, "strength": 0.7, "idx": 0,
           "last_full": None}

    # 统一启用/禁用风格按钮组：实时预览期间禁用，停止后恢复。
    def set_styles_enabled(on):
        for b in style_buttons.values():
            b.configure(state=("normal" if on else "disabled"))

    def cap_open(idx):
        """按平台挑后端打开摄像头；有些设备首帧是黑的，多读几帧再确认"""
        backends = ([cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32"
                    else [cv2.CAP_AVFOUNDATION] if sys.platform == "darwin" else [])
        for be in backends + [None]:
            cap = cv2.VideoCapture(idx) if be is None else cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            try:                              # 尽量要 720p；不支持时保持默认分辨率
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            except Exception:
                pass
            for _ in range(6):
                ok, fr = cap.read()
                if ok and fr is not None:
                    return cap
                time.sleep(0.05)
            cap.release()
        return None

    # 摄像头采集线程：循环 cap.read()，覆盖式只保留最新一帧（处理慢时自动丢帧）；gen 变化或 run=False 时退出并在 finally 释放设备。
    def grab_loop(cap, gen):
        try:
            while cam["run"] and cam["gen"] == gen:
                ok, fr = cap.read()
                if not ok or fr is None:
                    time.sleep(0.02)
                    continue
                cam["frame"] = fr            # 覆盖式写入：处理慢时自动丢帧
                cam["done"] += 1
        finally:
            try:
                cap.release()
            except Exception:
                pass

    # 实时推理线程：懒加载模型，取最新帧缩到最长边 CAM_MAX(512) 内推理，结果经 root.after 交给 stream_show；超过 4 秒没有新帧则判定摄像头中断。
    def proc_loop(gen):
        seen = -1
        last_ok = time.time()
        while cam["run"] and cam["gen"] == gen:
            if state["remover"] is None:
                try:
                    state["remover"] = Remover()
                except Exception as e:
                    root.after(0, stream_fail, "模型加载失败：%s" % (e,))
                    return
            if cam["frame"] is None or cam["done"] == seen:
                if time.time() - last_ok > 4.0:      # 摄像头被拔掉/被抢占时给出提示
                    root.after(0, stream_fail,
                               "摄像头已经有 4 秒没有新画面，可能被拔出或被其他程序占用。")
                    return
                time.sleep(0.01)
                continue
            seen = cam["done"]
            fr = cam["frame"]
            h, w = fr.shape[:2]
            sc = min(1.0, CAM_MAX / float(max(h, w)))
            if sc < 1.0:
                small = cv2.resize(fr, (max(1, int(round(w * sc))),
                                        max(1, int(round(h * sc)))),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = fr
            t0 = time.time()
            try:
                O, R = state["remover"].infer(small, cam["strength"])
            except Exception as e:
                root.after(0, stream_fail, "推理失败：%s" % (e,))
                return
            root.after(0, stream_show, small, O, R, time.time() - t0, fr)
            last_ok = time.time()

    # 实时画面刷新（主线程）：更新输入/结果/反射层状态与左右面板，统计 0.6s 窗口的滚动 FPS，状态栏显示尺寸、帧率、单帧耗时与当前强度。
    def stream_show(I, O, R, dt, full):
        if not cam["run"]:
            return
        cam["last_full"] = full               # 留一份原始分辨率，保存时可输出全尺寸结果
        state.update(I=I, O=O, R=R, styled=None, show_heat=False,
                     show_cmp=False, from_cam=True)
        blend["base"] = None
        show_image("L", I)
        show_image("R", O)
        cam["n"] += 1
        now = time.time()
        if now - cam["t0"] >= 0.6:
            cam["fps"] = cam["n"] / (now - cam["t0"])
            cam["n"], cam["t0"] = 0, now
        set_status("%d×%d · 摄像头实时" % (I.shape[1], I.shape[0]),
                   "%.1f fps · 单帧 %.0f ms · 强度 %.2f"
                   % (cam["fps"], dt * 1000.0, cam["strength"]))

    # 打开摄像头并启动实时模式：依次尝试已记录设备号与 0/1/2；成功后隐藏欢迎卡片、重置旧结果与按钮、把界面切到“实时预览中”，启动采集与推理两个守护线程。
    def start_stream(*_):
        if state["busy"] or cam["run"]:
            return
        set_status(right="正在打开摄像头…")
        root.update_idletasks()
        cap, idx = None, 0
        for i in (cam["idx"], 0, 1, 2):
            cap = cap_open(i)
            if cap is not None:
                idx = i
                break
        if cap is None:
            set_status(right="未检测到摄像头")
            dialog("打不开摄像头",
                   "没有找到可用的摄像头，或者它正被其他程序占用"
                   "（视频会议、相机、直播软件都会占用）。\n\n"
                   "关掉占用摄像头的程序后重试即可；没有摄像头时，"
                   "仍然可以用“打开图片”处理照片。")
            return
        cam.update(cap=cap, run=True, gen=cam["gen"] + 1, frame=None, done=0,
                   n=0, t0=time.time(), fps=0.0, idx=idx,
                   strength=float(s_var.get()), last_full=None)
        gen = cam["gen"]
        hide_welcome()
        state.update(I=None, O=None, R=None, styled=None,
                     show_heat=False, show_cmp=False, from_cam=False)
        state["style_token"] += 1
        blend["base"] = None
        set_heat_btn(False)
        set_cmp_btn(False)
        heat_btn.configure(state="disabled")
        cmp_btn.configure(state="disabled")
        reset_view()
        prog_abort()
        cam_btn.configure(text="停止", fg_color="#DC2626", hover_color="#B91C1C",
                          text_color=WHITE, border_width=1, border_color="#DC2626")
        primary.configure(state="disabled", text="实时预览中")
        set_styles_enabled(False)
        threading.Thread(target=grab_loop, args=(cap, gen), daemon=True).start()
        threading.Thread(target=proc_loop, args=(gen,), daemon=True).start()
        set_status("摄像头 %d · 实时" % idx, "正在采集…")

    # 停止实时预览：清 run 标志并递增 gen 让两个线程退出；恢复按钮/风格组，保留最后一帧供保存、看反射层或对比。
    def stop_stream(*_):
        if not cam["run"]:
            return
        cam["run"] = False
        cam["gen"] += 1                  # 让采集/推理线程立刻退出
        cam["frame"] = None
        cam["cap"] = None
        cam_btn.configure(text="摄像头", fg_color=WHITE, hover_color="#F5F7FA",
                          text_color=TEXT_MID, border_width=1,
                          border_color=SECONDARY_BORDER)
        primary.configure(state="normal", text="开始处理")
        set_styles_enabled(True)
        if state["R"] is not None:
            heat_btn.configure(state="normal")
            cmp_btn.configure(state="normal")
            set_status(right="已停止实时预览 · 可保存当前帧或查看反射层")
        else:
            set_status(right="已停止实时预览")

    # 实时预览异常处理：先停止流再弹“实时预览中断”提示。
    def stream_fail(msg):
        stop_stream()
        dialog("实时预览中断", msg)

    # “摄像头”按钮入口：正在预览则停止，否则启动。
    def toggle_stream(*_):
        if cam["run"]:
            stop_stream()
        else:
            start_stream()

    # ---------- AppBar ----------
    bar = ctk.CTkFrame(root, fg_color=WHITE, corner_radius=0, height=64)
    bar.grid(row=0, column=0, sticky="ew")
    bar.grid_propagate(False)

    left_box = ctk.CTkFrame(bar, fg_color="transparent")
    left_box.pack(side="left", padx=22, pady=10)
    ctk.CTkLabel(left_box, text="玻璃反射去除", font=F(19, "bold"),
                 text_color=TEXT, anchor="w").pack(anchor="w")
    ctk.CTkLabel(left_box, text="去掉玻璃反光 · 一键风格化", font=F(11),
                 text_color=TEXT_WEAK, anchor="w").pack(anchor="w")

    right_box = ctk.CTkFrame(bar, fg_color="transparent")
    right_box.pack(side="right", padx=18)

    ctk.CTkButton(right_box, text="保存结果", command=save_result, width=92, height=34,
                  corner_radius=8, fg_color=WHITE, hover_color="#F5F7FA",
                  border_width=1, border_color=SECONDARY_BORDER, text_color=TEXT_MID,
                  font=F(12)).pack(side="right", padx=(8, 0))
    ctk.CTkButton(right_box, text="打开图片", command=open_file, width=92, height=34,
                  corner_radius=8, fg_color=WHITE, hover_color="#F5F7FA",
                  border_width=1, border_color=SECONDARY_BORDER, text_color=TEXT_MID,
                  font=F(12)).pack(side="right", padx=(8, 0))
    primary = ctk.CTkButton(right_box, text="开始处理", command=start_process, width=112,
                            height=34, corner_radius=8, fg_color=PRIMARY,
                            hover_color=PRIMARY_HOVER, text_color=WHITE, font=F(12, "bold"))
    primary.pack(side="right")

    # ---------- 进度条 ----------
    # 确定性进度条：由各处理阶段汇报真实进度，再平滑逼近目标值，
    # 所以看起来像浏览器加载那样连续往前走，而不是来回滑的无限动画。
    progress = ctk.CTkProgressBar(root, height=4, corner_radius=0, mode="determinate",
                                  progress_color=PRIMARY, fg_color=BORDER)
    progress.grid(row=1, column=0, sticky="ew")
    progress.grid_remove()

    prog = {"value": 0.0, "target": 0.0, "job": None, "gen": 0}

    # 进度条动画节拍：每 80ms 将显示值向目标值平滑逼近（差值 22% 或至少 0.006），让进度看起来连续而非跳变。
    def prog_tick():
        v, t = prog["value"], prog["target"]
        if v < t:
            v = min(t, v + max((t - v) * 0.22, 0.006))
            prog["value"] = v
            progress.set(v)
        prog["job"] = root.after(80, prog_tick)

    # 显示进度条并启动节拍定时器；reset=True 时清零当前值与目标值（每次任务开始用）。
    def prog_show(reset=True):
        prog["gen"] += 1                  # 让上一次的延迟隐藏失效
        if reset:
            prog["value"] = 0.0
            prog["target"] = 0.0
            progress.set(0.0)
        progress.grid()
        if prog["job"] is None:
            prog["job"] = root.after(80, prog_tick)

    def prog_target(v):
        """推进目标进度（只增不减，避免阶段回退时进度条倒着走）"""
        prog["target"] = max(prog["target"], min(float(v), 1.0))

    # 结束进度：取消节拍、设到 100%，延迟 180ms 后隐藏并清零；若期间又开了新任务（gen 变化）则放弃隐藏。
    def prog_finish():
        if prog["job"] is not None:
            root.after_cancel(prog["job"])
            prog["job"] = None
        progress.set(1.0)
        gen = prog["gen"]

        def _hide():
            if gen != prog["gen"]:        # 期间又开始了新任务，不要收掉
                return
            progress.grid_remove()
            progress.set(0.0)
            prog["value"] = prog["target"] = 0.0
        root.after(180, _hide)

    def prog_abort():
        """出错时立刻收掉进度条"""
        prog["gen"] += 1
        if prog["job"] is not None:
            root.after_cancel(prog["job"])
            prog["job"] = None
        progress.grid_remove()
        progress.set(0.0)
        prog["value"] = prog["target"] = 0.0

    def prog_cb(v):
        """给后台线程用的回调：转到主线程更新"""
        root.after(0, lambda: prog_target(v))

    # ---------- 控件条 ----------
    ctrl = ctk.CTkFrame(root, fg_color=WHITE, corner_radius=0, height=54)
    ctrl.grid(row=2, column=0, sticky="ew")
    ctrl.grid_propagate(False)

    left_ctrl = ctk.CTkFrame(ctrl, fg_color="transparent")
    left_ctrl.pack(side="left", padx=22, pady=9)
    ctk.CTkLabel(left_ctrl, text="去反射强度", font=F(12), text_color=TEXT_MID).pack(side="left")
    s_var = tk.DoubleVar(value=0.7)
    val_var = tk.StringVar(value="0.70")

    rerun = {"job": None}

    # 防抖到期后的自动重算：忙碌、实时预览中或无图/无结果时跳过，否则重新调用 start_process。
    def auto_reprocess():
        rerun["job"] = None
        if state["busy"] or cam["run"] or state["I"] is None or state["O"] is None:
            return
        start_process()

    # 去反射强度滑杆回调：更新数值显示与实时预览用的强度；若已有处理结果，350ms 防抖后自动按新强度重新处理。
    def on_slider(v):
        val_var.set("%.2f" % float(v))
        cam["strength"] = float(v)        # 实时预览中拖动滑杆立刻改变处理强度
        # 当前已有结果时，停止拖动一小会儿后按新强度自动重算，不用再点“开始处理”
        if state["I"] is not None and state["O"] is not None:
            if rerun["job"] is not None:
                root.after_cancel(rerun["job"])
            rerun["job"] = root.after(350, auto_reprocess)

    ctk.CTkSlider(left_ctrl, from_=0, to=1, number_of_steps=20, width=230, height=16,
                  progress_color=PRIMARY, button_color=PRIMARY,
                  button_hover_color=PRIMARY_HOVER, fg_color=BORDER,
                  variable=s_var, command=on_slider).pack(side="left", padx=(10, 6))
    ctk.CTkLabel(left_ctrl, textvariable=val_var, font=F(12, "bold"), width=42,
                 text_color=TEXT, anchor="w").pack(side="left")
    ctk.CTkButton(left_ctrl, text="说明?", width=54, height=26, corner_radius=6,
                  fg_color="transparent", hover_color="#EAF1FE", text_color=PRIMARY,
                  font=F(11), command=lambda: dialog(
                      "去反射强度是什么？",
                      "它控制从画面里减去多少反射层，数值越大，反光压得越狠。\n\n"
                      "0（不处理）：保持原图不动。\n"
                      "0.35（轻柔）：约减去一半估计的反射。\n"
                      "0.7（推荐）：默认标准力度，即模型完整输出。\n"
                      "1.0（强力）：约为标准力度的 1.4 倍，反光压得最狠，但画面本来干净时可能被“减多”而偏暗。\n\n"
                      "建议：反射明显就调大，画面本来很干净就调小；已有结果时拖动会自动重新处理。")).pack(side="left", padx=4)

    right_ctrl = ctk.CTkFrame(ctrl, fg_color="transparent")
    right_ctrl.pack(side="right", padx=22, pady=9)
    ctk.CTkButton(right_ctrl, text="重置", width=62, height=28, corner_radius=6,
                  fg_color="transparent", hover_color="#F3F5F8", text_color=TEXT_MID,
                  font=F(11), command=reset_all).pack(side="right")

    # ---------- 风格条（显眼的按钮组） ----------
    stylebar = ctk.CTkFrame(root, fg_color=WHITE, corner_radius=0, height=54)
    stylebar.grid(row=3, column=0, sticky="ew")
    stylebar.grid_propagate(False)
    ctk.CTkFrame(stylebar, height=1, fg_color=BORDER, corner_radius=0).pack(
        side="bottom", fill="x")
    srow = ctk.CTkFrame(stylebar, fg_color="transparent")
    srow.pack(side="left", padx=22, pady=9)
    ctk.CTkLabel(srow, text="风格转换", font=F(13, "bold"),
                 text_color=TEXT).pack(side="left")
    ctk.CTkLabel(srow, text="处理后可随时切换", font=F(11),
                 text_color=TEXT_WEAK).pack(side="left", padx=(8, 14))
    for name, _ in STYLES:
        b = ctk.CTkButton(srow, text=name,
                          width=(96 if name == "赛博朋克" else 62), height=32,
                          corner_radius=16, fg_color=WHITE, hover_color="#F5F7FA",
                          border_width=1, border_color=SECONDARY_BORDER,
                          text_color=TEXT_MID, font=F(12),
                          command=lambda n=name: choose_style(n))
        b.pack(side="left", padx=4)
        style_buttons[name] = b
    style_buttons["原图"].configure(fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
                                    text_color=WHITE, border_width=0)

    # 风格强度：原图与风格结果按比例混合，实时预览
    alpha_box = ctk.CTkFrame(stylebar, fg_color="transparent")
    alpha_box.pack(side="right", padx=22, pady=9)
    ctk.CTkLabel(alpha_box, text="风格强度", font=F(12),
                 text_color=TEXT_MID).pack(side="left")
    alpha_var = tk.DoubleVar(value=1.0)
    alpha_val = tk.StringVar(value="100%")

    # 风格强度滑杆回调：更新 style_alpha 与百分比显示；有风格底图时立即重绘右面板实现实时预览。
    def on_alpha(v):
        state["style_alpha"] = float(v)
        alpha_val.set("%d%%" % int(round(float(v) * 100)))
        if blend["base"] is not None:
            draw("R")

    ctk.CTkSlider(alpha_box, from_=0, to=1, number_of_steps=20, width=130, height=16,
                  progress_color=PRIMARY, button_color=PRIMARY,
                  button_hover_color=PRIMARY_HOVER, fg_color=BORDER,
                  variable=alpha_var, command=on_alpha).pack(side="left", padx=(10, 6))
    ctk.CTkLabel(alpha_box, textvariable=alpha_val, font=F(12, "bold"), width=40,
                 text_color=TEXT, anchor="w").pack(side="left")

    # ---------- 内容区 ----------
    body = ctk.CTkFrame(root, fg_color=BG, corner_radius=0)
    body.grid(row=4, column=0, sticky="nsew")
    body.grid_columnconfigure(0, weight=1)
    body.grid_columnconfigure(2, weight=1)
    body.grid_rowconfigure(0, weight=1)
    body.grid_columnconfigure(1, minsize=26)

    # 常驻底图：海报淡化后铺满整个内容区。必须比卡片先创建，
    # 这样它在 body 底色画布之上、两张卡片之下，卡片间隙里能透出底纹。
    backdrop = tk.Frame(body, bd=0, highlightthickness=0)
    backdrop_bg = tk.Label(backdrop, bd=0, highlightthickness=0)
    backdrop_bg.place(x=0, y=0, relwidth=1, relheight=1)
    backdrop.place(x=0, y=0, relwidth=1, relheight=1)

    card_l = ctk.CTkFrame(body, fg_color=WHITE, corner_radius=12,
                          border_width=1, border_color=BORDER)
    card_l.grid(row=0, column=0, sticky="nsew", padx=(34, 0), pady=24)
    card_r = ctk.CTkFrame(body, fg_color=WHITE, corner_radius=12,
                          border_width=1, border_color=BORDER)
    card_r.grid(row=0, column=2, sticky="nsew", padx=(0, 34), pady=24)

    # 构造卡片标题栏：圆点 + 粗体标题 + 可选右侧操作按钮；返回按钮对象（None 表示没有按钮），便于外部再加按钮。
    def card_head(card, title, action_text, action_cmd):
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(12, 8))
        ctk.CTkLabel(head, text="●", font=F(11), text_color=PRIMARY).pack(side="left")
        ctk.CTkLabel(head, text=title, font=F(13, "bold"), text_color=TEXT).pack(
            side="left", padx=(6, 0))
        if action_text:
            btn = ctk.CTkButton(head, text=action_text, width=54, height=26, corner_radius=6,
                                fg_color="transparent", hover_color="#F3F5F8",
                                text_color=TEXT_MID, font=F(11), command=action_cmd)
            btn.pack(side="right")
            return btn
        return None

    reset_btn = card_head(card_l, "输入", "重置", reset_all)
    cam_btn = ctk.CTkButton(reset_btn.master, text="摄像头", width=70, height=26,
                            corner_radius=6, fg_color=WHITE, hover_color="#F5F7FA",
                            text_color=TEXT_MID, border_width=1,
                            border_color=SECONDARY_BORDER, font=F(11),
                            command=toggle_stream)
    cam_btn.pack(side="right", padx=(0, 6))
    area_l, lab_l = img_area(card_l, "点击打开图片")
    cmp_btn = card_head(card_r, "结果", "对比", toggle_compare)
    area_r, lab_r = img_area(card_r, "处理结果会显示在这里")

    heat_btn = ctk.CTkButton(cmp_btn.master, text="反射层", width=76, height=26,
                             corner_radius=6, fg_color=WHITE,
                             hover_color="#F5F7FA", text_color=TEXT_MID,
                             border_width=1, border_color=SECONDARY_BORDER,
                             font=F(11), command=toggle_heat)
    heat_btn.pack(side="right", padx=(0, 6))
    heat_btn.configure(state="disabled")

    # 按钮的点击行为由 command 触发：CTkButton 的事件绑在内部画布上，
    # 在外层控件上 bind 按住/松开并不可靠。

    # 左面板点击处理：尚未打开图片时等效于“打开图片”，已有图时开始拖动平移。
    def click_left(e):
        if state["I"] is None:
            open_file()
        else:
            on_press("L")(e)

    for w in (area_l, lab_l):
        w.bind("<ButtonPress-1>", click_left)
        w.bind("<B1-Motion>", on_move("L"))
        w.bind("<ButtonRelease-1>", on_release("L"))
        w.bind("<MouseWheel>", on_wheel("L"))
        w.bind("<Double-Button-1>", on_double("L"))
    for w in (area_r, lab_r):
        w.bind("<ButtonPress-1>", on_press("R"))
        w.bind("<B1-Motion>", on_move("R"))
        w.bind("<ButtonRelease-1>", on_release("R"))
        w.bind("<MouseWheel>", on_wheel("R"))
        w.bind("<Double-Button-1>", on_double("R"))

    resize_job = {"id": None}

    # 窗口尺寸变化后的重绘：对两侧已有源图的面板重新执行 draw（由 on_area_resize 防抖触发）。
    def replay():
        resize_job["id"] = None
        for p in ("L", "R"):
            if srcs[p] is not None:
                draw(p)

    # 面板尺寸变化事件：重置 120ms 防抖定时器，停止拖动窗口后再重绘，避免频繁贴图卡顿。
    def on_area_resize(e):
        if resize_job["id"] is not None:
            root.after_cancel(resize_job["id"])
        resize_job["id"] = root.after(120, replay)

    area_l.bind("<Configure>", on_area_resize, add="+")
    area_r.bind("<Configure>", on_area_resize, add="+")

    # ---------- 未打开图片时的海报背景 ----------
    # ---------- 未打开图片时的海报背景 ----------
    # 底图在上面的内容区创建，这里只放浮在底图上的欢迎卡片
    welcome_card = ctk.CTkFrame(body, fg_color=WHITE, corner_radius=16,
                                border_width=1, border_color=BORDER)
    ctk.CTkLabel(welcome_card, text="还没有打开图片", font=F(18, "bold"),
                 text_color=TEXT).pack(padx=46, pady=(26, 6))
    ctk.CTkLabel(welcome_card, text="选择一张照片，开始去反射与风格转换",
                 font=F(12), text_color=TEXT_MID).pack(padx=46)
    welcome_btns = ctk.CTkFrame(welcome_card, fg_color="transparent")
    welcome_btns.pack(padx=46, pady=(20, 26))
    ctk.CTkButton(welcome_btns, text="打开图片", width=132, height=38, corner_radius=9,
                  fg_color=PRIMARY, hover_color=PRIMARY_HOVER, font=F(13, "bold"),
                  command=open_file).pack(side="left")
    ctk.CTkButton(welcome_btns, text="打开摄像头", width=118, height=38, corner_radius=9,
                  fg_color=WHITE, hover_color="#F5F7FA", border_width=1,
                  border_color=SECONDARY_BORDER, text_color=TEXT_MID, font=F(13),
                  command=toggle_stream).pack(side="left", padx=(10, 0))
    ctk.CTkButton(welcome_btns, text="取消", width=96, height=38, corner_radius=9,
                  fg_color=WHITE, hover_color="#F5F7FA", border_width=1,
                  border_color=SECONDARY_BORDER, text_color=TEXT_MID, font=F(13),
                  command=lambda: hide_welcome()).pack(side="left", padx=(10, 0))

    backdrop_state = {"shown": False, "job": None, "photo": None, "retry": 0}
    WELCOME_ALPHA = 0.14          # 海报不透明度：只做淡淡的底纹，不抢控件
    BACKDROP_ZOOM = 1.55          # 底图放大倍数：只露卡片四周的边框，取画面中段更有辨识度

    # 渲染常驻底纹：读取启动海报，按 cover 方式放大 1.55 倍铺满内容区并裁中段，混合不透明度 0.14 后贴到底层背景标签；布局未就绪时 60ms 后重试（最多 100 次）。
    def render_backdrop(*_):
        backdrop_state["job"] = None
        p = splash_image_path()
        if p is None:
            return
        ww, wh = body.winfo_width(), body.winfo_height()
        if ww < 80 or wh < 80:
            # 窗口还没完成布局时取到的是 1x1，稍后重试；不能用假尺寸，
            # 否则背景图会比内容区小一圈，四周留出空白
            if backdrop_state["retry"] < 100:
                backdrop_state["retry"] += 1
                backdrop_state["job"] = root.after(60, render_backdrop)
            return
        backdrop_state["retry"] = 0
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            return
        iw, ih = im.size
        # cover 铺满并裁掉溢出部分；再放大一点取画面中段，
        # 否则露出的正好是海报四周的浅色窗框，边框里看不出是张图
        sc = max(ww / float(iw), wh / float(ih)) * BACKDROP_ZOOM
        rw, rh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        im = im.resize((rw, rh), resample)
        x0 = max(0, (rw - ww) // 2)
        y0 = max(0, (rh - wh) // 2)
        im = im.crop((x0, y0, x0 + ww, y0 + wh))
        bg = Image.new("RGB", (ww, wh), (238, 241, 245))   # 与 BG #EEF1F5 一致
        im = Image.blend(bg, im, WELCOME_ALPHA)
        photo = ImageTk.PhotoImage(im)
        backdrop_bg.configure(image=photo)
        backdrop_state["photo"] = photo

    # 防抖调度底纹重绘（取消上一次未执行的任务，delay 后重新渲染）。
    def schedule_backdrop_render(delay=160):
        if backdrop_state["job"] is not None:
            root.after_cancel(backdrop_state["job"])
        backdrop_state["job"] = root.after(delay, render_backdrop)

    # 显示居中的欢迎卡片（仅当还没有图片时）：提供“打开图片 / 打开摄像头 / 取消”入口。
    def show_welcome():
        if state["I"] is not None:
            return
        welcome_card.place(relx=0.5, rely=0.5, anchor="center")
        welcome_card.lift()
        backdrop_state["shown"] = True

    # 隐藏欢迎卡片（打开图片或开始实时预览时调用）。
    def hide_welcome():
        if not backdrop_state["shown"]:
            return
        backdrop_state["shown"] = False
        welcome_card.place_forget()

    # 内容区尺寸变化事件：重新调度底纹渲染以适配新窗口大小。
    def on_body_resize(e):
        schedule_backdrop_render()

    body.bind("<Configure>", on_body_resize, add="+")
    backdrop.bind("<Configure>", on_body_resize, add="+")
    schedule_backdrop_render(0)
    show_welcome()                         # 启动后先进入海报欢迎页

    # ---------- 状态栏 ----------
    ctk.CTkFrame(root, height=1, fg_color=BORDER, corner_radius=0).grid(
        row=5, column=0, sticky="ew")
    status = ctk.CTkFrame(root, fg_color=WHITE, corner_radius=0, height=30)
    status.grid(row=6, column=0, sticky="ew")
    status.grid_propagate(False)
    left_var = tk.StringVar(value="未打开图片")
    right_var = tk.StringVar(value="就绪")
    ctk.CTkLabel(status, textvariable=left_var, font=F(11), text_color=TEXT_WEAK,
                 anchor="w").pack(side="left", padx=18)
    ctk.CTkLabel(status, text="滚轮缩放 · 拖动平移 · 双击还原", font=F(10),
                 text_color=TEXT_WEAK, anchor="e").pack(side="right", padx=(0, 10))
    ctk.CTkLabel(status, textvariable=right_var, font=F(11), text_color=TEXT_WEAK,
                 anchor="e").pack(side="right", padx=18)

    # 内容区最大宽度 1200，居中
    # 主窗口尺寸变化：把内容区水平内边距设为 max(16, (宽-1200)//2)，即内容最大宽 1200 并居中。
    def on_resize(ev):
        if ev.widget is root:
            pad = max(16, (ev.width - 1200) // 2)
            body.grid_configure(padx=pad)

    root.bind("<Configure>", on_resize)
    root.bind("<Control-o>", lambda e: open_file())
    root.bind("<Control-s>", lambda e: save_result())
    root.bind("<Return>", lambda e: start_process())

    if splash is None:
        root.deiconify()
        root.lift()
        root.focus_force()
    else:
        # 启动流程收尾：显示并置顶主窗口、抢夺焦点，然后让启动海报淡出并销毁。
        def reveal():
            root.deiconify()
            root.lift()
            root.focus_force()
            if splash.winfo_exists():
                fade(splash, 1.0, 0.0, 180, splash.destroy)

        fade(splash, 0.0, 1.0, 220)      # 淡入
        root.after(900, reveal)          # 界面已搭好，海报再停留 0.9s 后淡出

    # 关闭窗口：先置 run=False 与 gen+1 让摄像头线程尽快退出，再延迟 60ms 销毁窗口。
    def on_close():
        cam["run"] = False               # 关窗口前先让采集/推理线程退出
        cam["gen"] += 1
        root.after(60, root.destroy)

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


def run_selftest(path):
    """无界面自检：结果写到临时目录的日志（窗口版 exe 没有 stdout）"""
    import tempfile
    logp = os.path.join(tempfile.gettempdir(), "reflection_selftest.log")

    # 自检日志：同时 print（控制台调试用）并追加写入系统临时目录 reflection_selftest.log（窗口版 exe 没有 stdout）。
    def log(s):
        try:
            print(s, flush=True)
        except Exception:
            pass
        try:
            with open(logp, "a", encoding="utf-8") as fh:
                fh.write(s + "\n")
        except Exception:
            pass

    try:
        img = read_image(path)
        if img is None:
            log("SELFTEST FAIL: 无法读取 %s" % path)
            return 2
        t0 = time.time()
        r = Remover()
        O, R = r.infer(img, 0.7)
        log("SELFTEST OK: %dx%d, %.2fs, out mean %.1f, R mean %.2f"
            % (img.shape[1], img.shape[0], time.time() - t0,
               float(O.mean()), float(np.abs(R).mean())))
        return 0
    except Exception as e:
        log("SELFTEST FAIL: %r" % (e,))
        return 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", default=None, help="传一张图片路径做无界面自检")
    a = ap.parse_args()
    if a.selftest:
        load_deps()
        sys.exit(run_selftest(a.selftest))
    run_gui()
