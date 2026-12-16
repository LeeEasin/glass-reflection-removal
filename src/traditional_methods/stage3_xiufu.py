# 阶段3：擦完之后的修复三步
#   (1) 导向滤波：磨平擦除留下的斑块，但不磨坏边缘
#   (2) CLAHE：把被压暗的对比度拉回来（只作用在亮度通道）
#   (3) 颜色校正：在没有反光的区域（1-M 大的地方）把各通道均值对齐回原图，修色偏
# ----------------------------------------------------------------------------
# 阶段3：擦除后的修复三步（只作用在被擦过的区域）：
#   1. 导向滤波（guided filter, r=8, eps=60）磨平擦除斑块、保边缘；
#   2. 可选 CLAHE（只动 LAB 的 L 通道，clipLimit=1.5，默认关）；
#   3. 颜色校正：用 (1-M) 加权的均值把各通道拉回原图，修正整体色偏。
# 最后用 Mb=GaussianBlur(M,3) 做门控混合：擦过的区域用修复结果，其余保持原样。
# 对外接口：xiufu(img, M, use_clahe=False, use_veil=False) -> uint8
# ----------------------------------------------------------------------------
import cv2
import numpy as np


# 图内 Reinhard 式去面纱：把反光区(M>0.5)每通道均值/方差对齐到无反光区(M<0.2)，按 M 混合；任一区域不足 500 像素则原样返回。
def quhui(I, M):
    # 阶段3b（探针13加的）：去"面纱"。强反光在 OpenRR-5k 上常是一层平滑加性面纱
    # （抬均值、压对比），l0 擦边缘的机制碰不到它。
    # 传统办法：图内统计匹配——把反光区(M>0.5)的每通道均值/方差，
    # 对齐到无反光区(M<0.2)的均值/方差（Reinhard 颜色迁移的图内版本），按 M 门控混合
    I = I.astype(np.float64)
    mr = M > 0.5
    mn = M < 0.2
    if mr.sum() < 500 or mn.sum() < 500:
        return I.astype(np.uint8)          # 区域太小就不动，防崩
    out = I.copy()
    for c in range(3):
        mu_r, sd_r = I[:, :, c][mr].mean(), I[:, :, c][mr].std() + 1e-6
        mu_n, sd_n = I[:, :, c][mn].mean(), I[:, :, c][mn].std() + 1e-6
        fixed = (I[:, :, c] - mu_r) * (sd_n / sd_r) + mu_n
        out[:, :, c] = I[:, :, c] * (1 - M) + fixed * M
    return np.clip(out, 0, 255).astype(np.uint8)


# 修复入口：导向滤波 + 可选 CLAHE + 通道均值校正，再按 Mb 与输入门控混合；返回 uint8。use_veil=True 时先做 quhui 去面纱。
def xiufu(img, M, use_clahe=False, use_veil=False):
    # 默认关 CLAHE：当前门控抑制留下的伪影很轻，CLAHE 改色调的代价大于收益（探针4结论）；
    # 等到 NN-B 强抑制阶段伪影变重时再打开对比
    # 探针13：去面纱组件对 oracle M 方差过大（+1.1~-2.4dB，跨区域统计匹配前提不成立）、
    # 对手工 M 无响应（手工 M 在面纱区到不了0.5），默认关闭，留作开关与失败案例记录
    if use_veil:
        img = quhui(img, M)
    # 探针3教训：CLAHE/颜色校正是全局操作，在没被擦过的区域也会改色调，PSNR 白掉7~13dB。
    # 改成门控混合：修复只作用在"擦过"的区域（M 大的地方），没动的区域原样保留
    s2 = img.astype(np.float64)

    # (1) 导向滤波：磨平擦除留下的斑块，但不磨坏边缘
    gf = cv2.ximgproc.createGuidedFilter(img, 8, 60.0)
    p1 = gf.filter(img).astype(np.float64)

    # (2) CLAHE 只动 LAB 的 L 通道，clipLimit 调小一点别太猛（探针4：可关掉对比）
    if use_clahe:
        lab = cv2.cvtColor(p1.astype(np.uint8), cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        p2 = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).astype(np.float64)
    else:
        p2 = p1

    # (3) 颜色校正：用 (1-M) 做权重算均值，把通道均值拉回原图
    w = (1.0 - M)[:, :, None].astype(np.float64)
    wsum = w.sum() + 1e-8
    mean_I = (s2 * w).sum(axis=(0, 1)) / wsum
    mean_P = (p2 * w).sum(axis=(0, 1)) / wsum
    scale = mean_I / (mean_P + 1e-8)
    p3 = p2 * scale[None, None, :]

    # 门控混合：Mb 大的地方（擦过的地方）用修复结果，其余原样
    Mb = cv2.GaussianBlur(M, (0, 0), 3.0)[:, :, None]
    out = s2 * (1 - Mb) + np.clip(p3, 0, 255) * Mb
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    from tools import read_img, save_img
    from stage2_zishiying import make_M
    img = read_img(r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended\val_0001.jpg")
    M = make_M(img)
    out = xiufu(img, M)
    save_img(r"D:\数字图像处理大作业\反射去除\结果\阶段1_3\stage3_demo.png", out)
    print("done")
