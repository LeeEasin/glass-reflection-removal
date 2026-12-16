# 阶段2：在阶段1基础上加两个自己的东西
#   (1) 反光地图 M（手工版）：标出每个像素"像不像反光、有多强"
#       依据：反光通常比背景糊（再模糊一次变化小的边缘更像反光）、反光边缘更弱
#   (2) 擦除力气跟着地图走：lambda 变成逐像素的 lambda(M) = lam*(1+beta_m*M)
#       再加边缘保护：背景强边缘处力气乘一个小系数，别把背景轮廓擦了
# ----------------------------------------------------------------------------
# 阶段2 在阶段1（Laplacian L0）基础上增加两个机制：
#   1. 手工反光地图 M∈[0,1]：用“再模糊后边缘衰减得少”和“边缘弱”两个线索
#      估计每个像素像不像反光，并乘存在性门避免平坦区误判；
#   2. 逐像素 λ(M)=lam*(gate+beta_m*M)：地图大的地方擦得狠，无反射区几乎不动，
#      并乘以 (1-0.7E) 在背景强边缘处保护轮廓。
# 主要接口：
#   make_M(img, ...) -> M
#   laplacian_l0_zishiying(img, lam, M, beta_m=3.0, use_protect=True,
#                          eps_pix=0.1, gate=0.1, use_reanchor=False) -> (uint8 结果, 轮数)
# ----------------------------------------------------------------------------
import cv2
import numpy as np
from stage1_jizhun import grad_x, grad_y, lap, solve_T, solve_T_fft, KAPPA, BETAMAX, ADAM_IT


# 灰度梯度幅值（Sobel 3×3）并归一化到 0~1，作为边缘强度 E；存在性门与保护权重都用它。
def bianyuan_qiangdu(img):
    # 灰度梯度的幅值，归一化到 0~1，后面两个地方都要用
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    e = np.sqrt(gx * gx + gy * gy)
    e = e / (e.max() + 1e-8)
    return e


# 构造手工反光地图 M（0~1）：r=模糊前后边缘比、w=1-边缘强度，乘存在性门 presence 后混合。参数：pres_div 门阈值；use_e2 用模糊后边缘 e2 当门（抓弱鬼影）；use_cue3 开启平坦区高通异常检测（默认关，仅消融用）。
def make_M(img, pres_div=0.15, use_e2=False, use_cue3=False):
    # 手工反光地图：
    # 线索1 r：原图边缘 e0 和再模糊一次后的边缘 e2 的比值。
    #         背景边缘很锐，一模糊就掉得多；反光本来就糊，掉得少 -> 比值大 = 像反光
    # 线索2 w：边缘幅值小的地方更像反光（反光边缘弱）
    e0 = bianyuan_qiangdu(img)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    gb = cv2.GaussianBlur(g, (0, 0), 3.0)
    gx = cv2.Sobel(gb, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gb, cv2.CV_64F, 0, 1, ksize=3)
    e2 = np.sqrt(gx * gx + gy * gy)
    e2 = e2 / (e2.max() + 1e-8)
    r = e2 / (e0 + 1e-4)
    r = (r - r.min()) / (r.max() - r.min() + 1e-8)
    w = 1.0 - e0
    # 探针2教训：空白平坦区 e0≈0，两个线索都会把"空白"误判成反光（r 是0/0噪声、w 接近1），
    # 结果在没反光的空白区也擦，PSNR 白掉。加一个"存在性门"：得先有边缘能量才谈得上反光
    # 探针5教训：门用 e0 会把"弱鬼影边缘"也挡掉（鬼影边缘太弱过不了0.15）；
    # 改用模糊后边缘能量 e2 当门：空白区 e2≈0，鬼影的宽弱边缘模糊后还活着
    if use_e2:
        presence = np.clip(e2 / pres_div, 0, 1)
    else:
        presence = np.clip(e0 / pres_div, 0, 1)
    M = (0.6 * r + 0.4 * w) * presence
    # 线索3（探针6加的）：平坦区异常检测，专抓天空/墙面里的弱鬼影
    # 探针8结论：对 val_0001 这类弱而清晰的鬼影无效还掉分，默认关闭，留作消融开关
    if use_cue3:
        hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 8.0))
        M3 = np.clip(hp / 0.02, 0, 1)              # 0.02 约等于几个灰阶的噪声底
        flat = 1.0 - np.clip(e0 / 0.3, 0, 1)       # 只在平坦区生效，纹理区不算
        M = np.clip(M + 0.8 * M3 * flat, 0, 1)
    M = cv2.GaussianBlur(M, (0, 0), 2.0)   # 地图平滑一下，别太跳
    M = np.clip(M, 0, 1)
    return M


# 自适应 λ 的 Laplacian L0：阈值中的 λ 换成逐像素 lam_map；返回 (uint8 结果, 外循环轮数)。参数：beta_m 地图增益、gate 底噪力度、use_protect 边缘保护、eps_pix 像素保真项、use_reanchor 低频色调回锚（默认关）。
def laplacian_l0_zishiying(img, lam, M, beta_m=3.0, use_protect=True, eps_pix=0.1, gate=0.1, use_reanchor=False):
    # 和阶段1几乎一样，只有阈值那一步的 lambda 从常数变成了一张图
    # 探针实验教训：弱反光图上"擦一点"不如"不擦"（输入PSNR就很高），
    # 所以 lambda(M) = lam*(gate + beta_m*M)：M=0 的地方力气接近0（gate很小），基本不动；
    # M 大的地方力气才上来。gate 就是"无反光区的底噪力气"
    S = img.astype(np.float64) / 255.0
    I = S.copy()

    lam_map = lam * (gate + beta_m * M)             # 反光强的地方力气大，无反光处几乎不擦
    if use_protect:
        E = bianyuan_qiangdu(img)
        lam_map = lam_map * (1.0 - 0.7 * E)     # 背景强边缘处力气打三折，保护轮廓

    beta = 2 * lam
    n_out = 0
    while beta < BETAMAX:
        n_out += 1
        hx = grad_x(S)
        hy = grad_y(S)
        mag = (hx ** 2 + hy ** 2).sum(axis=2)
        mask = (mag < lam_map / beta)[:, :, None]   # 这里 lam_map 是逐像素的
        H = np.where(mask, 0.0, hx)
        V = np.where(mask, 0.0, hy)
        S = solve_T_fft(I, H, V, beta, eps_pix)   # 频域闭式解，比 Adam 快约百倍
        beta = beta * KAPPA
    # 探针7：eps 和抑制会抢同一块平坦区（eps 锚色调的同时把鬼影也锚回来了）。
    # 机制：eps 只留很小的数值稳定值，循环结束后按 (1-M) 门控做低频色调回锚
    # 探针8结论：配合线索3仍擦不掉弱鬼影且掉分，默认关闭，留作消融开关
    if use_reanchor:
        drift = cv2.GaussianBlur(I - S, (0, 0), 24.0)
        S = S + drift * (1.0 - M)[:, :, None]
    S = np.clip(S, 0, 1)
    return (S * 255).astype(np.uint8), n_out


if __name__ == "__main__":
    from tools import read_img, save_img
    img = read_img(r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended\val_0001.jpg")
    M = make_M(img)
    save_img(r"D:\数字图像处理大作业\反射去除\结果\阶段1_3\M_demo.png", (M * 255).astype(np.uint8))
    out, n = laplacian_l0_zishiying(img, 0.002, M)
    save_img(r"D:\数字图像处理大作业\反射去除\结果\阶段1_3\stage2_demo.png", out)
    print("done, 外循环轮数:", n)
