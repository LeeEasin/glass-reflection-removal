# 常用工具：读图存图（兼容中文路径）、算 PSNR 和 SSIM
# 写得直白一点，方便以后自己看和答辩讲
import cv2
import numpy as np


def read_img(path):
    # windows 下 cv2.imread 读不了中文路径，所以先读字节再解码
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def save_img(path, img):
    # 存图同理，先编码成字节再写文件
    ext = "." + path.split(".")[-1]
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def write_img(path, img):
    # 和 save_img 一样，只是名字更直白；cv2.imwrite 在中文路径下会静默失败（探针9）
    return save_img(path, img)


def calc_psnr(a, b):
    # PSNR 公式：10*log10(255^2/MSE)，越大越好
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-10:      # 两张图一样的时候 mse 是 0，除不了，给个满分上限
        return 50.0
    return 10 * np.log10(255.0 * 255.0 / mse)


def calc_ssim(a, b):
    # 简化版 SSIM：转灰度，用经典公式里的两个常数 c1 c2，高斯窗取 11x11
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gb, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sa = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu_a2
    sb = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu_b2
    sab = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu_ab
    shang = (2 * mu_ab + c1) * (2 * sab + c2)
    xia = (mu_a2 + mu_b2 + c1) * (sa + sb + c2)
    ssim_map = shang / xia
    return float(np.mean(ssim_map))
