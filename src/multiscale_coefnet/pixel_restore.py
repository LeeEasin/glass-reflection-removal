# 像素复原：去面纱之后把"被压暗的画面"救回来
# 原因：反射是加性光 I=T+V，减掉 V 之后画面必然变暗；V̂ 估大了就会"发黑"。
# 做法：只在亮度通道做一次单调的分布对齐（把输出的亮度分位曲线，按比例拉回输入的亮度分位曲线），
#       不动色度，所以不会偏色；strength 控制拉回多少（0=不救，1=完全拉回）。
import numpy as np
import cv2

QS = [0, 5, 25, 50, 75, 95, 100]


def restore_luma(O, I, strength=0.5):
    # O: 去面纱后的图（uint8 BGR）；I: 原输入（uint8 BGR）
    lab = cv2.cvtColor(O, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    Li = cv2.cvtColor(I, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    q_out = np.percentile(L, QS)
    q_in = np.percentile(Li, QS)
    # 分位点必须严格递增，否则插值出错
    for i in range(1, len(q_out)):
        if q_out[i] <= q_out[i - 1]:
            q_out[i] = q_out[i - 1] + 1e-3
        if q_in[i] <= q_in[i - 1]:
            q_in[i] = q_in[i - 1] + 1e-3
    mapped = np.interp(L, q_out, q_in)          # 把输出亮度"重排"成输入那样的分布
    L2 = (1.0 - strength) * L + strength * mapped
    lab[:, :, 0] = np.clip(L2, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


if __name__ == "__main__":
    # 快速检验：在强反光图上比较"去面纱 / 去面纱+复原"
    import os
    import sys
    sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
    sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
    from tools import read_img, calc_psnr, save_img
    from route4_dcp import veil_estimate

    BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
    GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
    OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
    LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\luma_restore.txt"
    logf = open(LOG, "w", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    def de(O, T):
        a = cv2.cvtColor(O, cv2.COLOR_BGR2Lab).astype(np.float32)
        b = cv2.cvtColor(T, cv2.COLOR_BGR2Lab).astype(np.float32)
        return float(np.mean(np.sqrt(((a - b) ** 2).sum(axis=2))))

    names = sorted(os.listdir(BL))
    en = []
    for nm in names:
        I = read_img(os.path.join(BL, nm)).astype(np.float32)
        T = read_img(os.path.join(GT, nm)).astype(np.float32)
        en.append((np.abs(I - T).mean(), nm))
    en.sort(reverse=True)
    strong = [nm for _, nm in en[:6]]

    log("%-13s %-7s %-7s %-7s %-7s %-7s %-7s" %
        ("图/α", "PSNR", "s=0.5", "s=0.8", "ΔE", "ΔE.5", "ΔE.8"))
    acc = {"p": [], "p5": [], "p8": [], "d": [], "d5": [], "d8": []}
    for nm in strong:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        V = veil_estimate(I, 15, 5.0, 8.0)
        for al in (0.4, 0.6, 0.8):
            O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
            O5 = restore_luma(O, I, 0.5)
            O8 = restore_luma(O, I, 0.8)
            p, p5, p8 = calc_psnr(O, T), calc_psnr(O5, T), calc_psnr(O8, T)
            d, d5, d8 = de(O, T), de(O5, T), de(O8, T)
            log("%-13s %-7.2f %-7.2f %-7.2f %-7.2f %-7.2f %-7.2f"
                % ("%s a=%.1f" % (nm, al), p, p5, p8, d, d5, d8))
            if al == 0.6:
                acc["p"].append(p); acc["p5"].append(p5); acc["p8"].append(p8)
                acc["d"].append(d); acc["d5"].append(d5); acc["d8"].append(d8)
    log(">>> α=0.6 平均：PSNR %.2f / s0.5 %.2f / s0.8 %.2f ；ΔE %.2f / %.2f / %.2f"
        % (np.mean(acc["p"]), np.mean(acc["p5"]), np.mean(acc["p8"]),
           np.mean(acc["d"]), np.mean(acc["d5"]), np.mean(acc["d8"])))

    # 出图：val_0062 α=0.6 三连
    nm = "val_0062.jpg"
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_estimate(I, 15, 5.0, 8.0)
    O = np.clip(I.astype(np.float32) - 0.6 * V[:, :, None], 0, 255).astype(np.uint8)
    panels = [I, O, restore_luma(O, I, 0.5), restore_luma(O, I, 0.8), T]
    tags = ["input", "deveil a=0.6", "+restore 0.5", "+restore 0.8", "GT"]
    small = []
    for q, tg in zip(panels, tags):
        q = cv2.resize(q, (340, 190))
        cv2.putText(q, tg, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        small.append(q)
    save_img(os.path.join(OUT, "luma_restore.png"), np.hstack(small))
    log("SAVED " + os.path.join(OUT, "luma_restore.png"))
    logf.close()
