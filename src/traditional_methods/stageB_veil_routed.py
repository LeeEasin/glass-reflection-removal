# 路由版面纱组合：e = mean|V̂(I)| 作开关
#   e 小（弱/无反光）-> 解析管线（不碰它）
#   e 大（强面纱）  -> 解析管线 + NN-C 级联去残余面纱
# 阈值 tau 用训练集真值能量 e_gt=mean|lowpass(R)| 的分位数定（不碰测试集标签）
# ----------------------------------------------------------------------------
# 路由版面纱组合（报告 6.16 的硬路由）：
#   e = mean|V̂(I)| 作为开关量：
#     e <= tau：只用解析管线（路线1 主干），不做二次去面纱；
#     e >  tau：解析管线输出 A 再用 NN-C 估计一次 V̂(A) 并减去，去残余面纱。
# 阈值标定：训练集抽 200 张，真值能量 e_gt=mean|GaussianBlur(R,16)|，
#   取其上四分位定义为“有面纱”标签；在 e_pred 的 50~95 分位候选阈值中
#   选二分类准确率最高者为 tau（不碰验证集标签）。
# 验证：val_300 的 weak(前6张)/strong(|I-T|能量最大6张) 打印
#   输入 / 解析 / 路由 三档 PSNR。
# 注意：模块加载时立即载入权重并执行阈值标定（脚本式写法，不是纯函数库）。
# ----------------------------------------------------------------------------
import os
import random
import numpy as np
import cv2
import torch
from tools import read_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stageA_miansha import strong_subset
from stageB_veil_train import VeilNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
VB = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
VG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = VeilNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnC_last.pth",
                               map_location=dev, weights_only=True))
net.eval()


# NN-C 推理全分辨率面纱 V̂：pad 到 8 的倍数后前向，再裁回 H×W×3。
def veil_hat(img):
    # 全分辨率推理时奇数尺寸会在下采样处对不齐（训练只用256裁剪没暴露），
    # 先 pad 到 8 的倍数再裁回
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    It = torch.from_numpy(Ip.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V[:h, :w, :]


# 解析管线主干：make_M → 自适应 L0(0.001, beta 1.0, eps 0.1, gate 0.05) → xiufu，返回路线1 结果。
def analytic(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


# 浮点图裁剪到 [0,255] 并转 uint8。
def to_u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# 1) 训练集上同时算 e_gt（真值分组）与 e_pred（网络输出），用 e_pred 标定阈值
#    （e_gt 与 e_pred 尺度不同，不能直接拿 e_gt 分位数当 tau）
random.seed(0)
tr = sorted(os.listdir(BL))
random.shuffle(tr)
eg, ep = [], []
for nm in tr[:200]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    R = I.astype(np.float32) / 255.0 - T.astype(np.float32) / 255.0
    V = cv2.GaussianBlur(R, (0, 0), 16.0)
    eg.append(np.abs(V).mean())
    ep.append(float(np.abs(veil_hat(I)).mean()))
eg, ep = np.array(eg), np.array(ep)
lab = eg > np.percentile(eg, 75)          # 真值"有面纱"组（训练集内部定义）
# 扫 e_pred 阈值取分组准确率最高者
cands = np.percentile(ep, np.arange(50, 96, 5))
accs = [((ep > c) == lab).mean() for c in cands]
tau = float(cands[int(np.argmax(accs))])
print("标定: 最佳tau=%.4f 分组准确率=%.2f (e_pred p50=%.4f p90=%.4f)" %
      (tau, max(accs), np.percentile(ep, 50), np.percentile(ep, 90)), flush=True)

# 2) 验证集两子集：e_pred 分布 + 路由结果
names = sorted(os.listdir(VB))
for tag, sub in [("weak", names[:6]), ("strong", strong_subset(names))]:
    acc = {"in": [], "ana": [], "routed": [], "e": []}
    for nm in sub:
        I = read_img(os.path.join(VB, nm))
        T = read_img(os.path.join(VG, nm))
        A = analytic(I)
        V1 = veil_hat(I)
        e = float(np.abs(V1).mean())
        if e > tau:
            V2 = veil_hat(A)
            R_out = to_u8(A.astype(np.float32) - V2 * 255)
        else:
            R_out = A
        acc["in"].append(calc_psnr(I, T))
        acc["ana"].append(calc_psnr(A, T))
        acc["routed"].append(calc_psnr(R_out, T))
        acc["e"].append(e)
    m = {k: np.mean(v) for k, v in acc.items()}
    print("%s: e_pred=%s | 输入=%.2f 解析=%.2f 路由=%.2f" %
          (tag, ["%.3f" % x for x in acc["e"]], m["in"], m["ana"], m["routed"]), flush=True)
print("ROUTED DONE", flush=True)
