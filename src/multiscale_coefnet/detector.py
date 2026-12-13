# 反射剂量检测器（CNN，逐图标量）：输入一张图，输出"该减掉 V̂ 的百分之几"
# 训练见 stage5d_dose_train.py（DoseNet，约 5 万参数）
# 注意：训练用的是 160×160 中心裁剪，推理必须做同样处理，否则尺度错位
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
import torch
from stage5d_dose_train import DoseNet

_W = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\dosenet_last.pth"
_net = None
_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 160


def _get():
    global _net
    if _net is None:
        ck = torch.load(_W, map_location=_dev, weights_only=True)
        net = DoseNet().to(_dev)
        net.load_state_dict(ck["sd"])
        net.eval()
        _net = (net, float(ck["scale"]), float(ck["shift"]))
    return _net


DEAD = 0.126     # 死区：校准后剂量低于训练集标签中位数(0.126)就当作"这张图不需要去面纱"
                 # 依据：训练集里 73% 的图最优剂量≈0，标签中位数正好落在"有反光/没反光"的分界上


def detect_dose(I):
    # I: uint8 BGR -> float 剂量 0~1
    net, scale, shift = _get()
    h, w = I.shape[:2]
    sc = S / min(h, w)                      # 缩放到短边 160 后中心裁剪，和训练一致
    J = cv2.resize(I, (max(S, int(round(w * sc))), max(S, int(round(h * sc)))))
    y0 = (J.shape[0] - S) // 2
    x0 = (J.shape[1] - S) // 2
    J = J[y0:y0 + S, x0:x0 + S]
    x = cv2.cvtColor(J, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(x).permute(2, 0, 1)[None].to(_dev)
    with torch.no_grad():
        a = float(net(t))
    a = a * scale + shift                   # 校准（见 stage5d_dose_train.py）
    a = max(0.0, min(1.0, a))
    return 0.0 if a < DEAD else a


if __name__ == "__main__":
    from tools import read_img
    BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
    for nm in ["val_0001.jpg", "val_0006.jpg", "val_0035.jpg", "val_0062.jpg", "val_0064.jpg", "val_0158.jpg"]:
        I = read_img(os.path.join(BL, nm))
        print(nm, "检测剂量 α = %.3f" % detect_dose(I))
