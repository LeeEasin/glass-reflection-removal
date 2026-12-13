# 统一管线入口：Demo 与评测都只调这里，内部配置以后换了只改这一个文件
# strength 滑条：0=保守（交付默认：门控自适应+路由去面纱），1=激进（全局强平滑）
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np
import torch
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage1_jizhun import laplacian_l0
from stage3_xiufu import xiufu
import stage4_fengge as F4

TAU = 0.0137
_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_veilnet = None


def _get_veilnet():
    global _veilnet
    if _veilnet is None:
        from stageB_veil_train import VeilNet
        _veilnet = VeilNet().to(_dev)
        _veilnet.load_state_dict(torch.load(
            os.path.join(_HERE, "weights", "nnC_last.pth"),
            map_location=_dev, weights_only=True))
        _veilnet.eval()
    return _veilnet


def veil_hat(img):
    net = _get_veilnet()
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    It = torch.from_numpy(Ip.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(_dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V[:h, :w, :]


def process(I, strength=0.0):
    # 返回 dict：复原图 + 中间量（M 热图、抑制后未修复图），供界面展示
    M = make_M(I)
    s2 = None                     # 激进档不走阶段2，这里先占位（探针39）
    if strength <= 0.02:
        s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
        A = xiufu(s2, M)
        if float(np.abs(veil_hat(I)).mean()) > TAU:
            V2 = veil_hat(A)
            A = np.clip(A.astype(np.float32) - V2 * 255, 0, 255).astype(np.uint8)
    elif strength >= 0.98:
        A, _ = laplacian_l0(I, 0.002, eps_pix=0.0)
    else:
        # 中间档：参数线性插值（gate/eps/lam/beta），保守与激进之间连续过渡
        gate = 0.05 + strength * 0.25
        eps = 0.1 * (1 - strength) + 0.01 * strength
        lam = 0.001 + strength * 0.001
        beta = 1.0 + 2.0 * strength
        s2, _ = laplacian_l0_zishiying(I, lam, M, beta, eps_pix=eps, gate=gate,
                                       use_reanchor=(strength > 0.5))
        A = xiufu(s2, M)
    return {"restored": A, "M": M, "stage2": s2}


def process_safe(I):
    """
    保底档：只做"要么原样输出、要么整体减 1 灰阶"，保证不劣于输入。
    依据见 src/multiscale_coefnet/safe_shift.py 与开发日志探针65-67：
    按 V̂ 减面纱的方向是错的（V̂ 与真实反射负相关 -0.579），
    全局亮度校正才是唯一没有反效果的操作。
    """
    sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "multiscale_coefnet"))
    from safe_shift import safe_process
    return safe_process(I, ret_info=True)


def stylize(I, T, M, style, alpha=0.7, use_mod=True):
    # I 只用于算 M'（残差风险图）；T 为复原图；M 为置信图
    fn = dict(F4.FENGGES)[style]
    S = fn(T)
    if not use_mod:
        return S
    Mp = F4.make_Mprime(I, T, M)
    w = (alpha * Mp)[:, :, None]
    out = S.astype(np.float64) * (1 - w) + T.astype(np.float64) * w
    return np.clip(out, 0, 255).astype(np.uint8)
