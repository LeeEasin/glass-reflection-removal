# 统一管线入口：Demo 与评测都只调这里，内部配置以后换了只改这一个文件
# strength 滑条：0=保守（交付默认：门控自适应+路由去面纱），1=激进（全局强平滑）
# ----------------------------------------------------------------------------
# 统一管线入口：传统方法的最终交付主干（路线1），界面与评测都只调这里。
# 对外接口：
#   process(I, strength=0.0) -> dict{restored, M, stage2}
#       strength 语义：0=保守档（门控自适应 L0 + 修复 + 按 TAU 门控级联 NN-C 面纱），
#                      1=激进档（全局强平滑 L0），中间值线性插值四组参数。
#   process_safe(I) -> (uint8 图, info)   保底档（见 safe_shift.py）。
#   stylize(I, T, M, style, alpha=0.7, use_mod=True) -> 风格化 uint8。
# 依赖同目录：stage1_jizhun / stage2_zishiying / stage3_xiufu / stage4_fengge /
#             stageB_veil_train(权重 weights/nnC_last.pth) / safe_shift。
# ----------------------------------------------------------------------------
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


# 懒加载 NN-C 面纱网络 VeilNet 并载入 weights/nnC_last.pth；只初始化一次，设备用 _dev。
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


# 用 NN-C 预测全分辨率面纱 V̂（H×W×3，范围约 ±0.5）：先 edge-pad 到 8 的倍数再裁回，避免上/下采样尺寸不一致。
def veil_hat(img):
    net = _get_veilnet()
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    It = torch.from_numpy(Ip.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(_dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V[:h, :w, :]


# 主处理函数：按 strength 走保守/激进/插值三种分支；保守档在 e=mean|V̂(I)|>TAU=0.0137 时再级联一次 NN-C 去残余面纱。返回 dict，含 restored(结果图)、M(反光图)、stage2(抑制后未修复图，可能为空)。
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


# 保底档入口：转调同目录 safe_shift.safe_process，返回 (结果图, 信息字典{c_pred, acted})。
def process_safe(I):
    """
    保底档：只做"要么原样输出、要么整体减 1 灰阶"，保证不劣于输入。
    依据见同目录 safe_shift.py 与开发日志探针65-67：
    按 V̂ 减面纱的方向是错的（V̂ 与真实反射负相关 -0.579），
    全局亮度校正才是唯一没有反效果的操作。
    """
    from safe_shift import safe_process
    return safe_process(I, ret_info=True)


# 风格化输出：先算 T 的风格图 S，再用 Mp=make_Mprime(I,T,M) 与 alpha 组成逐像素权重 w，做 S 与 T 的混合，防止把残留反光固化成笔触。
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
