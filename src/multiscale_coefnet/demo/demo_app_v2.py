# -*- coding: utf-8 -*-
"""
玻璃反射去除与风格转换 —— 可视化 Demo

功能：
  1. 上传图片 / 摄像头拍照
  2. 可直接在图上涂抹反射区（人工交互，绕过"自动定位不可行"的难点）
  3. 去反射管线（v5b）：v3 网络估灰阶反射层 + 彩色修正网络（12 通道，1/16 网格）
     → 传统减法 O = I − R̂
  4. 显示反射层估计 R̂（越亮=反射越强）
  5. 风格转换（油画/漫画/水墨/赛博）

启动：python demo_app_v2.py
浏览器打开 http://127.0.0.1:7860
"""
import os
import sys
import numpy as np
import cv2
import torch
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)                  # multiscale_coefnet：训练/权重与兄弟目录
sys.path.insert(0, HERE)
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(os.path.dirname(SRC), "traditional_methods"))

from coefnet_v3_train import DEV
from coefnet_v5c_train import CoefNetV5C, multiscale6
import stage4_fengge as F4

WEIGHTS = os.path.join(SRC, "weights")
W_THIN = os.path.join(WEIGHTS, "coefnet_v5c_thin.pth")
W_BASE = os.path.join(WEIGHTS, "coefnet_v5b_corr.pth")
W_V3 = os.path.join(WEIGHTS, "coefnet_v3.pth")
S_DEFAULT = 0.7          # 锐基默认强度（全量最优且误伤最少）

_net = None


def check_weights():
    """缺权重时给出明确提示，而不是抛 torch 的加载错误"""
    need = {"v3 骨干": W_V3, "v5b 彩色修正": W_BASE, "v5c 锐基修正": W_THIN}
    missing = [f"{k}：{v}" for k, v in need.items() if not os.path.exists(v)]
    if missing:
        raise FileNotFoundError(
            "缺少模型权重文件（请把 weights/ 目录一起拷贝）：\n  " + "\n  ".join(missing))


def get_net():
    """懒加载 v5c：v5b 基础反射层 + 锐基（σ=2,4）修正"""
    global _net
    if _net is None:
        check_weights()
        net = CoefNetV5C().to(DEV)
        net.thin.load_state_dict(torch.load(W_THIN, map_location=DEV, weights_only=True))
        net.eval()
        _net = net
    return _net


def infer_R(I_bgr, s=S_DEFAULT):
    """返回 (R_color, R_base)

    R_color = R_base（v5b）+ s × 锐基修正
    s=0 等于 v5b，0.7 为默认，1 为最强
    """
    net = get_net()
    If = I_bgr.astype(np.float32)
    h, w = If.shape[:2]
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis6 = multiscale6(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis6[None]).float().to(DEV)
    with torch.no_grad():
        Rb = net.base(X, Bs[:, 2:].contiguous())          # v5b 的基础反射层
        d = net.thin(X)
        du = torch.nn.functional.interpolate(d, size=(h, w), mode="bilinear",
                                             align_corners=False)
        du = du.view(1, 3, 2, h, w)
        Rt = (du * Bs[:, None, :2]).sum(2)                # 锐基修正
    R = (Rb + s * Rt)[0].permute(1, 2, 0).cpu().numpy()
    Rbase = Rb[0].permute(1, 2, 0).cpu().numpy()
    return R, Rbase


def make_heat(R):
    """反射层可视化：越亮越红表示反射越强（R 可为 3 通道）"""
    if R.ndim == 3:
        R = np.abs(R).mean(2)
    h = np.clip(R * 5, 0, 40)
    h = (h / 40 * 255).astype(np.uint8)
    h = cv2.applyColorMap(h, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(h, cv2.COLOR_BGR2RGB)


def process(sketch, strength, mode):
    """主处理函数"""
    if sketch is None:
        return None, None, "请先上传图片或拍照"

    # gradio 的 sketch 返回 dict（含 image 和 mask），普通图片返回数组
    if isinstance(sketch, dict):
        img_rgb = sketch.get("image")
        mask = sketch.get("mask")
    else:
        img_rgb = sketch
        mask = None
    if img_rgb is None:
        return None, None, "请先上传图片或拍照"

    I = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    if mode == "关闭":
        return img_rgb, make_heat(np.zeros(I.shape[:2], np.float32)), "已关闭处理，输出 = 输入"

    # v5c：v5b 反射层 + strength × 锐基修正
    Rc, Rbase = infer_R(I, strength)
    used_mask = False

    # 手动涂抹区：只放大"锐基修正部分"（历史证明放大整体减除有害）
    if mode == "手动涂抹区加强" and mask is not None:
        m = (mask > 128).astype(np.float32)
        if m.sum() > 0:
            used_mask = True
            m = cv2.GaussianBlur(m, (0, 0), 5)                  # 软化边界
            Rc = Rbase + (Rc - Rbase) * (1.0 + 2.0 * m[:, :, None])

    O = np.clip(I.astype(np.float32) - Rc, 0, 255)
    out = O.astype(np.uint8)

    p95 = float(np.percentile(np.abs(Rc).mean(2), 95))
    txt = (f"**反射层 R̂**：均值 {np.abs(Rc).mean():.2f} 灰阶，95 分位 {p95:.1f}\n\n"
           f"**去反射强度**：{strength:.2f}（0 = 保守，0.7 = 推荐，1 = 最强）\n\n"
           f"**手动涂抹区**：{'已使用（局部加强锐基修正）' if used_mask else '未使用'}")
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), make_heat(Rc), txt


def style_transfer(img_rgb, style_name):
    """风格转换：先按 v5c（默认强度）去反射，再风格化"""
    if img_rgb is None:
        return None
    I = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    Rc, _ = infer_R(I, S_DEFAULT)
    O = np.clip(I.astype(np.float32) - Rc, 0, 255).astype(np.uint8)
    fn = dict(F4.FENGGES)[style_name]
    S = fn(O)
    return cv2.cvtColor(S, cv2.COLOR_BGR2RGB)


def build_ui():
    with gr.Blocks(title="玻璃反射去除与风格转换") as demo:
        gr.Markdown(
            "# 玻璃反射去除与风格转换\n"
            "**用法**：上传图片或拍照 → 选择模式 → 点击处理。\n\n"
            "**方法**：网络估计反射层 R̂（6 个传统高斯基重建），再做减法 O = I − R̂。\n"
            "去反射强度：0 = 保守，0.7 = 推荐，1 = 最强。\n\n"
            "如果自动结果不理想，选「手动涂抹区加强」，涂抹反射区域后会在该区域加强锐基修正。"
        )

        with gr.Tab("反射去除"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Sketchpad(
                        label="输入（可按住鼠标在反光区域涂抹）",
                        sources=["upload", "webcam"],
                        type="numpy",
                        height=420,
                    )
                    strength = gr.Slider(0.0, 1.0, value=0.7, step=0.05,
                                         label="去反射强度（推荐 0.7）")
                    with gr.Accordion("去反射强度是什么？点开看说明", open=False):
                        gr.Markdown(
                            "它控制去反射的力度，数值越大，反光压得越狠。\n\n"
                            "- **0（保守）**：几乎不处理，适合本来就很干净的照片，反射可能残留；\n"
                            "- **0.7（推荐）**：默认值，效果和误伤的平衡最好；\n"
                            "- **1.0（强力）**：反光压得最狠，但干净的画面也可能被“减多”。\n\n"
                            "建议：反射明显就调大，画面本来很干净就调小。"
                            "实测 0.7 和 1.0 的总分几乎一样，但 1.0 会让更多图变差（37 张 → 52 张）。")
                    mode = gr.Radio(["自动", "手动涂抹区加强", "关闭"],
                                    value="自动", label="模式")
                    btn = gr.Button("开始处理", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(label="处理结果", type="numpy", height=420)
                    out_heat = gr.Image(label="反射层估计 R̂（越亮=反射越强）",
                                        type="numpy", height=260)
                    info = gr.Markdown("等待处理…")
            btn.click(process, inputs=[inp, strength, mode],
                      outputs=[out_img, out_heat, info])

        with gr.Tab("风格转换"):
            gr.Markdown("先自动去除反射，再叠加风格化效果。")
            with gr.Row():
                with gr.Column():
                    sin = gr.Image(label="输入", sources=["upload", "webcam"],
                                   type="numpy", height=420)
                    ssty = gr.Radio([n for n, _ in F4.FENGGES],
                                    value="youhua", label="风格")
                    sbtn = gr.Button("转换", variant="primary")
                with gr.Column():
                    sout = gr.Image(label="结果", type="numpy", height=420)
            sbtn.click(style_transfer, inputs=[sin, ssty], outputs=[sout])

        gr.Markdown(
            "---\n"
            "**算法说明**：网络（ResNet18 + 传统多尺度高斯基）估计反射层 R̂，"
            "再按 `输出 = 输入 − R̂` 去反射；"
            "对反射较强的图额外做一次局部对比度恢复（除法型，针对反射造成的雾化）。"
        )
    return demo


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="玻璃反射去除与风格转换 Demo")
    ap.add_argument("--host", default="127.0.0.1",
                    help="监听地址；填 0.0.0.0 可让同一局域网的其他电脑访问")
    ap.add_argument("--port", type=int, default=7860, help="端口，默认 7860")
    ap.add_argument("--share", action="store_true",
                    help="生成 Gradio 临时公网链接（需要能联网）")
    args = ap.parse_args()
    app = build_ui()
    app.launch(server_name=args.host, server_port=args.port, share=args.share)