# Demo 界面（Gradio）：作业要求"可视化界面 + 输入输出各占50% + 摄像头加分"
# v2：暗通道去面纱 + 剂量（自动检测/滑条）+ 亮度复原 + 四风格
# 用法：D:\conda_envs\picture_process\python.exe demo_app.py ，浏览器开 http://127.0.0.1:7860
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
import gradio as gr
from tools import calc_psnr, calc_ssim, read_img
import pipeline_entry as PE
from pipeline_v3 import restore_v3, gate_prob

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
DATASET_NAMES = sorted(os.listdir(BL))


def heat(x, vmax=1.0):
    # 0~vmax 的浮点图转彩色热图（看反射光/剂量分布）
    u8 = (np.clip(x / vmax, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)


def kappa(O, I, T):
    # 反射残余比例（需要真值，只在选了数据集样本时显示）
    D = I.astype(np.float32) - T.astype(np.float32)
    d = O.astype(np.float32) - T.astype(np.float32)
    return float((d * D).sum() / ((D * D).sum() + 1e-9))


def run(img, ds_name, mode, strength, style, use_mod):
    if ds_name != "（用上传/摄像头图）":
        img = read_img(os.path.join(BL, ds_name))
    if img is None:
        return [None] * 5 + ["请先提供图像"]
    if mode == "关闭":
        m = 0.0
    elif mode == "强制":
        m = float(strength)
    else:
        m = None                                  # 自动：交给 CNN 开关
    out = restore_v3(img, m=m, auto=(mode == "自动"))
    T = out["restored"]
    t = out["t"]
    M = PE.make_M(img) if hasattr(PE, "make_M") else np.zeros(t.shape, np.float32)
    S = PE.stylize(img, T, M, style, use_mod=bool(use_mod)) if style != "无" else T
    if mode == "自动":
        p, tau = gate_prob(img)
        msg = "自动判断：p=%.2f（阈值 %.2f）→ %s" % (p, tau, "执行去面纱" if out["m"] > 0 else "保持原图")
    else:
        msg = "模式=%s，强度 m=%.2f" % (mode, out["m"])
    if ds_name != "（用上传/摄像头图）":
        g = read_img(os.path.join(GT, ds_name))
        msg += "\nPSNR=%.2f  SSIM=%.4f  反射残余 κ=%.2f（对真值）" % (
            calc_psnr(T, g), calc_ssim(T, g), kappa(T, img, g))
    return img, heat(1.0 - t, 1.0), T, S, msg


with gr.Blocks(title="玻璃反射去除与图像风格转换") as demo:
    gr.Markdown("# 玻璃反射去除与图像风格转换\n"
                "暗通道估计面纱 → 去雾式复原（除法公式，保住对比度）→ CNN 判断该不该去 → 四风格迁移")
    with gr.Row():
        with gr.Column(scale=1):
            src = gr.Image(sources=["upload", "webcam"], type="numpy", label="上传或摄像头")
            ds = gr.Dropdown(["（用上传/摄像头图）"] + DATASET_NAMES,
                             value="（用上传/摄像头图）", label="或选数据集样本(val_300，可看指标)")
            auto = gr.Radio(["自动", "强制", "关闭"], value="自动",
                            label="去面纱模式（自动=CNN 判断该不该去）")
            dose = gr.Slider(0, 1, value=0.8, step=0.05, label="强制模式下的强度 m")
            style = gr.Dropdown(["无", "youhua", "manhua", "shuimo", "saibo"], value="youhua", label="风格")
            use_mod = gr.Checkbox(True, label="置信调制（防残留固化）")
            btn = gr.Button("处理", variant="primary")
        with gr.Column(scale=2):
            o_in = gr.Image(label="输入")
            o_v = gr.Image(label="面纱强度图 1−t（越红=面纱越重）")
            o_t = gr.Image(label="复原图")
            o_s = gr.Image(label="风格化输出")
            o_msg = gr.Textbox(label="状态/指标")
    btn.click(run, inputs=[src, ds, auto, dose, style, use_mod],
              outputs=[o_in, o_v, o_t, o_s, o_msg])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
