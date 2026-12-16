# 玻璃反射去除与图像风格转换

数字图像处理课程期末大作业。任务是在 OpenRR-5k 上做单张图像的玻璃反射去除，并对去反射结果做传统风格转换。

## 方法概述

记输入图像为 I、反射层为 R，重建式为 `O = clip(I − R, 0, 255)`，其中

```
R = Σ_{k∈{8,16,32,64}} (α_k + δ_k) · G_k + s · Σ_{k∈{2,4}} δ'_k · G_k
```

`G_k = gray(I) ∗ Gauss(σ_k)` 是第 k 个尺度的高斯基；α_k 为灰度系数（三通道共用），δ_k 为逐通道彩色修正系数，δ'_k 为精细尺度修正系数，s = 0.7。网络只回归这些系数，图像由公式重建。

训练按三阶段增量进行，每阶段只新增一组参数（初始化为 0）并冻结上一阶段参数，因此每一步增益可单独归因：

| 阶段 | 脚本 | 新增参数 | 作用 | 验证集 PSNR |
|---|---|---|---|---|
| 一 | `coefnet_v3_train.py` | α_k，4 个较大尺度（σ=8/16/32/64），灰度，1/64 网格 | 估计反射的粗尺度亮斑与面纱 | 29.065 → 31.511 |
| 二 | `coefnet_v5_train.py`、`coefnet_v5b_train.py` | δ_k，逐通道彩色，1/16 网格 | 修正色偏与减除幅度不足 | 31.511 → 32.365 |
| 三 | `coefnet_v5c_train.py` | δ'_k，σ=2、4 的精细尺度，1/64 网格 | 恢复反射区内的细小纹理 | 32.365 → 32.706 |

表中 PSNR 为 300 张验证图的全图平均：基线 29.065 dB，最终 32.706 dB；强反射子集提升 7.478 dB，SSIM 0.9684。

## 目录结构

```
src/
  multiscale_coefnet/   主方法：三阶段训练（5 个脚本）与第 6 章逐项传统方法实验脚本（6.3~6.15）
    demo/               演示程序与打包配置：app_portable.py、spec、splash.jpg、requirements-demo.txt
  traditional_methods/  第 6 章传统方法主干（6.1/6.2/6.6/6.16）、风格引擎与 Li & Brown 融合/硬路由
    li_brown_fusion/    Li & Brown 路线与融合/路由实验（6.2、6.16）
  未交付/               第三方基线仓库与本地参考代码（不入库）
```

## 环境

```bash
pip install -r src/multiscale_coefnet/requirements-train.txt      # 训练与评测（PyTorch）
pip install -r src/multiscale_coefnet/demo/requirements-demo.txt  # 桌面演示（ONNX Runtime + customtkinter）
```

CPU 可运行，单张 1024×1024 推理约需数秒；有 CUDA 时更快。

## 复现

工作目录为 `src/multiscale_coefnet`：

```bash
python coefnet_v3_train.py     # 阶段一：训练灰度 4 尺度系数 → coefnet_v3.pth
python coefnet_v5_train.py     # 阶段二上：冻结阶段一，训练彩色修正系数 → coefnet_v5_corr.pth
python coefnet_v5b_train.py    # 阶段二续：从 coefnet_v5_corr_ep10.pth 续训 → coefnet_v5b_corr.pth
python coefnet_v5c_train.py    # 阶段三：加入 σ=2,4 精细尺度修正 → coefnet_v5c_thin.pth
python eval_v5c.py 0.7         # 全量评测（精细尺度强度 s=0.7）
```

演示程序在 `src/multiscale_coefnet/demo` 下运行（需要同目录的 `model_v5c.onnx` 与 `splash.jpg`）：

```bash
cd demo
python app_portable.py         # 启动免安装桌面演示程序（打包见同目录 spec）
```

第 6 章传统方法逐项实验脚本与报告的对应关系：

| 报告小节 | 脚本（`src/multiscale_coefnet/`，除非另注） |
|---|---|
| 6.1 Laplacian L0 / 6.2 Li & Brown | `traditional_methods/stage1_jizhun.py`、`traditional_methods/li_brown_fusion/relsmo.py` |
| 6.3 Levin & Weiss 稀疏梯度分配 | `assign_sep.py`（受其启发的一阶软梯度收缩上界） |
| 6.4 暗通道去雾 / 6.5 纯暗通道减法 | `probe_dehaze.py`、`probe_dcp.py` |
| 6.6 低频面纱分解 | `traditional_methods/stageA_miansha.py` |
| 6.7 暗通道高通面纱 | `probe_veil_highpass.py`（依赖 `route4_dcp.py`） |
| 6.8 反射层引导滤波 | `probe_guided_r.py` |
| 6.9 局部对比度恢复 | `probe_contrast_restore.py`、`probe_contrast_gate.py` |
| 6.10 RPCA 低秩分解 | `probe_101_rpca.py` |
| 6.11 Telea 图像修复 | `probe_inpaint_idea.py` |
| 6.12 低频替换 | `probe_lowfreq_replace.py`、`probe_lowfreq_v2.py` |
| 6.13 固定剂量校正 | `probe_global_shift.py`、`probe_fixed_affine.py`、`probe_predict_c.py` |
| 6.14 块级增益与门控 λ | `probe_block_gain.py`、`probe_block_gain2.py`、`fit_block_gain.py` |
| 6.15 反射层色偏与幅度校准 | `probe_95_reflection_calib.py` |
| 6.16 方法一与方法二融合与硬路由 | `traditional_methods/li_brown_fusion/{compare_routes,fuse_routes,oracle_bound}.py`、`traditional_methods/stageB_veil_routed.py` |

上述脚本的实验输出（审计日志）位于 `结果/审计`。

## 数据与权重

- OpenRR-5k 数据集（约 11 GB）未随仓库上传，请从官方渠道获取后放置于 `数据集/OpenRR-5k/extracted`。

## 权重下载

推理所需的三个权重已打包发布在 Release（约 142 MB）：

- https://github.com/LeeEasin/glass-reflection-removal/releases/tag/v1.0

下载 `coefnet_weights_v1.0.zip`，解压后放入 `src/multiscale_coefnet/weights/`，即可运行 `eval_v5c.py` 与第 6 章相关脚本。压缩包内含三个阶段各自的权重，推理时串联使用：`coefnet_v3.pth`（阶段一，α_k）、`coefnet_v5b_corr.pth`（阶段二，δ_k）、`coefnet_v5c_thin.pth`（阶段三，δ'_k）。其余中间检查点未上传，可由训练脚本重新生成。桌面演示程序 `demo/app_portable.py` 使用自带的 ONNX 模型，不依赖这些 `.pth` 权重。

## 说明

本仓库为课程作业的代码快照，只包含源代码与依赖说明；数据集、运行结果与实验报告不在仓库内，预训练权重见上方 Release。
