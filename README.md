# 玻璃反射去除与图像风格转换

数字图像处理课程期末大作业。任务是在 OpenRR-5k 上做单张图像的玻璃反射去除，并对去反射结果做传统风格转换。

方法不是让网络直接输出图像，而是把反射层表示为多尺度高斯基的线性组合，网络只估计逐位置、逐尺度的系数，再由公式重建并做减法。训练分三阶段增量进行：新增参数初始化为 0、上一阶段参数冻结，保证每一步改进可归因。

在 300 张验证图上，PSNR 由 29.065 dB 提升到 32.706 dB（+3.642），强反射子集提升 7.478 dB，SSIM 0.9684。

## 目录结构

```
src/
  multiscale_coefnet/   主方法：多尺度系数网络训练、评测、探针与演示程序
  li_brown_fusion/      Li & Brown 路线与两种方法的融合/硬路由实验
  traditional_methods/  第 6 章 12 类传统方法与风格转换实现
  未交付/               第三方基线仓库与本地参考代码（不入库）
```

## 环境

```bash
pip install -r src/multiscale_coefnet/requirements-demo.txt
```

CPU 可运行，单张 1024×1024 推理约需数秒；有 CUDA 时更快。

## 复现

工作目录为 `src/multiscale_coefnet`：

```bash
python coefnet_v3_train.py     # 第一阶段
python coefnet_v5_train.py     # 第二阶段
python coefnet_v5b_train.py    # 续训第二阶段
python coefnet_v5c_train.py    # 第三阶段（精细尺度修正）
python eval_v5c.py 0.7         # 全量评测并输出对比图
python demo_app_v2.py          # 启动演示程序
```

评测与消融的中间数据、审计日志由 `probe_*.py` / `audit_*.py` 生成，输出位于 `结果/审计`。

## 数据与权重

- OpenRR-5k 数据集（约 11 GB）未随仓库上传，请从官方渠道获取后放置于 `数据集/OpenRR-5k/extracted`。

## 权重下载

推理所需的三个权重已打包发布在 Release（约 142 MB）：

- https://github.com/LeeEasin/glass-reflection-removal/releases/tag/v1.0

下载 `coefnet_weights_v1.0.zip`，解压后放入 `src/multiscale_coefnet/weights/`，即可运行 `demo_app_v2.py` 与 `eval_v5c.py`。压缩包内含 `coefnet_v3.pth`（阶段一）、`coefnet_v5b_corr.pth`（阶段二）、`coefnet_v5c_thin.pth`（阶段三）；其余中间检查点未上传，可由训练脚本重新生成。

## 说明

本仓库为课程作业的代码快照，只包含源代码与依赖说明；数据集、权重、运行结果与实验报告不在仓库内。
