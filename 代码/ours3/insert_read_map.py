# -*- coding: utf-8 -*-
"""给《文献阅读指南》每篇插入"原文精读位置"表格"""
import re

SRC = r"D:\数字图像处理大作业\反射去除\文献中文翻译\文献阅读指南.md"

MAP = [
("Zhikai Chen", """### 原文精读位置（14 页）

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| I. Introduction | p1 | 只读第 3–6 段：线性组合 `I=T+R` 的问题，以及式 (1) 的由来 |
| II. Related Work | p2 | **可跳过**（本报告第二章已覆盖） |
| III. Screen-Blur Reflection Networks | p3–p6 | **核心**：式 (1) 三个组成部分（衰减项、模糊核、反射估计器）；图 2 的整体框架 |
| IV. Experiments | p6–p11 | 只读 Ablation 小节，看“屏幕-模糊组合”相对线性组合的增益 |
| Discussions on Failure | p11 | 失败案例分析，与本报告的残留现象对照 |
| V. Conclusion | p12 | 结论段 |

**跳过**：p6–p10 的定量对比表（除非要引用具体数字）。

"""),
("Renjie Wan", """### 原文精读位置（9 页）

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1 | 第 2–4 段：为什么需要统一基准 |
| 2. Related Work | p2 | **可跳过** |
| 3. Benchmark Dataset | p3–p5 | 真实数据怎么采集、真值透射层怎么得到 |
| 4. Evaluation | p5–p8 | **核心**：指标定义 + 各方法的失效模式分析（对应我们“强反射子集”的动机） |
| 5. Conclusion | p8 | 结论 |

"""),
("Yu Li, Michael S. Brown", """### 原文精读位置（8 页）

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1 | 问题设定与“相对平滑度”的动机 |
| 2. Related Work | p2 | **可跳过** |
| 3. Layer Separation with Relative Smoothness | p3–p5 | **核心**：长尾/短尾分布正则的构造、IRLS 推导（式 2–6） |
| 4. Experiments | p5–p7 | 只看反射去除实验表与失败案例图 |
| 5. Conclusion / Limitations | p8 | 局限：清晰、强烈反射失效 |

"""),
("Anat Levin, Yair Weiss", """### 原文精读位置（TPAMI 版 12 页）

> 项目中没有该 PDF，可在 `people.csail.mit.edu/alevin/papers/Assisted-Reflections-Levin-Weiss-PAMI.pdf` 下载。

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1–p2 | “分解是严重病态”的说明、用户辅助的问题设定 |
| 3. Separation using user assistance | p3–p4 | 优化目标：用户笔触如何作为约束进入 |
| 4. Sparsity prior | p4–p6 | **核心**：稀疏先验与 IRLS 推导 |
| 5. Results | p6–p8 | 与高斯先验的对比表（说明先验的重要性） |
| 6. Discussion | p8 | 局限：依赖交互 |

"""),
("Arvanitopoulos", """### 原文精读位置（9 页）

> 全文中文翻译见同目录《中文翻译01》，可直接对照。

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1–p2 | 与“层分离”路线的区别：为什么不估计反射层 |
| 3. Proposed method | p4–p5 | **核心**：拉普拉斯数据项 + L0 惩罚的目标函数、半二次分裂的闭式解 |
| 4. Experiments | p5–p7 | 合成与真实数据对比，注意“只能减弱”的现象 |
| 5. Conclusion | p8 | 局限 |

"""),
("YiChang Shih", """### 原文精读位置（CVPR 版 8 页）

> 项目中没有该 PDF，可按文献调研报告里的链接（people.csail.mit.edu/yichangshih/release.zip 附近）下载。

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1 | 鬼影现象的直观描述（图 1） |
| 3. Ghosting Cues | p3–p4 | **核心**：双反射位移的物理模型、位移与玻璃厚度的关系 |
| 4. Optimization | p4–p6 | 目标函数与求解 |
| 5. Experiments | p6–p8 | 运行时间（22 分钟/24 核）与适用条件 |

"""),
("Yu Li, Ming Liu", """### 原文精读位置（16 页）

> 全文中文翻译见同目录《中文翻译03》。

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1–p3 | 为什么先估反射（它更简单、更平滑） |
| 2. Related Work | p3–p4 | 多阶段方法的对比，**可粗读** |
| 3. The Proposed Method | p4–p6 | **核心**：两阶段结构、RAG 引导模块、软部分卷积与掩码损失 |
| 4. Experimental Results | p6–p12 | 只读消融：RAG 模块与掩码损失各自的贡献 |
| 5. Conclusion | p12 | 结论 |

**跳过**：p7–p11 的逐数据集对比表。

"""),
("Chao Li", """### 原文精读位置（10 页）

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| 1. Introduction | p1–p2 | 级联动机；“透射强、反射弱”的互补性 |
| 2. Related Work | p2–p3 | **可跳过** |
| 3. Method | p3–p5 | **核心**：级联结构、LSTM 跨步传递、残差重建损失（式 3–5） |
| 4. Experiments | p5–p8 | 级联步数消融（说明“步数越多越好”） |
| 5. Conclusion | p8 | 结论 |

"""),
("Lingzhi He", """### 原文精读位置（14 页）

> 全文中文翻译见同目录《中文翻译02》。

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| I. Introduction | p1–p2 | 物理推导：照度 → 反射强度（式 1–3） |
| II. Related Works | p2–p3 | **可跳过** |
| III. Proposed Method | p3–p6 | **核心**：强度图生成、双流 JLM、梯度先验 |
| IV. Experiments | p6–p12 | 只看强反射子集的对比表 |
| V. Conclusion | p12 | 结论 |

"""),
("Tao Yan", """### 原文精读位置（13 页）

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| I. Introduction | p1–p2 | 反射尺度差异的观察（图 1） |
| II. Related Works | p3 | **可跳过** |
| III. Our MRDNet | p4–p6 | **核心**：多尺度反射检测器、MRTR 恢复模块 |
| IV. PRGR Dataset | p6–p8 | 合成数据集构建，**粗读** |
| V. Experiments | p8–p11 | 多尺度消融（几个尺度各自的作用） |
| VI. Conclusion | p11 | 结论 |

"""),
("CVPR 2026 Workshops", """### 原文精读位置（报告约 10 页）

| 章节 | 页码 | 重点看什么 |
|---|---|---|
| Sec. 2.2 OpenRR-5k Dataset | p2–p3 | 数据集统计与划分（对应我们的数据分布分析） |
| Sec. 2.4 Evaluation Metrics | p3 | 官方指标定义（PSNR/SSIM/LPIPS/DISTS） |
| Sec. 2.5 Final Ranking | p4 | 排名表 |
| **Sec. 4.1 RRay** | p4–p5 | **核心**：冠军两阶段结构 RdNafNet |
| Sec. 5 Comparison | p8 | 与生成式方法的对比 |

**跳过**：其余队伍的方法细节（除非要写“相关工作”的广度）。

"""),
]


def main():
    md = open(SRC, encoding="utf-8").read()
    blocks = md.split("\n# 第 ")
    out = [blocks[0]]
    hit = 0
    for blk in blocks[1:]:
        for key, text in MAP:
            if key in blk:
                for marker in ("### 摘要（全译）", "### 摘要（译述）", "### 概述（节选翻译）"):
                    if marker in blk:
                        blk = blk.replace(marker, text + marker, 1)
                        hit += 1
                        break
                break
        out.append(blk)
    open(SRC, "w", encoding="utf-8").write("\n# 第 ".join(out))
    print("插入章节数", hit, "/", len(MAP))


if __name__ == "__main__":
    main()
