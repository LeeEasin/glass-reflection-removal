# -*- coding: utf-8 -*-
"""
训练进度监控小窗口

用法：
    python progress_window.py <日志路径> [总epoch数]
例：
    python progress_window.py "C:\\...\\output.log" 45

它只读取日志文件，不干扰训练进程。显示：
  当前 epoch / 总 epoch、进度条、当前 L1、已用时间、预计剩余时间、最近几行输出
训练结束时自动弹出提示。
"""
import os
import re
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox

DEFAULT_LOG = (r"C:\Users\LiYijin\AppData\Roaming\Trae CN\ModularData\ai-agent"
               r"\command-execution\23f8ca0097c19a051297ae384aa0fa61\output.log")

# 日志里的一行形如：  epoch 10/45  L1 6.720  用时 1200s
RE_EPOCH = re.compile(r"epoch\s+(\d+)\s*/\s*(\d+)\s+L1\s+([\d.]+)\s+用时\s+(\d+)s")
# 更细粒度的进度行：  ep 3/45  batch 400/833  L1 6.50  用时 1200s
RE_BATCH = re.compile(r"ep\s+(\d+)\s*/\s*(\d+)\s+batch\s+(\d+)\s*/\s*(\d+)\s+L1\s+([\d.]+)\s+用时\s+(\d+)s")
RE_EVAL = re.compile(r"增益\s*([+-][\d.]+)")
RE_VERIFY = re.compile(r"验证\s+(\d+)\s*/\s*(\d+)")


class Monitor:
    def __init__(self, root, log_path, total_epochs=None):
        self.root = root
        self.log_path = log_path
        self.total_epochs = total_epochs
        self.done_notified = False
        self.last_size = 0
        self.lines = []

        root.title("训练进度监控")
        root.geometry("720x420")
        root.attributes("-topmost", True)          # 置顶，方便边干别的边看

        frm = ttk.Frame(root, padding=14)
        frm.pack(fill="both", expand=True)

        self.lbl_file = ttk.Label(frm, text="", font=("Consolas", 8), foreground="#666")
        self.lbl_file.pack(anchor="w")

        self.lbl_title = ttk.Label(frm, text="加载中…", font=("Microsoft YaHei", 15, "bold"))
        self.lbl_title.pack(anchor="w", pady=(10, 4))

        self.bar = ttk.Progressbar(frm, length=680, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=6)

        self.lbl_stat = ttk.Label(frm, text="", font=("Consolas", 11))
        self.lbl_stat.pack(anchor="w", pady=4)

        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=8)

        self.txt = tk.Text(frm, height=12, font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4",
                           insertbackground="#d4d4d4", relief="flat")
        self.txt.pack(fill="both", expand=True)

        self.lbl_file.config(text=log_path)
        self.refresh()

    def read_new(self):
        """增量读取日志"""
        if not os.path.exists(self.log_path):
            return ""
        size = os.path.getsize(self.log_path)
        if size <= self.last_size:
            return ""
        with open(self.log_path, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(self.last_size)
            data = f.read()
        self.last_size = size
        if data:
            for ln in data.splitlines():
                if ln.strip():
                    self.lines.append(ln.rstrip())
            self.lines = self.lines[-200:]
        return data

    def refresh(self):
        self.read_new()
        text_all = "\n".join(self.lines)

        cur = tot = None
        l1 = elapsed = None
        pct = None
        # 优先用 batch 级进度（更平滑）
        bm = list(RE_BATCH.finditer(text_all))
        if bm:
            ep, tot_e, bi, nb, l1, elapsed = bm[-1].groups()
            ep, tot_e, bi, nb = int(ep), int(tot_e), int(bi), int(nb)
            pct = (ep - 1 + bi / max(nb, 1)) / max(tot_e, 1) * 100
            cur, tot = ep, tot_e
            l1 = float(l1)
            elapsed = int(elapsed)
        else:
            for m in RE_EPOCH.finditer(text_all):
                cur, tot = int(m.group(1)), int(m.group(2))
                l1, elapsed = float(m.group(3)), int(m.group(4))

        # 验证阶段
        vm = list(RE_VERIFY.finditer(text_all))
        verifying = False
        v_prog = 0
        if vm:
            vc, vt = int(vm[-1].group(1)), int(vm[-1].group(2))
            # 如果验证进度落后于最后一条 epoch，说明在验证
            if cur is None or vc < cur or True:
                verifying = vc < vt
                v_prog = vc / max(vt, 1)

        if tot:
            self.total_epochs = tot

        if cur is not None and self.total_epochs:
            if pct is None:
                pct = cur / self.total_epochs * 100
            self.bar["value"] = pct
            self.lbl_title.config(text=f"训练中  epoch {cur} / {self.total_epochs}")
            eta = ""
            if pct > 0.5 and elapsed:
                remain = elapsed / (pct / 100.0) - elapsed
                eta = f"  预计剩余 {int(remain // 60)} 分 {int(remain % 60)} 秒"
            self.lbl_stat.config(
                text=f"进度 {pct:5.1f}%   L1 {l1:.3f}   已用 {elapsed // 60} 分 {elapsed % 60} 秒{eta}"
            )
        elif verifying:
            self.bar["value"] = 100
            self.lbl_title.config(text="训练完成，正在验证…")
        else:
            self.lbl_title.config(text="等待训练输出…")

        # 文本区
        tail = "\n".join(self.lines[-40:])
        if self.txt.get("1.0", "end").strip() != tail.strip():
            self.txt.delete("1.0", "end")
            self.txt.insert("end", tail)
            self.txt.see("end")

        # 完成检测
        if not self.done_notified:
            gm = list(RE_EVAL.finditer(text_all))
            if gm and ("总用时" in text_all or "最终评估" in text_all):
                self.done_notified = True
                self.lbl_title.config(text="✔ 训练与验证全部完成")
                self.bar["value"] = 100
                messagebox.showinfo("训练完成", f"训练已结束\n最后记录的增益：{gm[-1].group(1)} dB")

        self.root.after(2000, self.refresh)


def main():
    log_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LOG
    total = int(sys.argv[2]) if len(sys.argv) > 2 else None
    root = tk.Tk()
    Monitor(root, log_path, total)
    root.mainloop()


if __name__ == "__main__":
    main()