# -*- coding: utf-8 -*-
"""对 app_portable 里的赛博朋克风格出对比图（调参用，不参与打包）"""
import os
import sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from app_portable import fengge_saibo  # noqa: E402

SRC = r"D:\数字图像处理大作业\反射去除\风格转换样例"
OUT = os.path.join(HERE, "saibo_check")
FONT = cv2.FONT_HERSHEY_SIMPLEX


def rd(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def wr(p, img):
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(p)


def tag(img, t):
    img = img.copy()
    tw = cv2.getTextSize(t, FONT, 0.7, 2)[0][0]
    cv2.rectangle(img, (0, 0), (tw + 16, 36), (15, 15, 15), -1)
    cv2.putText(img, t, (8, 26), FONT, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, src, ref in [("stone", os.path.join(SRC, "石头", "原图.jpg"),
                            os.path.join(SRC, "石头", "赛博朋克.jpg")),
                           ("bridge", os.path.join(SRC, "桥", "桥.jpg"),
                            os.path.join(SRC, "桥", "赛博朋克.jpg"))]:
        img = rd(src)
        res = fengge_saibo(img)
        panels = [tag(img, "ORIGINAL"), tag(res, "OUR CYBERPUNK")]
        if os.path.exists(ref):
            r = rd(ref)
            r = cv2.resize(r, (img.shape[1], img.shape[0]))
            panels.append(tag(r, "REFERENCE"))
        wr(os.path.join(OUT, f"{name}_cmp.png"),
           cv2.resize(np.hstack(panels), None, fx=0.5, fy=0.5))
        print(f"{name}: {img.shape[1]}x{img.shape[0]} done")
    print("输出:", OUT)


if __name__ == "__main__":
    main()
