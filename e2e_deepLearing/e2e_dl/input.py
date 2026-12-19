# -*- coding: utf-8 -*-
"""训练与推理共用的输入张量化（两端一致的关键）。

老 e2e 能跑直线的配方: 透视彩色小图 -> BGR2HSV -> /255 -> CHW。
训练(modelsTool/train.py)与车端推理节点(car_line.py)都必须调用这里的同一个
to_input()，且用同一个 mode —— 避免 e2e 老项目里「训练喂掩码、实车喂彩图」
那类预处理不一致问题。
"""

import cv2
import numpy as np

INPUT_MODES = ('hsv', 'color', 'mask')
INPUT_HEIGHT, INPUT_WIDTH = 120, 160


def to_input(img, mode='hsv'):
    """BGR 帧 / 灰度图 -> float32 (3, 120, 160)，取值 0..1。

    mode:
      hsv   老 e2e 链路配方（默认）: BGR -> HSV 全通道
      color 原始 BGR 三通道
      mask  二值图（单通道，或三通道同值），DeepLearning_Car_Demo 的输入风格
    """
    if img is None:
        raise ValueError('img 为 None')
    if mode not in INPUT_MODES:
        raise ValueError('未知输入模式 %r，可选 %s' % (mode, INPUT_MODES))

    if mode == 'mask' and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError('期望 (H, W, 3) 图像，收到 shape=%r' % (img.shape,))
    if mode == 'hsv':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    if img.shape[0] != INPUT_HEIGHT or img.shape[1] != INPUT_WIDTH:
        img = cv2.resize(img, (INPUT_WIDTH, INPUT_HEIGHT),
                         interpolation=cv2.INTER_AREA)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return np.ascontiguousarray(arr)