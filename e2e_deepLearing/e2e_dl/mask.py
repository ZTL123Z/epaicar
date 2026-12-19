# -*- coding: utf-8 -*-
"""透视标定/诊断用的 HSV 车道掩码（黄线 + 红线）。

阈值不再是写死的常量：默认从 <仓库根>/config/hsv.json（HsvConfig）加载，
文件不存在时退回 HsvConfig.default()。可用 datasetsTool/hsv_s.py 在摄像头
实时画面上调好阈值后保存到该文件，calibrate_perspective.py 的自动找线
（c 键）就会用这份阈值。

注意：模型输入不使用掩码——数据集保存整张彩色透视图（BGR），颜色空间
转换留给训练/推理阶段。本模块仅供 calibrate_perspective.py / e2e_dl.calib
等标定工具找车道线。
"""
import os

import cv2
import numpy as np

from .config import HsvConfig

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HSV_CONFIG = os.path.join(_HERE, 'config', 'hsv.json')


def load_hsv_config(path=None):
    """加载阈值配置：默认 config/hsv.json；文件不存在则退回默认值。"""
    if path is None:
        path = DEFAULT_HSV_CONFIG
    if os.path.exists(path):
        return HsvConfig.load(path)
    return HsvConfig.default()


def hsv_arrays(cfg=None):
    """返回六个阈值数组 (yellow_l, yellow_u, red1_l, red1_u, red2_l, red2_u)。
    cfg 须为 HsvConfig；传入其它对象（如旧的 PerspectiveConfig）时忽略，
    改用 config/hsv.json。"""
    if cfg is not None and not isinstance(cfg, HsvConfig):
        cfg = None
    if cfg is None:
        cfg = load_hsv_config()
    return (np.array(cfg.yellow_lower, np.uint8), np.array(cfg.yellow_upper, np.uint8),
            np.array(cfg.red_lower1, np.uint8), np.array(cfg.red_upper1, np.uint8),
            np.array(cfg.red_lower2, np.uint8), np.array(cfg.red_upper2, np.uint8))


def lane_mask(warped_bgr, cfg=None):
    """返回 uint8 单通道 0/255 掩码，尺寸 = warped_bgr 的尺寸。输入为 BGR。
    cfg 传 HsvConfig 指定阈值；None 时从 config/hsv.json 加载（缺文件用
    默认值）；传其它对象（如 PerspectiveConfig，兼容旧调用）时同样忽略。"""
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    yl, yu, rl1, ru1, rl2, ru2 = hsv_arrays(cfg)
    m = cv2.inRange(hsv, yl, yu)
    m = cv2.bitwise_or(m, cv2.inRange(hsv, rl1, ru1))
    m = cv2.bitwise_or(m, cv2.inRange(hsv, rl2, ru2))
    k = np.ones((5, 5), np.uint8)
    m = cv2.erode(m, k, iterations=1)
    m = cv2.dilate(m, k, iterations=1)
    m = cv2.medianBlur(m, 3)
    return m