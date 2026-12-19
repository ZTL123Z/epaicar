"""透视标定的纯计算部分：从一帧自动提议源点、测量车道半宽与消失点。

移植自 e2e 的 e2e_preprocess/calib.py（依赖改为 e2e_dl）。
"""
import cv2
import numpy as np

from .align import _bottom_blobs, _vanishing_y, _split_left_right
from .geometry import build_homography, warp
from .mask import lane_mask


def to_original_coords(pt, scale_x, scale_y):
    """把显示窗口里的点击坐标按 (scale_x, scale_y) = (orig/disp) 映射回原图坐标。"""
    return (float(pt[0]) * float(scale_x), float(pt[1]) * float(scale_y))


def _line_x_at(line, y):
    """过两点的直线在行 y 处的 x；水平线返回 None。"""
    (x1, y1), (x2, y2) = line
    if abs(y2 - y1) < 1e-9:
        return None
    return x1 + (x2 - x1) * (float(y) - y1) / (float(y2) - y1)


def points_from_two_lines(line_a, line_b, frame_w, frame_h, top_y):
    """由左右两条线（各两点，原图像素坐标）生成 4 个归一化源点。

    两条线分别与底行 (frame_h-1) 和 top_y*frame_h 行求交，再以两行车道中心的平均为中心、
    各行宽度的一半为半宽重建左右点 -> 上下行完全等高、左右严格对称，warp 后车道线必为竖直。
    返回顺序与 PerspectiveConfig 一致：左下、左上、右上、右下（归一化 0..1）。
    """
    top_y = min(0.6, max(0.05, float(top_y)))
    y_b, y_t = float(frame_h) - 1.0, top_y * float(frame_h)
    xs = {}
    for line in (line_a, line_b):
        xb, xt = _line_x_at(line, y_b), _line_x_at(line, y_t)
        if xb is None or xt is None:
            raise ValueError('车道线不能是水平的')
        xs[id(line)] = (xb, xt)
    (a_b, a_t), (b_b, b_t) = list(xs.values())
    if a_t > b_t:
        a_b, a_t, b_b, b_t = b_b, b_t, a_b, a_t
    c_b, c_t = (a_b + b_b) / 2.0, (a_t + b_t) / 2.0
    c = (c_b + c_t) / 2.0
    h_b, h_t = (b_b - a_b) / 2.0, (b_t - a_t) / 2.0
    if h_b <= 0 or h_t <= 0:
        raise ValueError('两条车道线交叉或重合，请重新点击')
    pts = [(c - h_b, y_b), (c - h_t, y_t), (c + h_t, y_t), (c + h_b, y_b)]
    return [[x / float(frame_w), y / float(frame_h)] for x, y in pts]


def refine_line_with_mask(frame_bgr, cfg, line, band_px=12, min_pixels=20):
    """用原图 HSV 掩码重新拟合车道线：取距 line +-band_px 内的掩码像素做 cv2.fitLine。

    返回与 line 同样两端 y 的新两点 (p_bottom, p_top)；像素不足时返回 None（调用方静默跳过）。
    """
    mask = lane_mask(frame_bgr, cfg)
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None
    (x1, y1), (x2, y2) = line
    dx, dy = x2 - x1, y2 - y1
    norm = float(np.hypot(dx, dy))
    if norm < 1e-9:
        return None
    dist = np.abs((xs - x1) * dy - (ys - y1) * dx) / norm
    sel = dist <= band_px
    if int(sel.sum()) < min_pixels:
        return None
    pts = np.column_stack([xs[sel], ys[sel]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    if abs(vy) < 1e-6:
        return None
    k = vx / vy  # x = x0 + k (y - y0)
    y_lo, y_hi = max(y1, y2), min(y1, y2)
    return ((float(x0 + k * (y_lo - y0)), float(y_lo)), (float(x0 + k * (y_hi - y0)), float(y_hi)))


def measure_lane(mask):
    """返回 (lane_half_width, vanishing_y)，单位为输出图像像素。"""
    h, w = mask.shape
    blobs = _bottom_blobs(mask)
    if len(blobs) >= 2:
        hw = (blobs[-1] - blobs[0]) / 2.0
    elif len(blobs) == 1:
        c = blobs[0]
        hw = (w / 2.0 - c) if c < w / 2.0 else (c - w / 2.0)
    else:
        hw = 0.0
    vy = _vanishing_y(mask)
    return float(hw), float(vy if vy is not None else 0.0)


def _line_xs_at(mask, x_bottom):
    """对底部经过 x_bottom 的那条线做 fitLine，返回 (x at bottom row, x at top row)。"""
    left, right = _split_left_right(mask)
    cands = [p for p in (left, right) if p is not None and len(p) >= 10]
    if not cands:
        return None
    pts = min(cands, key=lambda p: abs(p[-1, 0] - x_bottom))
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    if abs(vy) < 1e-6:
        return None
    k = vx / vy
    h = mask.shape[0]
    return (x0 + k * (float(h) - y0), x0 + k * (0 - y0))  # x at y=H (bottom edge), x at y=0


def propose_points(frame_bgr, cfg):
    """用当前 cfg 做一次 warp，从掩码里的两条车道线外推出新的 4 个源点（归一化）。

    顺序：左下、左上、右上、右下。
    """
    h, w = frame_bgr.shape[:2]
    M = build_homography(cfg, w, h)
    mask = lane_mask(warp(frame_bgr, M, cfg.out_size), cfg)
    mh, mw = mask.shape
    blobs = _bottom_blobs(mask)
    if len(blobs) < 2:
        raise RuntimeError('need two lane lines in view to propose points, got %d' % len(blobs))
    lb = _line_xs_at(mask, blobs[0])
    rb = _line_xs_at(mask, blobs[-1])
    if lb is None or rb is None:
        raise RuntimeError('could not fit lane lines')
    # dst y=1.0 对应输出图像底边 y=H（不是最后一行 H-1）
    out_pts = np.float32([[[lb[0], float(mh)]], [[lb[1], 0]], [[rb[1], 0]], [[rb[0], float(mh)]]])
    src = cv2.perspectiveTransform(out_pts, np.linalg.inv(M)).reshape(-1, 2)
    return [[float(x) / w, float(y) / h] for x, y in src]
