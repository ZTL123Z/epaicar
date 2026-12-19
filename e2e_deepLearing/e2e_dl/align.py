"""标定用的车道线几何，移植自 e2e 的 e2e_preprocess/align.py（只保留标定需要的部分）。"""
import cv2
import numpy as np


def _bottom_blobs(mask):
    """最底部 5 行内面积 >= 10 px 的连通域中心 x，升序。"""
    return [c for c, _ in _bottom_blobs_with_area(mask)]


def _bottom_blobs_with_area(mask):
    """最底部 5 行内面积 >= 10 px 的连通域 (中心 x, 面积)，按中心 x 升序。

    lane_half_width 定义在画面底边，所以只在最底部几行测量，避免斜线在
    更高条带里的质心把中心往内拉。
    """
    strip = mask[-5:, :]
    n, lab, stats, cent = cv2.connectedComponentsWithStats(strip, connectivity=8)
    blobs = [(float(cent[i][0]), float(stats[i, cv2.CC_STAT_AREA]))
             for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 10]
    blobs.sort(key=lambda b: b[0])
    return blobs


def _split_left_right(mask):
    """把掩码像素分成左线、右线两组：每行找连续段，最左段归左线、最右段归右线。"""
    h, w = mask.shape
    left, right = [], []
    for y in range(h):
        row = mask[y] > 0
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        xs = [(starts[0], ends[0])]
        if len(starts) > 1:
            xs.append((starts[-1], ends[-1]))
        l0, l1 = xs[0]
        left.append(((l0 + l1 - 1) / 2.0, y))
        if len(xs) > 1:
            r0, r1 = xs[1]
            right.append(((r0 + r1 - 1) / 2.0, y))
    return (np.array(left, np.float32) if left else None,
            np.array(right, np.float32) if right else None)


def _vanishing_y(mask):
    """拟合左右线并返回交点 y；数据不足、两线接近平行或交点离画面过远时返回 None。

    直道上两条拟合线几乎平行，交点位置对每行 +-1 px 的抖动极其敏感（微小的斜率差
    会被放大成几十像素的 dy 漂移），因此先用斜率差门限把这种情况判为“无消失点”。
    """
    left, right = _split_left_right(mask)
    if left is None or right is None or len(left) < 10 or len(right) < 10:
        return None
    lines = []
    for pts in (left, right):
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
        if abs(vy) < 1e-6 and abs(vx) < 1e-6:
            return None
        lines.append((float(x0), float(y0), float(vx), float(vy)))
    (x1, y1, u1, v1), (x2, y2, u2, v2) = lines
    # 车道线在输出图中接近竖直：用 dx/dy 作斜率（竖直线 dy/dx 会发散）
    if abs(v1) >= abs(u1) and abs(v2) >= abs(u2):
        if abs(v1) < 1e-6 or abs(v2) < 1e-6:
            return None
        k1, k2 = u1 / v1, u2 / v2
    else:
        if abs(u1) < 1e-6 or abs(u2) < 1e-6:
            return None
        k1, k2 = v1 / u1, v2 / u2
    if abs(k1 - k2) < 0.15:
        return None
    cross = u1 * v2 - v1 * u2
    if abs(cross) < 1e-9:
        return None
    t = ((x2 - x1) * v2 - (y2 - y1) * u2) / cross
    vp_y = y1 + t * v1
    if not np.isfinite(vp_y) or abs(vp_y) > 4.0 * mask.shape[0]:
        return None
    return float(vp_y)
