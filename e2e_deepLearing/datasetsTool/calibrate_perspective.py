# -*- coding: utf-8 -*-
"""交互式透视标定工具（移植自 e2e 的 calibrate_perspective.py，依赖改为 e2e_dl）。

用法:
    python3 datasetsTool/calibrate_perspective.py --cam 0            # 从摄像头取帧
    python3 datasetsTool/calibrate_perspective.py --image frame.jpg  # 从图片取帧
    python3 datasetsTool/calibrate_perspective.py --cam 2 --config config/perspective.json
    python3 datasetsTool/calibrate_perspective.py --win-width 800 --win-height 450 --fullscreen

显示尺寸：原图窗口宽 --win-width（默认 640），预览窗口高 --win-height（默认 480），等比缩放，
处理始终使用原始分辨率帧，鼠标点击坐标会自动映射回原图。--fullscreen 时两个窗口全屏。

按键:
    c   抓一帧并自动提议 4 个源点
    鼠标 默认(lines)模式：在左车道线上点 2 下、再在右车道线上点 2 下 -> 自动生成对称、warp 后竖直的 4 个源点
          --mode corners：按顺序点 4 个角点修正（左下、左上、右上、右下）
    Enter 预览 warp 结果（含掩码）
    s   保存到 --config（同时写入 lane_half_width / vanishing_y）
    r   恢复为当前配置文件中的点
    q   退出
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from e2e_dl.calib import (measure_lane, propose_points, to_original_coords,
                          points_from_two_lines, refine_line_with_mask)
from e2e_dl.config import PerspectiveConfig
from e2e_dl.geometry import build_homography, warp
from e2e_dl.mask import lane_mask

ORDER = ['左下', '左上', '右上', '右下']
CLICK_LABELS = {'lines': ['L1', 'L2', 'R1', 'R2'], 'corners': ORDER}
PROMPTS = {
    'lines': 'click 2 pts on LEFT line, then 2 pts on RIGHT line; Enter=preview, c=auto, s=save, q=quit',
    'corners': 'click 4 corners (LB,LT,RT,RB); Enter=preview, c=auto, s=save, q=quit',
}
PREVIEW_WINDOW = 'warp preview'


class CalibUI(object):
    def __init__(self, cfg, frame, win_width=640, win_height=480, fullscreen=False,
                 mode='lines', top_y=None):
        if mode not in PROMPTS:
            raise ValueError('mode must be lines or corners')
        self.mode = mode
        self.top_y = top_y          # None -> 取两条线中更高的顶点
        self.cfg = cfg
        self.frame = frame
        self.h, self.w = frame.shape[:2]
        self.points = [[p[0] * self.w, p[1] * self.h] for p in cfg.src_points]
        self.clicks = []
        self.window = 'calibrate_perspective'
        self.win_width = int(win_width)
        self.win_height = int(win_height)
        self.fullscreen = bool(fullscreen)
        # 源图窗口按宽度等比缩放；预览窗口按高度等比缩放
        self.src_scale = self.w / float(self.win_width)              # orig / disp
        self.disp_w = int(self.win_width)
        self.disp_h = int(round(self.h / self.src_scale))
        self.prev_scale = self.win_height / float(self.cfg.out_size[1])
        self.frame_mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        self.warned = False

    def frame_warning(self):
        """画面全白/全黑时返回警告文字，否则 None。"""
        if self.frame_mean > 235.0 or self.frame_mean < 15.0:
            return ('WARNING: frame looks blank/overexposed (mean=%.0f) - check camera index '
                    '(--cam 1) / lighting / lens cap' % self.frame_mean)
        return None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.clicks) < 4:
            # 映射比例来自实际显示的图像尺寸（而非参数），与 fit_source 一致
            sx, sy = self.w / float(self.disp_w), self.h / float(self.disp_h)
            self.clicks.append(to_original_coords((x, y), sx, sy))

    def draw(self):
        img = self.frame.copy()
        pts = np.array(self.points, np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 0), 3)
        for i, p in enumerate(self.points):
            cv2.circle(img, (int(p[0]), int(p[1])), 10, (0, 0, 255), -1)
            cv2.putText(img, '%d %s' % (i + 1, ORDER[i]), (int(p[0]) + 15, int(p[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        for i, c in enumerate(self.clicks):
            cv2.circle(img, (int(c[0]), int(c[1])), 10, (255, 0, 255), -1)
            cv2.putText(img, CLICK_LABELS[self.mode][i], (int(c[0]) + 12, int(c[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
        cv2.putText(img, PROMPTS[self.mode], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out = self.fit_source(img)
        warn = self.frame_warning()
        if warn is not None:
            if not self.warned:
                print(warn)
                self.warned = True
            cv2.rectangle(out, (0, out.shape[0] - 40), (out.shape[1], out.shape[0]), (0, 0, 255), -1)
            cv2.putText(out, warn, (5, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return out

    def fit_source(self, img):
        """原图 -> 显示尺寸（只用于显示，不参与处理）。"""
        return cv2.resize(img, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA)

    def preview(self):
        cfg = self.current_cfg()
        M = build_homography(cfg, self.w, self.h)
        warped = warp(self.frame, M, cfg.out_size)
        mask = lane_mask(warped, cfg)
        pw = int(round(cfg.out_size[0] * self.prev_scale))
        ph = int(round(cfg.out_size[1] * self.prev_scale))
        big = cv2.resize(warped, (pw, ph), interpolation=cv2.INTER_NEAREST)
        mask_b = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
        overlay = big.copy()
        overlay[mask_b > 0] = (0, 255, 0)
        out = cv2.addWeighted(big, 0.5, overlay, 0.5, 0)
        # 窗口尺寸由图像尺寸决定（WINDOW_AUTOSIZE）：GTK 下 resizeWindow 对大图常不生效
        self._create_window(PREVIEW_WINDOW, pw, ph)
        cv2.imshow(PREVIEW_WINDOW, out)

    def _create_window(self, name, width, height):
        if self.fullscreen:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, width, height)
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)

    def current_cfg(self):
        return PerspectiveConfig.from_dict(dict(
            self.cfg.to_dict(),
            src_points=[[p[0] / self.w, p[1] / self.h] for p in self.points]))

    def propose(self):
        try:
            pts = propose_points(self.frame, self.current_cfg())
        except RuntimeError as e:
            print('自动提议失败: %s' % e)
            return
        self.points = [[p[0] * self.w, p[1] * self.h] for p in pts]
        print('自动提议 4 点:', [(int(p[0]), int(p[1])) for p in self.points])

    def apply_clicks(self):
        if len(self.clicks) != 4:
            return
        clicks, self.clicks = self.clicks, []
        if self.mode == 'corners':
            self.points = [list(c) for c in clicks]
            print('已采用手动 4 点')
            return
        # lines 模式：每条线 2 点 -> 掩码精修 -> 与底行/top_y 行求交并对称化
        line_a, line_b = (tuple(clicks[0]), tuple(clicks[1])), (tuple(clicks[2]), tuple(clicks[3]))
        ra = refine_line_with_mask(self.frame, self.cfg, line_a)
        rb = refine_line_with_mask(self.frame, self.cfg, line_b)
        print('掩码精修: 左线 %s, 右线 %s' % ('ok' if ra else 'skipped', 'ok' if rb else 'skipped'))
        line_a, line_b = ra or line_a, rb or line_b
        top_y = self.top_y if self.top_y is not None else min(line_a[0][1], line_a[1][1], line_b[0][1], line_b[1][1]) / float(self.h)
        try:
            pts = points_from_two_lines(line_a, line_b, self.w, self.h, top_y)
        except ValueError as e:
            print('两点定线失败: %s，请重新点击' % e)
            return
        self.points = [[p[0] * self.w, p[1] * self.h] for p in pts]
        print('已由两条车道线生成 4 个源点 (top_y=%.2f)' % top_y)

    def save(self, path):
        cfg = self.current_cfg()
        M = build_homography(cfg, self.w, self.h)
        mask = lane_mask(warp(self.frame, M, cfg.out_size), cfg)
        hw, vy = measure_lane(mask)
        cfg.lane_half_width = hw if hw > 0 else cfg.lane_half_width
        if abs(vy) < cfg.out_size[1]:
            cfg.vanishing_y = vy
        cfg.save(path)
        print('已保存到 %s  lane_half_width=%.1f vanishing_y=%.1f' % (path, cfg.lane_half_width, cfg.vanishing_y))

    def run(self):
        self._create_window(self.window, self.disp_w, self.disp_h)
        cv2.setMouseCallback(self.window, self.on_mouse)
        self.preview()
        while True:
            cv2.imshow(self.window, self.draw())
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('c'):
                self.propose()
            elif key == 13:
                self.apply_clicks()
                self.preview()
            elif key == ord('s'):
                self.apply_clicks()
                self.save(self.path)
            elif key == ord('r'):
                self.points = [[p[0] * self.w, p[1] * self.h] for p in self.cfg.src_points]
        cv2.destroyAllWindows()


WARMUP_FRAMES = 30      # 丢弃前 N 帧，等自动曝光稳定
MAX_READ_TRIES = 100


def grab(cam_index, image_path):
    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            raise SystemExit('无法读取图片: %s' % image_path)
        return img
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    frame, good = None, 0
    for _ in range(MAX_READ_TRIES):
        ok, f = cap.read()
        if not ok:
            continue
        frame = f
        good += 1
        if good >= WARMUP_FRAMES:
            break
    cap.release()
    if frame is None:
        raise SystemExit('摄像头 %d 取帧失败（请尝试 --cam %d）' % (cam_index, 1 - cam_index))
    if good < WARMUP_FRAMES:
        print('警告: 预热只读到 %d/%d 帧' % (good, WARMUP_FRAMES))
    return frame


def main():
    ap = argparse.ArgumentParser(description='透视变换标定工具')
    ap.add_argument('--cam', type=int, default=0,
                    help='摄像头索引。Jetson 板通常暴露两个节点（/dev/video0 传感器、/dev/video1 采集），'
                         '若画面空白请换另一个索引（如 --cam 1）')
    ap.add_argument('--image', default=None)
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'perspective.json'))
    ap.add_argument('--mode', choices=['lines', 'corners'], default='lines',
                    help='lines: 每条车道线点 2 下（默认，自动对称/竖直）；corners: 手点 4 个角点')
    ap.add_argument('--top-y', type=float, default=None,
                    help='源点顶行的归一化高度 0..1（默认取两条线中更高的顶点，并限制在 [0.05, 0.6]）')
    ap.add_argument('--win-width', type=int, default=640, help='原图窗口显示宽度（像素，等比缩放）')
    ap.add_argument('--win-height', type=int, default=480, help='warp 预览窗口显示高度（像素，等比缩放）')
    ap.add_argument('--fullscreen', action='store_true', help='两个窗口全屏显示')
    args = ap.parse_args()
    cfg = PerspectiveConfig.load(args.config) if os.path.exists(args.config) else PerspectiveConfig.default()
    frame = grab(args.cam, args.image)
    ui = CalibUI(cfg, frame, win_width=args.win_width, win_height=args.win_height, fullscreen=args.fullscreen,
                 mode=args.mode, top_y=args.top_y)
    ui.path = args.config
    ui.run()


if __name__ == '__main__':
    main()
