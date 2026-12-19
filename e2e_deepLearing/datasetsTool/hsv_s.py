# -*- coding: utf-8 -*-
"""HSV 车道阈值标定工具（移植自 e2e/hsv_s.py，改为摄像头 0 实时取流）。

用法（需要图形界面，在车上的屏幕前运行）:
    python3 datasetsTool/hsv_s.py                     # 摄像头 0
    python3 datasetsTool/hsv_s.py --cam 1             # Jetson 上另一个摄像头节点
    python3 datasetsTool/hsv_s.py --config config/hsv.json

- 左侧两块画布：摄像头原图 / 按当前阈值的掩码结果；
- 右侧滑块：黄、红范围1、红范围2 三组 HSV 上下限（H 0-180，S/V 0-255）；
- 显示模式可切：组合（黄+红）/ 仅黄色 / 仅红色；
- 保存阈值：写入 --config（默认 config/hsv.json，与透视参数一样作为
  config 下的变量）；e2e_dl.mask / calibrate_perspective.py 找车道线
  用的就是这份配置；
- 重载配置：从 config 文件重新读入；重置默认：恢复出厂阈值。
"""
import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np
import tkinter as tk
from tkinter import messagebox, ttk

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from e2e_dl.config import HsvConfig

CANVAS_W, CANVAS_H = 160, 120
WARMUP_FRAMES = 10          # 丢弃前 N 帧，等自动曝光稳定


def build_parser():
    parser = argparse.ArgumentParser(description='HSV lane threshold tuner (live camera)')
    parser.add_argument('--cam', type=int, default=0, help='摄像头索引（默认 0）')
    parser.add_argument('--config', default=os.path.join(HERE, 'config', 'hsv.json'),
                        help='阈值 JSON 路径（保存/加载均用此文件）')
    return parser


def load_config(path):
    """读配置文件；不存在则用默认阈值。文件损坏时抛 ValueError/OSError。"""
    if path and os.path.exists(path):
        return HsvConfig.load(path)
    return HsvConfig.default()


def apply_mask(image, yellow_lower, yellow_upper, red_lower1, red_upper1,
               red_lower2, red_upper2, mode='combined'):
    """按给定阈值生成掩码。mode: combined / yellow / red。
    返回 (掩码叠加后的 BGR 图, uint8 掩码)。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask_yellow = cv2.inRange(hsv, np.array(yellow_lower, np.uint8),
                              np.array(yellow_upper, np.uint8))
    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array(red_lower1, np.uint8), np.array(red_upper1, np.uint8)),
        cv2.inRange(hsv, np.array(red_lower2, np.uint8), np.array(red_upper2, np.uint8)))
    if mode == 'yellow':
        mask = mask_yellow
    elif mode == 'red':
        mask = mask_red
    else:
        mask = cv2.bitwise_or(mask_yellow, mask_red)
    return cv2.bitwise_and(image, image, mask=mask), mask


class HSVThresholdUI(object):
    _SCALE_KEYS = (
        ('yellow', 'yellow_lower', 'yellow_upper'),
        ('red1', 'red_lower1', 'red_upper1'),
        ('red2', 'red_lower2', 'red_upper2'),
    )

    def __init__(self, root, cam_index=0, config_path=None):
        self.root = root
        self.root.title('HSV 阈值标定器 - 摄像头实时（e2e_deepLearing）')
        self.cam_index = int(cam_index)
        self.config_path = config_path or os.path.join(HERE, 'config', 'hsv.json')

        try:
            cfg = load_config(self.config_path)
        except (ValueError, OSError) as exc:
            cfg = HsvConfig.default()
            self._cfg_load_error = str(exc)
        else:
            self._cfg_load_error = None
        self._startup_cfg = cfg

        self.original_image = None
        self.camera = None
        self.camera_running = False
        self.camera_thread = None
        self.scales = {}

        self.create_ui()
        if self._cfg_load_error:
            messagebox.showwarning('警告', '配置文件读取失败(%s)，已用默认阈值:\n%s'
                                   % (self._cfg_load_error, self.config_path))
        self.start_camera()

    # ---------------- UI 搭建 ----------------
    def create_ui(self):
        main = tk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        left = tk.Frame(main)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        self.create_image_area(left)

        right = tk.Frame(main, width=430)
        right.grid(row=0, column=1, sticky='nsew')
        right.grid_propagate(False)
        canvas = tk.Canvas(right)
        scrollbar = ttk.Scrollbar(right, orient='vertical', command=canvas.yview)
        scrollable = tk.Frame(canvas)
        scrollable.bind('<Configure>',
                        lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=scrollable, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        tk.Label(scrollable, text='HSV 阈值控制',
                 font=('Arial', 16, 'bold')).pack(pady=10)
        self.create_display_mode_controls(scrollable)
        c = self._startup_cfg
        for name, key, lower, upper in (
                ('黄色', 'yellow', c.yellow_lower, c.yellow_upper),
                ('红色范围1', 'red1', c.red_lower1, c.red_upper1),
                ('红色范围2', 'red2', c.red_lower2, c.red_upper2)):
            self.create_color_controls(scrollable, name, key, lower, upper)
        self.create_action_buttons(scrollable)

        main.grid_columnconfigure(0, weight=2)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)


    def create_image_area(self, parent):
        top = tk.Frame(parent)
        top.pack(fill=tk.X, pady=(0, 8))
        self.status_var = tk.StringVar(value='未启动摄像头')
        tk.Label(top, textvariable=self.status_var, fg='#555').pack(side=tk.LEFT)
        self.camera_btn = tk.Button(top, text='停止摄像头', command=self.toggle_camera,
                                    bg='#FF9800', fg='white')
        self.camera_btn.pack(side=tk.RIGHT)

        images = tk.Frame(parent)
        images.pack(fill=tk.BOTH, expand=True)
        for col, (title, attr) in enumerate(((u'摄像头原图', 'original_canvas'),
                                             (u'掩码结果', 'processed_canvas'))):
            f = tk.Frame(images)
            f.grid(row=0, column=col, padx=5, pady=5, sticky='nsew')
            tk.Label(f, text=title, font=('Arial', 12, 'bold')).pack()
            setattr(self, attr, tk.Canvas(f, width=CANVAS_W, height=CANVAS_H, bg='gray90'))
            getattr(self, attr).pack()
        images.grid_columnconfigure(0, weight=1)
        images.grid_columnconfigure(1, weight=1)
        images.grid_rowconfigure(0, weight=1)

        self.info_text = tk.Text(parent, height=7, wrap=tk.WORD)
        self.info_text.pack(fill=tk.X, pady=5)

    def create_display_mode_controls(self, parent):
        frame = tk.LabelFrame(parent, text='显示模式', font=('Arial', 12, 'bold'))
        frame.pack(fill=tk.X, padx=10, pady=5)
        self.display_var = tk.StringVar(value='combined')
        for i, (text, value) in enumerate(((u'组合(黄+红)', 'combined'),
                                           (u'仅黄色', 'yellow'), (u'仅红色', 'red'))):
            tk.Radiobutton(frame, text=text, variable=self.display_var, value=value,
                           command=self.update_image).grid(row=0, column=i, padx=8, pady=5)

    def create_color_controls(self, parent, name, key, lower_default, upper_default):
        frame = tk.LabelFrame(parent, text='%s HSV 阈值' % name,
                              font=('Arial', 12, 'bold'))
        frame.pack(fill=tk.X, padx=10, pady=5)
        self.scales[key] = {'lower': [], 'upper': []}
        for bound, defaults in (('lower', lower_default), ('upper', upper_default)):
            row = tk.Frame(frame)
            row.pack(fill=tk.X, padx=5, pady=2)
            label = u'下限:' if bound == 'lower' else u'上限:'
            tk.Label(row, text=label, width=4).pack(side=tk.LEFT)
            for ch, default in zip('HSV', defaults):
                cell = tk.Frame(row)
                cell.pack(side=tk.LEFT, padx=5)
                tk.Label(cell, text=ch, width=2).pack()
                max_val = 180 if ch == 'H' else 255
                scale = tk.Scale(cell, from_=0, to=max_val, orient=tk.HORIZONTAL,
                                 length=90, command=lambda _x: self.update_image())
                scale.set(int(default))
                scale.pack()
                self.scales[key][bound].append(scale)

    def create_action_buttons(self, parent):
        frame = tk.Frame(parent)
        frame.pack(fill=tk.X, padx=10, pady=15)
        tk.Button(frame, text='重置默认', command=self.reset_defaults,
                  bg='#607D8B', fg='white', width=14).pack(pady=4)
        tk.Button(frame, text='重载配置', command=self.reload_thresholds,
                  bg='#2196F3', fg='white', width=14).pack(pady=4)
        tk.Button(frame, text='保存阈值', command=self.save_thresholds,
                  bg='#4CAF50', fg='white', width=14).pack(pady=4)
        tk.Label(frame, text='保存到: %s' % self.config_path,
                 fg='#666', wraplength=280, justify=tk.LEFT).pack(pady=(8, 0))

    # ---------------- 摄像头 ----------------
    def toggle_camera(self):
        if self.camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        if self.camera_running:
            return
        self.camera_running = True
        self.camera_btn.config(text='停止摄像头', bg='#f44336')
        self.status_var.set('正在打开摄像头 %d ...（Jetson 上约需 5 秒）' % self.cam_index)
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()

    def camera_loop(self):
        cap = cv2.VideoCapture(self.cam_index)
        if not cap.isOpened():
            cap.release()
            self.root.after(0, self._camera_failed)
            return
        self.camera = cap
        warmup = 0
        self.root.after(0, lambda: self.status_var.set(
            '摄像头 %d 就绪（丢弃前 %d 帧等曝光稳定）' % (self.cam_index, WARMUP_FRAMES)))
        while self.camera_running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            warmup += 1
            if warmup <= WARMUP_FRAMES:
                continue
            self.original_image = frame.copy()
            self.root.after(0, self.display_original_image)
            self.root.after(0, self.update_image)
            time.sleep(0.033)
        cap.release()
        self.camera = None

    def _camera_failed(self):
        self.camera_running = False
        self.camera_btn.config(text='启动摄像头', bg='#FF9800')
        self.status_var.set('摄像头 %d 打不开（画面空白可试 --cam 1）' % self.cam_index)
        messagebox.showerror('错误', '无法打开摄像头 %d' % self.cam_index)

    def stop_camera(self):
        self.camera_running = False
        t = self.camera_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self.camera_btn.config(text='启动摄像头', bg='#FF9800')
        self.status_var.set('摄像头已停止')

    def cleanup(self):
        self.camera_running = False
        t = self.camera_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    # ---------------- 图像显示 ----------------
    def _show(self, canvas, photo_attr, bgr):
        display = cv2.resize(bgr, (CANVAS_W, CANVAS_H))
        display = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        from PIL import Image, ImageTk
        photo = ImageTk.PhotoImage(image=Image.fromarray(display))
        setattr(self, photo_attr, photo)
        canvas.delete('all')
        canvas.create_image(CANVAS_W / 2, CANVAS_H / 2, image=photo)

    def display_original_image(self):
        if self.original_image is not None:
            self._show(self.original_canvas, 'original_photo', self.original_image)

    def update_image(self, *_args):
        if self.original_image is None:
            return
        cfg = self.current_cfg()
        result, _mask = apply_mask(self.original_image,
                                   cfg.yellow_lower, cfg.yellow_upper,
                                   cfg.red_lower1, cfg.red_upper1,
                                   cfg.red_lower2, cfg.red_upper2,
                                   mode=self.display_var.get())
        self._show(self.processed_canvas, 'processed_photo', result)
        self._update_info(cfg)

    def _update_info(self, cfg):
        text = '显示模式: %s\n配置文件: %s\n' % (self.display_var.get(), self.config_path)
        for title, lower, upper in ((u'黄色', cfg.yellow_lower, cfg.yellow_upper),
                                    (u'红色1', cfg.red_lower1, cfg.red_upper1),
                                    (u'红色2', cfg.red_lower2, cfg.red_upper2)):
            text += ('%s 下限 H=%d S=%d V=%d  上限 H=%d S=%d V=%d\n'
                     % (title, tuple(lower) + tuple(upper)))
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(1.0, text)

    # ---------------- 阈值读写 ----------------
    def current_cfg(self):
        data = {}
        for key, lower_attr, upper_attr in self._SCALE_KEYS:
            data[lower_attr] = [s.get() for s in self.scales[key]['lower']]
            data[upper_attr] = [s.get() for s in self.scales[key]['upper']]
        return HsvConfig(**data)

    def _set_scales(self, cfg):
        for key, lower_attr, upper_attr in self._SCALE_KEYS:
            for i in range(3):
                self.scales[key]['lower'][i].set(int(getattr(cfg, lower_attr)[i]))
                self.scales[key]['upper'][i].set(int(getattr(cfg, upper_attr)[i]))

    def reset_defaults(self):
        self._set_scales(HsvConfig.default())
        self.update_image()

    def reload_thresholds(self):
        try:
            cfg = load_config(self.config_path)
        except (ValueError, OSError) as exc:
            messagebox.showerror('错误', '读取失败: %s' % exc)
            return
        self._set_scales(cfg)
        self.update_image()

    def save_thresholds(self):
        cfg = self.current_cfg()
        try:
            cfg.save(self.config_path)
        except (ValueError, OSError) as exc:
            messagebox.showerror('错误', '保存失败: %s' % exc)
            return
        messagebox.showinfo('成功', '阈值已保存到:\n%s' % self.config_path)


def main():
    args = build_parser().parse_args()
    root = tk.Tk()
    app = HSVThresholdUI(root, cam_index=args.cam, config_path=args.config)

    def on_closing():
        try:
            app.cleanup()
        except Exception:
            pass
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', on_closing)
    root.mainloop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
