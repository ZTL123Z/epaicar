# -*- coding: utf-8 -*-
import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import car_line
from e2e_dl.config import HsvConfig
from e2e_dl.input import to_input
from e2e_dl.mask import lane_mask


def _warped_with_line():
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = (40, 40, 40)
    cv2.line(img, (80, 120), (100, 0), (0, 255, 255), 8)  # 黄线 BGR
    return img


class TestHelpers(unittest.TestCase):

    def test_clamp(self):
        self.assertEqual(car_line.clamp(0.3, 0.6), 0.3)
        self.assertEqual(car_line.clamp(9.0, 0.6), 0.6)
        self.assertEqual(car_line.clamp(-9.0, 0.6), -0.6)
        self.assertEqual(car_line.clamp(9.0, 0), 9.0)      # 上限关闭
        self.assertEqual(car_line.clamp(9.0, None), 9.0)

    def test_make_twist_not_started_is_zero(self):
        self.assertEqual(car_line.make_twist(0.7, 0.2, False, 0.6), (0.0, 0.0))

    def test_make_twist_started_clamps_angular(self):
        self.assertEqual(car_line.make_twist(0.7, 0.2, True, 0.6), (0.2, 0.6))
        self.assertEqual(car_line.make_twist(-0.2, 0.2, True, 0.6), (0.2, -0.2))
        self.assertAlmostEqual(car_line.make_twist(0.31, 0.15, True, 0.6)[1], 0.31)

    def test_rate_limiter_ramps_toward_target(self):
        r = car_line.RateLimiter(2.0, 0.0)
        self.assertAlmostEqual(r.update(1.0, 0.5), 1.0)      # 步长 2.0*0.5=1.0
        self.assertAlmostEqual(r.update(2.0, 0.5), 2.0)
        self.assertAlmostEqual(r.update(9.0, 0.1), 2.2)     # 每周期只加 0.2

    def test_rate_limiter_no_overshoot(self):
        r = car_line.RateLimiter(10.0, 0.0)
        self.assertAlmostEqual(r.update(0.3, 5.0), 0.3)     # 步长远大于差值 -> 精确到达

    def test_rate_limiter_negative_direction(self):
        r = car_line.RateLimiter(1.0, 0.5)
        self.assertAlmostEqual(r.update(-0.5, 0.5), 0.0)
        self.assertAlmostEqual(r.update(-2.0, 1.0), -1.0)

    def test_rate_limiter_disabled_and_first_frame(self):
        r = car_line.RateLimiter(0.0, 5.0)
        self.assertEqual(r.update(1.0, 0.1), 1.0)           # rate 0 = 直通目标
        r2 = car_line.RateLimiter(2.0, 0.0)
        self.assertEqual(r2.update(1.0, 0), 0.0)            # 首帧 dt=0 保持 0
        self.assertEqual(r2.update(1.0, None), 0.0)

    def test_rate_limiter_reset(self):
        r = car_line.RateLimiter(2.0, 1.0)
        r.reset(0.0)
        self.assertEqual(r.value, 0.0)
        self.assertAlmostEqual(r.update(-1.0, 0.25), -0.5)

    def test_shape_steering_identity_below_knee(self):
        self.assertEqual(car_line.shape_steering(0.31, 0.5, 0.7), 0.31)
        self.assertEqual(car_line.shape_steering(-0.4, 0.5, 0.7), -0.4)

    def test_shape_steering_compresses_high_end(self):
        self.assertAlmostEqual(car_line.shape_steering(2.18, 0.5, 0.7), 1.676)
        self.assertAlmostEqual(car_line.shape_steering(-2.18, 0.5, 0.7), -1.676)

    def test_shape_steering_disabled(self):
        self.assertEqual(car_line.shape_steering(2.18, 0.5, 1.0), 2.18)
        self.assertEqual(car_line.shape_steering(2.18, 0.5, 0), 2.18)

    def test_turn_speed_factor(self):
        self.assertEqual(car_line.turn_speed_factor(0.0, 2.0, 0.4), 1.0)
        self.assertAlmostEqual(car_line.turn_speed_factor(2.0, 2.0, 0.4), 0.6)
        self.assertAlmostEqual(car_line.turn_speed_factor(1.0, 2.0, 0.4), 0.8)
        self.assertEqual(car_line.turn_speed_factor(2.0, 2.0, 0), 1.0)
        self.assertEqual(car_line.turn_speed_factor(2.0, 0, 0.4), 1.0)

    def test_key_action(self):
        self.assertEqual(car_line.key_action('r'), 'start')
        self.assertEqual(car_line.key_action('R'), 'start')
        self.assertEqual(car_line.key_action('s'), 'stop')
        self.assertEqual(car_line.key_action('q'), 'quit')
        self.assertIsNone(car_line.key_action('\r'))
        self.assertIsNone(car_line.key_action('x'))

    def test_pick_model_prefers_newest_run_best(self):
        tmp = tempfile.mkdtemp()
        try:
            runs = os.path.join(tmp, 'runs')
            older = os.path.join(runs, 'train_old')
            newer = os.path.join(runs, 'train_new')
            for d, files, age in ((older, ['model_last.pth'], 2000),
                                  (newer, ['model_best.pth', 'model_last.pth'], 1000)):
                os.makedirs(d)
                for f in files:
                    open(os.path.join(d, f), 'w').close()
                st = os.stat(d)
                os.utime(d, (st.st_atime - age, st.st_mtime - age))
            self.assertEqual(car_line.pick_model(runs),
                             os.path.join(newer, 'model_best.pth'))
            os.remove(os.path.join(newer, 'model_best.pth'))
            st = os.stat(newer)
            os.utime(newer, (st.st_atime + 5000, st.st_mtime + 5000))
            self.assertEqual(car_line.pick_model(runs),
                             os.path.join(newer, 'model_last.pth'))
            self.assertIsNone(car_line.pick_model(os.path.join(runs, 'nope')))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_pick_engine_prefers_newest_engine_only(self):
        tmp = tempfile.mkdtemp()
        try:
            res = os.path.join(tmp, 'results')
            os.makedirs(res)
            old = os.path.join(res, 'a_fp16.engine')
            new = os.path.join(res, 'b_fp16.engine')
            open(old, 'w').close()
            open(new, 'w').close()
            open(new + '.trtexec.log', 'w').close()  # 日志不算引擎
            st = os.stat(old)
            os.utime(old, (st.st_atime - 2000, st.st_mtime - 2000))
            self.assertEqual(car_line.pick_engine(res), new)
            self.assertIsNone(car_line.pick_engine(os.path.join(res, 'nope')))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_engine_to_ckpt_maps_name(self):
        tmp = tempfile.mkdtemp()
        try:
            runs = os.path.join(tmp, 'runs')
            os.makedirs(os.path.join(runs, 'train_x'))
            ckpt = os.path.join(runs, 'train_x', 'model_best.pth')
            open(ckpt, 'w').close()
            eng = os.path.join(tmp, 'train_x_model_best_fp16.engine')
            self.assertEqual(car_line.engine_to_ckpt(eng, runs), ckpt)
            self.assertIsNone(car_line.engine_to_ckpt(
                os.path.join(tmp, 'plain.engine'), runs))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_engine_input_mode_reads_ckpt(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch 不可用')
        tmp = tempfile.mkdtemp()
        try:
            runs = os.path.join(tmp, 'runs')
            res = os.path.join(tmp, 'results')
            os.makedirs(os.path.join(runs, 'train_x'))
            os.makedirs(res)
            torch.save({'input_mode': 'color'},
                       os.path.join(runs, 'train_x', 'model_best.pth'))
            eng = os.path.join(res, 'train_x_model_best_fp16.engine')
            open(eng, 'w').close()
            self.assertEqual(car_line.engine_input_mode(eng, runs), 'color')
            self.assertEqual(car_line.engine_input_mode(eng, runs, 'mask'), 'mask')
            os.remove(os.path.join(runs, 'train_x', 'model_best.pth'))
            with self.assertRaises(ValueError):
                car_line.engine_input_mode(eng, runs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_engine_sidecar_path(self):
        self.assertEqual(
            car_line.engine_sidecar_path('r/train_x_model_best_fp16.engine'),
            os.path.join('r', 'train_x_model_best_fp16.json'))
        self.assertEqual(car_line.engine_sidecar_path('r/y.engine'),
                         os.path.join('r', 'y.json'))
        self.assertEqual(car_line.engine_sidecar_path('y_fp16.engine'),
                         'y_fp16.json')

    def test_engine_to_run_dir_maps_name(self):
        tmp = tempfile.mkdtemp()
        try:
            runs = os.path.join(tmp, 'runs')
            os.makedirs(os.path.join(runs, 'train_x'))
            eng = os.path.join(tmp, 'train_x_model_best_fp16.engine')
            self.assertEqual(car_line.engine_to_run_dir(eng, runs),
                             os.path.join(runs, 'train_x'))
            self.assertIsNone(car_line.engine_to_run_dir(
                os.path.join(tmp, 'plain.engine'), runs))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_engine_input_mode_prefers_sidecar_then_meta(self):
        tmp = tempfile.mkdtemp()
        try:
            runs = os.path.join(tmp, 'runs')
            res = os.path.join(tmp, 'results')
            os.makedirs(os.path.join(runs, 'train_x'))
            os.makedirs(res)
            eng = os.path.join(res, 'train_x_model_best_fp16.engine')
            open(eng, 'w').close()
            # 无任何来源 -> ValueError（防止静默用错 mode）
            with self.assertRaises(ValueError):
                car_line.engine_input_mode(eng, runs)
            # meta.json（不碰 torch，秒回）
            with open(os.path.join(runs, 'train_x', 'meta.json'), 'w') as f:
                json.dump({'input_mode': 'color'}, f)
            self.assertEqual(car_line.engine_input_mode(eng, runs), 'color')
            # sidecar 优先于 meta
            with open(car_line.engine_sidecar_path(eng), 'w') as f:
                json.dump({'input_mode': 'hsv'}, f)
            self.assertEqual(car_line.engine_input_mode(eng, runs), 'hsv')
            # 显式参数最优先
            self.assertEqual(car_line.engine_input_mode(eng, runs, 'mask'),
                             'mask')
            # 坏 sidecar 忽略，退回 meta
            with open(car_line.engine_sidecar_path(eng), 'w') as f:
                f.write('not-json')
            self.assertEqual(car_line.engine_input_mode(eng, runs), 'color')
            # 非法 mode 值忽略
            with open(car_line.engine_sidecar_path(eng), 'w') as f:
                json.dump({'input_mode': 'yuv'}, f)
            self.assertEqual(car_line.engine_input_mode(eng, runs), 'color')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_drain_frames_grabs(self):
        class FakeCap:
            def __init__(self):
                self.grabs = 0
            def grab(self):
                self.grabs += 1
                return True
        cap = FakeCap()
        car_line.drain_frames(cap, 3)
        self.assertEqual(cap.grabs, 3)


class TestBuildInput(unittest.TestCase):

    def setUp(self):
        self.cfg = HsvConfig.default()
        self.warped = _warped_with_line()

    def test_hsv_matches_to_input(self):
        net = car_line.build_input(self.warped, 'hsv', self.cfg)
        np.testing.assert_array_equal(net, to_input(self.warped, 'hsv'))
        self.assertEqual(net.shape, (3, 120, 160))

    def test_color_matches_to_input(self):
        net = car_line.build_input(self.warped, 'color', self.cfg)
        np.testing.assert_array_equal(net, to_input(self.warped, 'color'))

    def test_mask_uses_config_thresholds(self):
        net = car_line.build_input(self.warped, 'mask', self.cfg)
        m = lane_mask(self.warped, self.cfg)
        self.assertGreater(int((m > 0).sum()), 0)  # 黄线能被默认阈值压住
        np.testing.assert_array_equal(net, to_input(m, 'mask'))
        # 模型输入三通道同值，非零像素数与掩码一致
        self.assertEqual(int((net[0] > 0).sum()), int((m > 0).sum()))

    def test_input_visual_roundtrip(self):
        for mode in ('hsv', 'color'):
            net = car_line.build_input(self.warped, mode, self.cfg)
            vis = car_line.input_visual(net, mode)
            self.assertEqual(vis.shape, (120, 160, 3))
            # 还原回来的图与原图同色（允许量化误差）
            self.assertLessEqual(float(np.abs(
                vis.astype(np.int16) - self.warped.astype(np.int16)).max()), 1)
        net = car_line.build_input(self.warped, 'mask', self.cfg)
        vis = car_line.input_visual(net, 'mask')
        self.assertEqual(set(np.unique(vis[:, :, 0])), {0, 255})

    def test_overlay_lane_mask_marks_line(self):
        pristine = self.warped.copy()
        out = car_line.overlay_lane_mask(self.warped, self.cfg)
        red = int(((out[:, :, 2] > 200) & (out[:, :, 1] < 60)).sum())
        self.assertGreater(red, 50)
        # 原图不被修改
        np.testing.assert_array_equal(self.warped, pristine)


class SystemPythonGuardTest(unittest.TestCase):
    """conda 环境启动自动换系统 python3（torch/CUDA 在本板会崩的保险）。"""

    def test_needs_system_python(self):
        # 车上 conda 解释器 -> 要换
        self.assertTrue(car_line._needs_system_python(
            '/home/epaicar/archiconda3/envs/pycuda/bin/python', 'aarch64', True))
        # 已经是系统 python -> 不换（否则 execv 死循环）
        self.assertFalse(car_line._needs_system_python(
            car_line.SYSTEM_PYTHON, 'aarch64', True))
        # PC (x86_64) 任何解释器 -> 不换，本地 pytest 不受影响
        self.assertFalse(car_line._needs_system_python(
            'E:/venv/Scripts/python.exe', 'x86_64', True))
        # 没有 /usr/bin/python3 -> 不换
        self.assertFalse(car_line._needs_system_python(
            '/opt/some/bin/python', 'aarch64', False))

    def test_clean_pythonpath_keeps_ros_drops_conda(self):
        pp = '/opt/ros/melodic/lib/python2.7/dist-packages:' \
             '/home/epaicar/archiconda3/envs/pycuda/lib/python3.6/site-packages'
        cleaned = car_line._clean_pythonpath(pp)
        self.assertIn('/opt/ros/melodic', cleaned)
        self.assertNotIn('archiconda', cleaned)
        self.assertIsNone(car_line._clean_pythonpath(
            '/home/epaicar/archiconda3/x'))
        self.assertIsNone(car_line._clean_pythonpath(None))
        self.assertEqual(car_line._clean_pythonpath('/opt/ros/melodic/lib'),
                         '/opt/ros/melodic/lib')


if __name__ == '__main__':
    unittest.main()
