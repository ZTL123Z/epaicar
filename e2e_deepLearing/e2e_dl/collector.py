from e2e_dl.geometry import build_homography, warp
from e2e_dl.mask import lane_mask, load_hsv_config
from e2e_dl.session import FrameWriter


class Recorder:
    """锁帧录制器：每帧 warp -> HSV 掩码 -> 落盘（彩色 jpg + 掩码 png + csv 行）。

    掩码阈值启动时从 config/hsv.json 读一次（可用 datasetsTool/hsv_s.py
    标定后保存），运行中不再改动。
    """

    def __init__(self, store, cfg, min_speed=0.05, test_every=10, hsv_config=None):
        self.store = store
        self.cfg = cfg
        self.min_speed = float(min_speed)
        self.test_every = int(test_every)
        self.hsv_cfg = load_hsv_config(hsv_config)
        self.writer = None
        self.write_failures = 0
        self._M = None
        self._M_shape = None

    @property
    def recording(self):
        return self.writer is not None

    def warp(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        if self._M is None or self._M_shape != (h, w):
            self._M = build_homography(self.cfg, w, h)
            self._M_shape = (h, w)
        return warp(frame_bgr, self._M, tuple(self.cfg.out_size))

    def start(self):
        self.writer = FrameWriter(self.store.create(), self.min_speed, self.test_every)
        return self.writer.session_dir

    def stop(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def on_frame(self, warped_bgr, t_frame, cmd_state):
        """锁帧：cmd_state.snapshot() 与图像同一循环同步，每帧一个指令值。"""
        if self.writer is None:
            return None
        linear_x, angular_z, t_msg, _count = cmd_state.snapshot()
        if abs(linear_x) < self.min_speed:
            return None
        label_age = (t_frame - t_msg) if t_msg is not None else -1.0
        mask = lane_mask(warped_bgr, self.hsv_cfg)
        before = self.writer.failures
        path = self.writer.add(warped_bgr, mask, t_frame, linear_x, angular_z, label_age)
        if path is None and self.writer.failures > before:
            self.write_failures += 1
        return path


class LinkWatch:
    def __init__(self, timeout=3.0):
        self.timeout = float(timeout)
        self.t0 = None
        self._warned = False

    def check(self, now, last_cmd_t):
        if self.t0 is None:
            self.t0 = now
        ref = last_cmd_t if last_cmd_t is not None else self.t0
        if not self._warned and now - ref > self.timeout:
            self._warned = True
            return True
        return False