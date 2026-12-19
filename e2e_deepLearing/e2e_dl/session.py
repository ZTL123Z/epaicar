import csv
import os
import time
from datetime import datetime

import cv2

_LABEL_HEADER = ['index', 'filename', 'mask', 't_frame', 'linear_x', 'angular_z',
                 'label_age', 'split']


class SessionStore:
    def __init__(self, root):
        self.root = root

    def create(self):
        os.makedirs(self.root, exist_ok=True)
        base = 'session_' + time.strftime('%Y%m%d_%H%M%S')
        name = base
        n = 1
        while True:
            path = os.path.join(self.root, name)
            if not os.path.exists(path):
                os.makedirs(path)
                return os.path.abspath(path)
            n += 1
            name = '%s_%d' % (base, n)


class FrameWriter:
    """一个 session 的落盘器：frames/*.jpg + masks/*.png + labels.csv。

    split 列：test_every > 1 时每 test_every 帧抽 1 帧（index % N == N-1）
    标记 split=test，其余 train——同一 session 内交错，测试帧与训练帧时间上
    相邻。test_every <= 1 视为关闭抽帧。
    """

    def __init__(self, session_dir, min_speed=0.05, test_every=10):
        self._session_dir = session_dir
        self._min_speed = float(min_speed)
        self._test_every = int(test_every)
        self.frames_dir = os.path.join(session_dir, 'frames')
        self.masks_dir = os.path.join(session_dir, 'masks')
        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.masks_dir, exist_ok=True)
        self._csv_path = os.path.join(session_dir, 'labels.csv')
        self._f = open(self._csv_path, 'w', encoding='utf-8', newline='')
        self._writer = csv.writer(self._f)
        self._writer.writerow(_LABEL_HEADER)
        self._f.flush()
        self._index = 0
        self._train = 0
        self._test = 0
        self._failures = 0
        self._closed = False

    @property
    def session_dir(self):
        return self._session_dir

    @property
    def count(self):
        return self._index

    @property
    def count_train(self):
        return self._train

    @property
    def count_test(self):
        return self._test

    @property
    def failures(self):
        return self._failures

    def _split_for(self, index):
        if self._test_every > 1 and index % self._test_every == self._test_every - 1:
            return 'test'
        return 'train'

    def add(self, frame_bgr, mask_u8, t_frame, linear_x, angular_z, label_age):
        if abs(linear_x) < self._min_speed:
            return None
        stem = '%s_%d_%.4f' % (datetime.now().strftime('%Y%m%d%H%M%S%f')[:-3],
                               self._index, angular_z)
        split = self._split_for(self._index)
        frame_path = os.path.join(self.frames_dir, stem + '.jpg')
        mask_path = os.path.join(self.masks_dir, stem + '.png')
        ok = cv2.imwrite(frame_path, frame_bgr)
        ok = cv2.imwrite(mask_path, mask_u8) and ok
        if not ok:
            self._failures += 1
            return None
        self._writer.writerow([self._index, stem + '.jpg', stem + '.png',
                               '%.3f' % t_frame, '%.4f' % linear_x,
                               '%.4f' % angular_z, '%.3f' % label_age, split])
        self._f.flush()
        if split == 'test':
            self._test += 1
        else:
            self._train += 1
        self._index += 1
        return frame_path

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._f.close()