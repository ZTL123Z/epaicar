import csv
import os
import shutil
import tempfile
import unittest

import numpy as np

from e2e_dl.collector import LinkWatch, Recorder
from e2e_dl.config import PerspectiveConfig
from e2e_dl.labels import CmdState
from e2e_dl.session import SessionStore

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(HERE, 'config', 'perspective.json')
HSV_CONFIG = os.path.join(HERE, 'config', 'hsv.json')
FRAME = np.zeros((120, 160, 3), np.uint8)


def _state(t=1.0, lin=0.2, ang=0.1):
    s = CmdState()
    s.push(t, lin, ang)
    return s


class TestRecorder(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.rec = Recorder(SessionStore(self.root), PerspectiveConfig.load(CONFIG))
        self.addCleanup(self.rec.stop)

    def test_not_recording_writes_nothing(self):
        self.assertIsNone(self.rec.on_frame(FRAME, 1.05, _state()))
        self.assertEqual(os.listdir(self.root), [])

    def test_start_saves_color_and_mask(self):
        session = self.rec.start()
        path = self.rec.on_frame(FRAME, 1.05, _state())
        self.assertTrue(os.path.isfile(path))
        mask_path = os.path.join(session, 'masks', os.path.basename(path)[:-4] + '.png')
        self.assertTrue(os.path.isfile(mask_path))
        self.assertTrue(os.path.isfile(os.path.join(session, 'labels.csv')))
        self.rec.stop()
        self.assertFalse(self.rec.recording)

    def test_stationary_is_skipped(self):
        self.rec.start()
        self.assertIsNone(self.rec.on_frame(FRAME, 1.05, _state(lin=0.01)))
        self.assertEqual(self.rec.writer.count, 0)
        self.assertEqual(os.listdir(os.path.join(self.rec.writer.session_dir, 'frames')), [])
        self.assertEqual(os.listdir(os.path.join(self.rec.writer.session_dir, 'masks')), [])

    def test_restart_creates_new_session(self):
        self.rec.start()
        first = self.rec.writer.session_dir
        self.rec.stop()
        self.rec.start()
        self.assertNotEqual(first, self.rec.writer.session_dir)

    def test_stopped_recorder_does_not_write(self):
        self.rec.start()
        self.rec.stop()
        self.assertIsNone(self.rec.on_frame(FRAME, 1.05, _state()))

    def test_warp_output_size(self):
        out = self.rec.warp(np.zeros((1080, 1920, 3), np.uint8))
        self.assertEqual(out.shape, (120, 160, 3))

    def test_split_interleaves_and_is_time_adjacent(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        rec = Recorder(SessionStore(root), PerspectiveConfig.load(CONFIG),
                       test_every=3, hsv_config=HSV_CONFIG)
        self.addCleanup(rec.stop)
        session = rec.start()
        for i in range(6):
            rec.on_frame(FRAME, 10.05 + i * 0.1, _state(t=10.0 + i * 0.1, ang=0.1 + 0.01 * i))
        writer = rec.writer
        rec.stop()
        with open(os.path.join(session, 'labels.csv'), newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['split'] for r in rows],
                         ['train', 'train', 'test', 'train', 'train', 'test'])
        # test 帧的时间戳夹在相邻 train 帧之间（时间相邻）
        t1, t2, t3 = (float(rows[i]['t_frame']) for i in (1, 2, 3))
        self.assertLessEqual(t1, t2)
        self.assertLessEqual(t2, t3)
        self.assertEqual(writer.count_train, 4)
        self.assertEqual(writer.count_test, 2)


class TestLinkWatch(unittest.TestCase):
    def test_warns_once_after_timeout(self):
        w = LinkWatch(timeout=3.0)
        self.assertFalse(w.check(100.0, None))
        self.assertFalse(w.check(103.0, None))
        self.assertTrue(w.check(103.1, None))
        self.assertFalse(w.check(104.0, None))

    def test_fresh_cmd_does_not_warn(self):
        w = LinkWatch(timeout=3.0)
        w.check(100.0, 100.0)
        self.assertFalse(w.check(102.0, 101.9))