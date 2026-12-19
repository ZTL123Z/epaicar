import csv
import os
import shutil
import tempfile
import types
import unittest

import cv2
import numpy as np

import e2e_dl.session as session_mod
from e2e_dl.session import FrameWriter, SessionStore


def _frame():
    f = np.zeros((120, 160, 3), np.uint8)
    f[:, :, 1] = 180
    return f


def _mask():
    return np.zeros((120, 160), np.uint8)


def _rows(csv_dir):
    with open(os.path.join(csv_dir, 'labels.csv'), newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


class TestSessionStore(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_create_makes_unique_session_dirs(self):
        store = SessionStore(self.root)
        a = store.create()
        b = store.create()
        self.assertTrue(os.path.isdir(a) and os.path.isdir(b))
        self.assertTrue(os.path.basename(a).startswith('session_'))
        self.assertNotEqual(a, b)

    def test_create_suffix_within_same_second(self):
        old = session_mod.time
        session_mod.time = types.SimpleNamespace(strftime=lambda fmt: '20261216_120000')
        try:
            store = SessionStore(self.root)
            a = store.create()
            b = store.create()
            c = store.create()
        finally:
            session_mod.time = old
        self.assertEqual(os.path.basename(b), os.path.basename(a) + '_2')
        self.assertEqual(os.path.basename(c), os.path.basename(a) + '_3')


class TestFrameWriter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.w = FrameWriter(self.dir)
        self.addCleanup(self.w.close)

    def test_add_writes_jpg_mask_and_csv_row(self):
        p = self.w.add(_frame(), _mask(), 100.5, 0.2, -0.3, 0.02)
        self.assertTrue(os.path.isfile(p))
        self.assertRegex(os.path.basename(p), r'^\d{17}_0_-0\.3000\.jpg$')
        mask_path = os.path.join(self.dir, 'masks',
                                 os.path.basename(p)[:-4] + '.png')
        self.assertTrue(os.path.isfile(mask_path))
        m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        self.assertEqual(m.shape, (120, 160))
        img = cv2.imread(p)
        self.assertEqual(img.shape, (120, 160, 3))
        rows = _rows(self.dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['filename'], os.path.basename(p))
        self.assertEqual(rows[0]['mask'], os.path.basename(mask_path))
        self.assertEqual(rows[0]['t_frame'], '100.500')
        self.assertEqual(rows[0]['linear_x'], '0.2000')
        self.assertEqual(rows[0]['angular_z'], '-0.3000')
        self.assertEqual(rows[0]['label_age'], '0.020')
        self.assertEqual(rows[0]['split'], 'train')

    def test_straight_frame_is_saved(self):
        self.assertIsNotNone(self.w.add(_frame(), _mask(), 1.0, 0.2, 0.0, 0.0))

    def test_stationary_frame_is_skipped(self):
        self.assertIsNone(self.w.add(_frame(), _mask(), 1.0, 0.01, 0.5, 0.0))
        self.assertEqual(self.w.count, 0)
        self.assertEqual(_rows(self.dir), [])
        self.assertEqual(os.listdir(os.path.join(self.dir, 'frames')), [])
        self.assertEqual(os.listdir(os.path.join(self.dir, 'masks')), [])

    def test_index_increments(self):
        p0 = self.w.add(_frame(), _mask(), 1.0, 0.2, 0.1, 0.0)
        p1 = self.w.add(_frame(), _mask(), 1.1, 0.2, 0.2, 0.0)
        self.assertRegex(os.path.basename(p0), r'^\d{17}_0_0\.1000\.jpg$')
        self.assertRegex(os.path.basename(p1), r'^\d{17}_1_0\.2000\.jpg$')
        self.assertEqual(self.w.count, 2)

    def test_every_10_marks_one_in_ten_as_test(self):
        for i in range(10):
            self.w.add(_frame(), _mask(), 1.0 + i * 0.1, 0.2, 0.1, 0.0)
        rows = _rows(self.dir)
        self.assertEqual([r['split'] for r in rows], ['train'] * 9 + ['test'])
        self.assertEqual(self.w.count_train, 9)
        self.assertEqual(self.w.count_test, 1)
        self.assertEqual(rows[9]['index'], '9')

    def test_test_every_disabled(self):
        w0 = FrameWriter(os.path.join(tempfile.mkdtemp()), test_every=0)
        self.addCleanup(w0.close)
        for _ in range(3):
            w0.add(_frame(), _mask(), 1.0, 0.2, 0.1, 0.0)
        self.assertEqual([r['split'] for r in _rows(w0.session_dir)], ['train'] * 3)
        w1 = FrameWriter(os.path.join(tempfile.mkdtemp()), test_every=1)
        self.addCleanup(w1.close)
        for _ in range(3):
            w1.add(_frame(), _mask(), 1.0, 0.2, 0.1, 0.0)
        self.assertEqual([r['split'] for r in _rows(w1.session_dir)], ['train'] * 3)

    def test_imwrite_failure_is_counted(self):
        old = session_mod.cv2
        session_mod.cv2 = types.SimpleNamespace(imwrite=lambda *a, **k: False)
        try:
            self.assertIsNone(self.w.add(_frame(), _mask(), 1.0, 0.2, 0.1, 0.0))
        finally:
            session_mod.cv2 = old
        self.assertEqual(self.w.failures, 1)
        self.assertEqual(self.w.count, 0)
        self.assertEqual(_rows(self.dir), [])