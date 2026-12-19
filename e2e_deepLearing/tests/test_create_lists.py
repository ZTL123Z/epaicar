# -*- coding: utf-8 -*-
import importlib
import os
import re
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_TOOL = os.path.join(REPO, 'datasetsTool')
sys.path.insert(0, DATASETS_TOOL)

create_data_lists = importlib.import_module('create_data_lists')

_HEADER = ('index,filename,mask,t_frame,linear_x,angular_z,'
           'label_age,split\n')


def _make_session(data_dir, name, angles, splits):
    """angles/splits 等长列表；返回写入的行数。"""
    os.makedirs(os.path.join(data_dir, name, 'frames'))
    os.makedirs(os.path.join(data_dir, name, 'masks'))
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = (30, 60, 200)
    lines = []
    for i, (a, s) in enumerate(zip(angles, splits)):
        stem = '%s_%d_%s.jpg' % (name, i, a)
        cv2.imwrite(os.path.join(data_dir, name, 'frames', stem), img)
        cv2.imwrite(os.path.join(data_dir, name, 'masks',
                                 stem[:-4] + '.png'), img[:, :, 0])
        lines.append('%d,%s,%s,123.0,0.2,%s,0.01,%s\n'
                     % (i, stem, stem[:-4] + '.png', a, s))
    with open(os.path.join(data_dir, name, 'labels.csv'), 'w',
              encoding='utf-8') as f:
        f.write(_HEADER)
        f.writelines(lines)
    return len(lines)


class TestCreateDataLists(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.tmp, 'raw')
        os.makedirs(self.data_dir)
        # session_a: 12 帧（11 train + 1 test），session_b: 8 帧（7 train + 1 test）
        _make_session(self.data_dir, 'session_a',
                      [0.0, 0.0, 0.1, -0.1, 0.2, 0.0, 0.3, -0.2, 0.05, 0.0,
                       0.4, -0.3],
                      ['train'] * 9 + ['test'] + ['train', 'train'])
        _make_session(self.data_dir, 'session_b',
                      [0.1, -0.1, 0.0, 0.25, -0.25, 0.0, 0.35, 0.0],
                      ['train'] * 7 + ['test'])
        self.out_dir = os.path.join(self.tmp, 'lists')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _read(self, name):
        with open(os.path.join(self.out_dir, name), encoding='utf-8') as f:
            return f.read().splitlines()

    def test_merge_respects_split_column(self):
        rc = create_data_lists.main(['--data-dir', self.data_dir,
                                     '--out-dir', self.out_dir])
        self.assertEqual(rc, 0)
        train, test = self._read('train.txt'), self._read('test.txt')
        self.assertEqual(len(train), 18)
        self.assertEqual(len(test), 2)
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'val.txt')))
        for line in train + test:
            m = re.match(r'^(session_\w+/frames/\S+\.jpg) (\S+)$', line)
            self.assertIsNotNone(m, line)
            float(m.group(2))
        self.assertTrue(all(l.startswith('session_a/frames/') for l in train[:11]))
        self.assertTrue(any('session_b/frames/' in l for l in train))

    def test_val_every_moves_every_nth_train_frame(self):
        rc = create_data_lists.main(['--data-dir', self.data_dir,
                                     '--out-dir', self.out_dir,
                                     '--val-every', '6'])
        self.assertEqual(rc, 0)
        train, val, test = (self._read('train.txt'), self._read('val.txt'),
                            self._read('test.txt'))
        self.assertEqual(len(train), 15)
        self.assertEqual(len(val), 3)
        self.assertEqual(len(test), 2)
        paths = {l.split(' ')[0] for l in train + val}
        self.assertEqual(len(paths), 18)

    def test_straight_cap_only_touches_train(self):
        rc = create_data_lists.main(['--data-dir', self.data_dir,
                                     '--out-dir', self.out_dir,
                                     '--straight-max-ratio', '0.3'])
        self.assertEqual(rc, 0)
        train, test = self._read('train.txt'), self._read('test.txt')
        self.assertEqual(len(test), 2)  # 测试集不受降采样影响
        straight = sum(1 for l in train
                       if abs(float(l.split(' ')[1])) <= 0.05)
        self.assertLessEqual(straight, int(0.3 * 18) + 1)
        self.assertLess(len(train), 18)

    def test_missing_image_is_skipped(self):
        victim = os.path.join(self.data_dir, 'session_a', 'frames',
                              'session_a_2_0.1.jpg')
        os.remove(victim)
        rc = create_data_lists.main(['--data-dir', self.data_dir,
                                     '--out-dir', self.out_dir])
        self.assertEqual(rc, 0)
        train, test = self._read('train.txt'), self._read('test.txt')
        self.assertEqual(len(train), 17)
        self.assertEqual(len(test), 2)
        self.assertFalse(any('session_a_2_' in l for l in train + test))

    def test_empty_data_dir_fails(self):
        rc = create_data_lists.main(['--data-dir', os.path.join(self.tmp, 'nope'),
                                     '--out-dir', self.out_dir])
        self.assertEqual(rc, 1)


if __name__ == '__main__':
    unittest.main()