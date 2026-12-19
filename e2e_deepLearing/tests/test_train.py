# -*- coding: utf-8 -*-
import csv
import importlib
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_TOOL = os.path.join(REPO, 'modelsTool')

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _make_lists(tmp):
    """data_dir 下造 train/val/test 列表和对应图片，返回 data_dir。"""
    data_dir = os.path.join(tmp, 'raw')
    lists_dir = os.path.join(data_dir, 'lists')
    os.makedirs(lists_dir)
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = (30, 60, 200)
    for split, n in (('train', 6), ('val', 3), ('test', 3)):
        with open(os.path.join(lists_dir, split + '.txt'), 'w',
                  encoding='utf-8') as f:
            for i in range(n):
                name = 'f_%s_%d.jpg' % (split, i)
                cv2.imwrite(os.path.join(data_dir, name), img)
                f.write('%s %s\n' % (name, '%.3f' % (0.1 * i - 0.1)))
    return data_dir


@unittest.skipUnless(HAVE_TORCH, '需要 torch（车上跳过）')
class TestTrain(unittest.TestCase):

    def test_train_saves_checkpoint_and_log(self):
        tmp = tempfile.mkdtemp()
        try:
            data_dir = _make_lists(tmp)
            out_dir = os.path.join(tmp, 'run')
            for p in (MODELS_TOOL,):
                if p not in sys.path:
                    sys.path.insert(0, p)
            train_mod = importlib.import_module('train')
            rc = train_mod.main(['--data-dir', data_dir, '--out-dir', out_dir,
                                 '--epochs', '2', '--batch-size', '4',
                                 '--input', 'hsv', '--num-workers', '0'])
            self.assertEqual(rc, 0)
            last = os.path.join(out_dir, 'model_last.pth')
            self.assertTrue(os.path.isfile(last))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'log.csv')))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'model_best.pth')))
            ckpt = torch.load(last, map_location='cpu')
            self.assertEqual(ckpt['epoch'], 2)
            self.assertEqual(ckpt['input_mode'], 'hsv')
            self.assertIn('model', ckpt)
            self.assertGreater(ckpt['best_val'], 0.0)
            with open(os.path.join(out_dir, 'log.csv'), encoding='utf-8') as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 3)  # 表头 + 2 轮
            for row in rows[1:]:
                self.assertTrue(row[1] and row[2])
                float(row[1]); float(row[2])
            # 模型可重新加载
            sys.path.insert(0, REPO)
            from e2e_dl.model import AutoDriveNet
            model = AutoDriveNet()
            model.load_state_dict(ckpt['model'])
            x = torch.from_numpy(
                np.zeros((1, 3, 120, 160), np.float32))
            with torch.no_grad():
                pred = model(x)
            self.assertEqual(pred.shape, (1, 1))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_resume_continues_epoch(self):
        tmp = tempfile.mkdtemp()
        try:
            data_dir = _make_lists(tmp)
            out_dir = os.path.join(tmp, 'run')
            for p in (MODELS_TOOL,):
                if p not in sys.path:
                    sys.path.insert(0, p)
            train_mod = importlib.import_module('train')
            rc = train_mod.main(['--data-dir', data_dir, '--out-dir', out_dir,
                                 '--epochs', '1', '--batch-size', '4',
                                 '--num-workers', '0'])
            self.assertEqual(rc, 0)
            rc = train_mod.main(['--data-dir', data_dir, '--out-dir', out_dir,
                                 '--epochs', '3', '--batch-size', '4',
                                 '--resume', os.path.join(out_dir, 'model_last.pth'),
                                 '--num-workers', '0'])
            self.assertEqual(rc, 0)
            ckpt = torch.load(os.path.join(out_dir, 'model_last.pth'),
                              map_location='cpu')
            self.assertEqual(ckpt['epoch'], 3)
            with open(os.path.join(out_dir, 'log.csv'), encoding='utf-8') as f:
                self.assertEqual(len(list(csv.reader(f))), 4)  # 表头 + 3 轮（续训追加不重写）
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()