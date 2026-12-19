# -*- coding: utf-8 -*-
"""modelsTool/deploy.py 的单元测试。

车上只有 torch + onnx（缺 onnxsim/onnxruntime），导出链路测试自动跳过；
PC venv 装齐后全跑。
"""
import importlib
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MODELS_TOOL = os.path.join(REPO, 'modelsTool')
if MODELS_TOOL not in sys.path:
    sys.path.insert(0, MODELS_TOOL)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
try:
    import onnx
    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False
try:
    import onnxruntime
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False
try:
    import onnxsim  # noqa: F401
    HAVE_ONNXSIM = True
except ImportError:
    HAVE_ONNXSIM = False

deploy = importlib.import_module('deploy')


class TestBaseName(unittest.TestCase):
    """产物命名带上训练目录名，避免各 run 的 model_best.onnx 互相覆盖。"""

    def test_includes_run_dir(self):
        p = os.path.join(REPO, 'runs', 'train_x', 'model_best.pth')
        self.assertEqual(deploy.base_name(p), 'train_x_model_best')

    def test_repo_root_falls_back_to_stem(self):
        self.assertEqual(deploy.base_name(os.path.join(REPO, 've7.pth')), 've7')

    def test_arbitrary_dir_gets_prefix(self):
        d = os.path.join(tempfile.mkdtemp(), 'train_x')
        os.makedirs(d)
        self.assertEqual(deploy.base_name(os.path.join(d, 'model_best.pth')),
                         'train_x_model_best')


class TestPickDefaultCkpt(unittest.TestCase):

    def test_newest_run_best_over_last(self):
        tmp = tempfile.mkdtemp()
        try:
            runs = os.path.join(tmp, 'runs')
            old = os.path.join(runs, 'train_old')
            new = os.path.join(runs, 'train_new')
            for d in (old, new):
                os.makedirs(d)
            open(os.path.join(old, 'model_last.pth'), 'w').close()
            open(os.path.join(new, 'model_best.pth'), 'w').close()
            open(os.path.join(new, 'model_last.pth'), 'w').close()
            os.utime(old, (1000000, 1000000))
            os.utime(new, (2000000, 2000000))
            self.assertEqual(deploy.pick_default_ckpt(runs),
                             os.path.join(new, 'model_best.pth'))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestFindTrtexec(unittest.TestCase):

    def test_explicit_missing_returns_none(self):
        self.assertIsNone(deploy.find_trtexec('/no/such/trtexec'))

    def test_explicit_existing_returned(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, 'trtexec')
            open(p, 'w').close()
            self.assertEqual(deploy.find_trtexec(p), p)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestOnnxMode(unittest.TestCase):

    def test_missing_onnx_fails_fast(self):
        rc = deploy.main(['--onnx',
                          os.path.join(tempfile.gettempdir(), 'nope.onnx')])
        self.assertEqual(rc, 1)

@unittest.skipUnless(HAVE_TORCH and HAVE_ONNX and HAVE_ORT,
                     '需要 torch + onnx + onnxruntime（车上跳过）')
class TestExportPipeline(unittest.TestCase):
    """从 ckpt 走到 onnx（+简化），并与 PyTorch 对数值、动态 batch。"""

    def test_export_matches_torch(self):
        from e2e_dl.model import AutoDriveNet
        tmp = tempfile.mkdtemp()
        try:
            ckpt_path = os.path.join(tmp, 'train_demo', 'model_last.pth')
            os.makedirs(os.path.dirname(ckpt_path))
            torch.save({'model': AutoDriveNet().state_dict(),
                        'input_mode': 'hsv'}, ckpt_path)
            out_dir = os.path.join(tmp, 'results')
            rc = deploy.main(['--ckpt', ckpt_path, '--out-dir', out_dir])
            self.assertEqual(rc, 0)
            onnx_path = os.path.join(out_dir, 'train_demo_model_last.onnx')
            self.assertTrue(os.path.isfile(onnx_path))
            m = onnx.load(onnx_path)
            self.assertEqual([o.version for o in m.opset_import], [11])
            self.assertLessEqual(m.ir_version, 7)
            if HAVE_ONNXSIM:
                simp = os.path.join(out_dir,
                                    'train_demo_model_last_simplified.onnx')
                self.assertTrue(os.path.isfile(simp))
            target = simp if HAVE_ONNXSIM else onnx_path
            x = np.random.RandomState(0).rand(2, 3, 120, 160).astype(np.float32)
            model = AutoDriveNet()
            model.load_state_dict(
                torch.load(ckpt_path, map_location='cpu')['model'])
            model.eval()
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()
            sess = onnxruntime.InferenceSession(
                target, providers=['CPUExecutionProvider'])
            got = sess.run(None, {'input': x})[0]
            self.assertEqual(got.shape, (2, 1))
            self.assertLess(float(np.max(np.abs(got - ref))), 1e-4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()