import csv
import os
import shutil
import sys
import tempfile
import time
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(HERE, 'config', 'perspective.json')
FRAME = np.zeros((120, 160, 3), np.uint8)


class _StopLoop(Exception):
    pass


class _State(object):
    def reset(self):
        self.shutdown = False
        self.subs = []
        self.logs = []
        self.warn_throttles = 0
        self.rate_sleeps = 0
        self.myargv = ['data_collect.py']
        self.max_sleeps = 60


STATE = _State()
STATE.reset()


def _install_fake_ros():
    rospy = types.ModuleType('rospy')
    rospy.init_node = lambda *a, **k: None

    def _subscriber(topic, msg_type, cb):
        STATE.subs.append((topic, cb))

    rospy.Subscriber = _subscriber
    rospy.is_shutdown = lambda: STATE.shutdown
    rospy.loginfo = lambda *a: STATE.logs.append(('info', a))
    rospy.logwarn = lambda *a: STATE.logs.append(('warn', a))
    rospy.logerr = lambda *a: STATE.logs.append(('err', a))

    def _throttle(period, *a):
        STATE.warn_throttles += 1
        STATE.logs.append(('warn_throttle', a))

    rospy.logwarn_throttle = _throttle

    class _Rate(object):
        def __init__(self, hz):
            self.hz = hz

        def sleep(self):
            STATE.rate_sleeps += 1
            if STATE.rate_sleeps > STATE.max_sleeps:
                raise _StopLoop()

    rospy.Rate = _Rate
    rospy.myargv = lambda: STATE.myargv
    sys.modules['rospy'] = rospy

    gm = types.ModuleType('geometry_msgs')
    gm_msg = types.ModuleType('geometry_msgs.msg')

    class Twist(object):
        def __init__(self):
            self.linear = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.angular = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)

    gm_msg.Twist = Twist
    gm.msg = gm_msg
    sys.modules['geometry_msgs'] = gm
    sys.modules['geometry_msgs.msg'] = gm_msg


_install_fake_ros()
_DATASETS_TOOL = os.path.join(HERE, 'datasetsTool')
if _DATASETS_TOOL not in sys.path:
    sys.path.insert(0, _DATASETS_TOOL)
import data_collect  # noqa: E402
import e2e_dl.session as session_mod  # noqa: E402


class _FakeCapture(object):
    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = 0

    def isOpened(self):
        return self.opened

    def read(self):
        if self.frames:
            return self.frames.pop(0)
        return False, None

    def release(self):
        self.released += 1


class _FakeCv2(object):
    def __init__(self, capture):
        self.capture = capture
        self.imshow_calls = 0
        self.destroy_calls = 0

    def VideoCapture(self, index):
        return self.capture

    def imshow(self, *a):
        self.imshow_calls += 1

    def waitKey(self, ms):
        return 0

    def destroyAllWindows(self):
        self.destroy_calls += 1

    def resize(self, img, size, interpolation=None):
        raise AssertionError('resize must not be called when --no-display is set')


def _keys_class(script):
    class _FakeKeys(object):
        def __init__(self, fd=None):
            self.fd = fd
            self.script = [list(item) for item in script]
            self.restored = 0

        def poll(self):
            return self.script.pop(0) if self.script else []

        def restore(self):
            self.restored += 1

        def cooked(self):
            return self

    return _FakeKeys


class _NodeTestBase(unittest.TestCase):
    def setUp(self):
        STATE.reset()
        self.out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.out, True)
        self._orig_cv2 = data_collect.cv2
        self._orig_keys = data_collect.TerminalKeys
        self.addCleanup(setattr, data_collect, 'cv2', self._orig_cv2)
        self.addCleanup(setattr, data_collect, 'TerminalKeys', self._orig_keys)

    def _run(self, capture, script):
        data_collect.cv2 = _FakeCv2(capture)
        data_collect.TerminalKeys = _keys_class(script)
        args = data_collect.build_parser().parse_args(
            ['--no-display', '--out-dir', self.out, '--config', CONFIG])
        self.dc = data_collect.DataCollector(args)
        self.dc.cmd.push(time.time(), 0.2, 0.1)
        return self.dc.run()

    def _log_lines(self, kind):
        return [a[0] for k, a in STATE.logs if k == kind]


class TestNodeRun(_NodeTestBase):
    def test_enter_starts_q_stops_x_quits(self):
        cap = _FakeCapture([(True, FRAME)] * (data_collect.WARMUP_FRAMES + 4))
        self.assertEqual(self._run(cap, [['\r'], [], ['q'], ['x']]), 0)
        dirs = os.listdir(self.out)
        self.assertEqual(len(dirs), 1)
        sess = os.path.join(self.out, dirs[0])
        self.assertEqual(len(os.listdir(os.path.join(sess, 'frames'))), 2)
        self.assertEqual(len(os.listdir(os.path.join(sess, 'masks'))), 2)
        with open(os.path.join(sess, 'labels.csv'), encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(r['split'] for r in rows), ['train', 'train'])
        self.assertTrue(all(os.path.isfile(os.path.join(sess, 'masks', r['mask']))
                            for r in rows))
        self.assertEqual(cap.released, 1)
        infos = self._log_lines('info')
        self.assertTrue(any('开始录制' in line for line in infos))
        self.assertTrue(any('结束录制' in line for line in infos))

    def test_camera_read_failure_does_not_block_quit(self):
        cap = _FakeCapture([(False, None)] * 100)
        self.assertEqual(self._run(cap, [[], [], ['x']]), 0)
        self.assertGreaterEqual(STATE.warn_throttles, 1)
        self.assertEqual(cap.released, 1)

    def test_write_failure_is_counted_and_warned_once(self):
        old = session_mod.cv2
        session_mod.cv2 = types.SimpleNamespace(imwrite=lambda *a, **k: False)
        try:
            cap = _FakeCapture([(True, FRAME)] * (data_collect.WARMUP_FRAMES + 2))
            self.assertEqual(self._run(cap, [['\r'], [], ['x']]), 0)
        finally:
            session_mod.cv2 = old
        self.assertEqual(self.dc.rec.write_failures, 2)
        warns = [line for line in self._log_lines('warn') if '写盘失败' in line]
        self.assertEqual(len(warns), 1)
        infos = [a for k, a in STATE.logs if k == 'info']
        self.assertTrue(any(a[0].startswith('本次运行写盘失败') and a[1] == 2 for a in infos))

    def test_camera_open_failure_returns_one(self):
        cap = _FakeCapture([], opened=False)
        self.assertEqual(self._run(cap, []), 1)
        self.assertTrue(any('打不开摄像头' in line for line in self._log_lines('err')))
        self.assertEqual(cap.released, 0)

class TestCollectorHelpers(_NodeTestBase):
    def test_blank_frame_is_warned(self):
        white = np.full((120, 160, 3), 255, np.uint8)
        cap = _FakeCapture([(True, white)] * data_collect.WARMUP_FRAMES)
        self.assertEqual(self._run(cap, [['x']]), 0)
        self.assertTrue(any('WARNING: frame looks blank' in line
                            for line in self._log_lines('warn')))

    def test_short_warmup_is_warned(self):
        cap = _FakeCapture([(True, FRAME)] * 5)
        self.assertEqual(self._run(cap, [['x']]), 0)
        self.assertTrue(any('预热只读到 5/30' in line
                            for line in self._log_lines('warn')))

    def test_confirm_keep_delete_and_keep(self):
        d1 = tempfile.mkdtemp()
        d2 = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d1, True)
        self.addCleanup(shutil.rmtree, d2, True)
        self.assertEqual(data_collect.confirm_keep([d1, d2], ask=lambda p: 'n'), 'deleted')
        self.assertFalse(os.path.isdir(d1) or os.path.isdir(d2))
        d3 = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d3, True)
        self.assertEqual(data_collect.confirm_keep([d3], ask=lambda p: ''), 'kept')
        self.assertTrue(os.path.isdir(d3))

    def test_cmd_callback_reads_twist_fields(self):
        data_collect.cv2 = _FakeCv2(_FakeCapture([]))
        data_collect.TerminalKeys = _keys_class([])
        args = data_collect.build_parser().parse_args(
            ['--no-display', '--out-dir', self.out, '--config', CONFIG])
        dc = data_collect.DataCollector(args)
        msg = types.SimpleNamespace(linear=types.SimpleNamespace(x=0.2),
                                    angular=types.SimpleNamespace(z=-0.35))
        dc.on_cmd(msg)
        lin, ang, t_msg, count = dc.cmd.snapshot()
        self.assertEqual((lin, ang, count), (0.2, -0.35, 1))
        self.assertIsNotNone(t_msg)
