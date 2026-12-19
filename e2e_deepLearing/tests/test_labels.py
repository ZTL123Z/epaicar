import time
import unittest

from e2e_dl.labels import CmdState


class TestCmdState(unittest.TestCase):
    def test_initial_snapshot_is_zero(self):
        lin, ang, t_msg, count = CmdState().snapshot()
        self.assertEqual((lin, ang, t_msg, count), (0.0, 0.0, None, 0))

    def test_push_updates_snapshot(self):
        s = CmdState()
        t = time.time()
        s.push(t, 0.2, -0.35)
        lin, ang, t_msg, count = s.snapshot()
        self.assertEqual((lin, ang, count), (0.2, -0.35, 1))
        self.assertAlmostEqual(t_msg, t)

    def test_latest_push_wins(self):
        s = CmdState()
        s.push(1.0, 0.2, 0.1)
        s.push(1.1, 0.3, -0.4)
        lin, ang, t_msg, count = s.snapshot()
        self.assertEqual((lin, ang, t_msg, count), (0.3, -0.4, 1.1, 2))

    def test_snapshot_does_not_consume(self):
        s = CmdState()
        s.push(1.0, 0.2, 0.1)
        s.snapshot()
        self.assertEqual(s.snapshot(), (0.2, 0.1, 1.0, 1))