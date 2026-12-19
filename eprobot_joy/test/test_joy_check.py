import unittest

from scripts.joy_check import SamplePairer, check_samples


class TestSamplePairer(unittest.TestCase):
    def test_pairs_cmd_with_same_tick_joy_axes(self):
        # 节点每拍先发 cmd_vel 再发 joy，joy 的 axes 正是该拍 cmd 的输入
        p = SamplePairer()
        p.on_cmd(-0.2, 1.0)
        s = p.on_joy([0.0, 0.5, 0.8, 0.0])
        self.assertEqual(s, {'v': -0.2, 'w': 1.0, 'right': 0.8, 'left_v': 0.5})

    def test_joy_without_pending_cmd_is_dropped(self):
        p = SamplePairer()
        self.assertIsNone(p.on_joy([0.0, 0.5, 0.8, 0.0]))
        p.on_cmd(0.1, 0.0)
        self.assertEqual(p.on_joy([0.0, 0.0, 0.0, 0.0])['v'], 0.1)

    def test_stale_joy_axes_are_not_reused(self):
        # 上一拍的 axes 不得配到这一拍的 cmd（防止倒车判据出现假阳/假阴）
        p = SamplePairer()
        p.on_cmd(0.2, 0.0)
        p.on_joy([0.0, -0.5, 0.0, 0.0])
        p.on_cmd(-0.2, 1.0)          # 新 cmd 未配对
        s = p.on_joy([0.0, 0.5, 0.8, 0.0])
        self.assertEqual(s['v'], -0.2)   # 配的是新 cmd + 新 axes
        self.assertEqual(s['right'], 0.8)

    def test_short_joy_axes_are_ignored(self):
        p = SamplePairer()
        p.on_cmd(0.2, 0.0)
        self.assertIsNone(p.on_joy([0.0, 0.0]))


class TestCheckSamples(unittest.TestCase):
    def test_clean_run_has_no_failure(self):
        s = [{'v': 0.2, 'w': 0.0, 'right': 0.0, 'left_v': -0.5},
             {'v': 0.4, 'w': -1.2, 'right': 0.5, 'left_v': -1.0}]
        r = check_samples(s, 0.4, 2.4)
        self.assertEqual(r['failures'], [])
        self.assertAlmostEqual(r['max_v'], 0.4)
        self.assertAlmostEqual(r['max_w'], 1.2)

    def test_over_speed_and_over_turn_are_reported(self):
        s = [{'v': 0.9, 'w': 3.0, 'right': 1.0, 'left_v': -1.0}]
        r = check_samples(s, 0.4, 2.4)
        self.assertEqual(len(r['failures']), 2)

    def test_reverse_omega_sign_must_follow_right_stick(self):
        bad = [{'v': -0.2, 'w': -1.0, 'right': 0.8, 'left_v': 0.5}]
        self.assertTrue(check_samples(bad, 0.4, 2.4)['failures'])
        good = [{'v': -0.2, 'w': 1.0, 'right': 0.8, 'left_v': 0.5}]
        self.assertEqual(check_samples(good, 0.4, 2.4)['failures'], [])

    def test_deadband_violation_is_reported(self):
        s = [{'v': 0.03, 'w': 0.0, 'right': 0.0, 'left_v': -0.1}]
        self.assertTrue(check_samples(s, 0.4, 2.4)['failures'])


if __name__ == '__main__':
    unittest.main()
