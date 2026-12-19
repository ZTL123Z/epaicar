#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""板上验收：订阅 /joy 与 /cmd_vel，采样后按四条判据检查手柄链路。

只读话题，不发任何消息。failures 非空时退出码 1。
rospy 在 main() 里延迟导入，保证 check_samples 可用裸 python3 单测。
"""

import argparse
import math


def check_samples(samples, max_lin, max_ang, deadband=0.09, min_axis=0.2):
    """检查采样序列，返回 {'max_v','max_w','reverse_checked','failures'}。

    samples 元素: {'v': float, 'w': float, 'right': float, 'left_v': float}
    判定（与 eprobot_joy 的行为一一对应）：
      1) |v| > max_lin + 1e-3        -> 超线速度
      2) |w| > max_ang + 1e-3        -> 超角速度
      3) |v| < deadband 且 v != 0    -> 死区被破坏（应归零）
      4) v < 0 且 |right| > min_axis 且 sign(w) != sign(right)
                                    -> 倒车 ω 符号不符合「翻号」规则
    """
    failures = []
    max_v = 0.0
    max_w = 0.0
    reverse_checked = False
    for s in samples:
        v = s['v']
        w = s['w']
        right = s['right']
        max_v = max(max_v, abs(v))
        max_w = max(max_w, abs(w))
        if abs(v) > max_lin + 1e-3:
            failures.append('max_v %.3f > %.3f' % (abs(v), max_lin))
        if abs(w) > max_ang + 1e-3:
            failures.append('max_w %.3f > %.3f' % (abs(w), max_ang))
        if abs(v) < deadband and v != 0.0:
            failures.append('deadband violated (v=%.4f)' % v)
        if v < 0 and abs(right) > min_axis:
            reverse_checked = True
            if math.copysign(1.0, w) != math.copysign(1.0, right):
                failures.append('reverse omega sign (v=%.3f w=%.3f right=%.3f)'
                                % (v, w, right))
    return {'max_v': max_v, 'max_w': max_w,
            'reverse_checked': reverse_checked, 'failures': failures}


class SamplePairer(object):
    """把每拍 /cmd_vel 与同一拍的 /joy axes 精确配对。

    节点在一个循环里先用当前轴值算出 cmd_vel 发布，再发布携带同一组轴值的
    /joy，所以「收到 /joy 时手头最近一条未配对的 cmd」就是同拍数据。按别的
    顺序配对会把旧轴值配进新速度，倒车符号判据就会假阳/假阴。
    """

    def __init__(self):
        self._pending = None  # (v, w) 或 None

    def on_cmd(self, v, w):
        self._pending = (v, w)

    def on_joy(self, axes):
        if self._pending is None or len(axes) < 4:
            return None
        v, w = self._pending
        self._pending = None
        return {'v': v, 'w': w, 'right': axes[2], 'left_v': axes[1]}


def main(argv=None):
    import rospy
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Joy

    p = argparse.ArgumentParser(description='eprobot_joy on-car acceptance check')
    p.add_argument('--duration', type=float, default=20.0)
    p.add_argument('--max-lin', type=float, default=0.4)
    p.add_argument('--max-ang', type=float, default=2.4)
    args = p.parse_args(argv)

    state = {'samples': [], 'pairer': SamplePairer()}

    def on_joy(msg):
        s = state['pairer'].on_joy(list(msg.axes))
        if s is not None:
            state['samples'].append(s)

    def on_cmd(msg):
        state['pairer'].on_cmd(msg.linear.x, msg.angular.z)

    rospy.init_node('joy_check', anonymous=True)
    rospy.Subscriber('joy', Joy, on_joy)
    rospy.Subscriber('cmd_vel', Twist, on_cmd)
    rospy.loginfo('sampling for %.0f s: push sticks, also drive in REVERSE '
                  'while steering right', args.duration)
    rospy.sleep(args.duration)

    r = check_samples(state['samples'], args.max_lin, args.max_ang)
    print('max_v %.3f  max_w %.3f  reverse_checked %s  failures: %d'
          % (r['max_v'], r['max_w'], r['reverse_checked'], len(r['failures'])))
    for f in r['failures']:
        print('  - %s' % f)
    if not r['reverse_checked']:
        print('  - WARNING: no reverse+steer sample seen; rerun with reverse driving')
    return 1 if r['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
