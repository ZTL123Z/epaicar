#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""yolo_sing_publisher.py —— DeepStream 的 yolosign.txt -> /yolo_sign (e2e/YoloSign)。

读 yolosign.txt（首行 timestamp，其后每行 "类号:面积"，见 yolo.md §4），
按车端 labels.txt 把类号映射成 sign_type 名字后发布；3/6 都发 'turn'
（不分左右）；9（匝道）不发。**低于本文件开头 SIGN_AREA_THRESHOLDS 的检测
直接丢掉**；红/绿灯 0.1 s、行人 0.5 s、其它 5 s 节流。动作（停车/降速）
由 car_line.py 做，它的文件开头是动作参数。
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from e2e_dl.signs import SIGN_FILE_DEFAULT, SignStream, read_signs

# ===================== 标志面积阈值（现场调整就改这里）=====================
# 面积 = 检出框在 160x120 模型输入图上的像素面积（宽*高）。低于阈值就当作没看到，
# 不会发到 car_line.py。类别号 = 车上 labels.txt 的行号：
#   0 人行横道  1 限速  2 解除限速  3 右转  4 红灯  5 绿灯
#   6 左转     7 行人  8 警告      9 匝道(不用)  10 路障
# 默认值 = velpub 那套 + 2026-12-19 车上现场调（0 人行横道 1500、4 红灯 2000）。
# 3/6 都发 turn（不分左右）。
SIGN_AREA_THRESHOLDS = {
    0: 1500,   # 人行横道（车上现场调）
    1: 1000,   # 限速
    2: 2000,   # 解除限速
    3: 3500,   # 右转（car_line 只记录）
    4: 2000,   # 红灯（车上现场调）
    5: 6000,   # 绿灯
    6: 2000,   # 左转（car_line 只记录）
    7: 4500,   # 行人
    8: 2400,   # 警告（car_line 只记录）
    10: 100,   # 路障（car_line 只记录）
}
# ===========================================================================

PUBLISH_RATE_HZ = 10.0


def build_parser():
    ap = argparse.ArgumentParser(description='yolosign.txt -> /yolo_sign (e2e/YoloSign)')
    ap.add_argument('--file', default=SIGN_FILE_DEFAULT)
    ap.add_argument('--topic', default='/yolo_sign')
    ap.add_argument('--rate', type=float, default=PUBLISH_RATE_HZ)
    ap.add_argument('--filter-default', dest='filter_default', type=float, default=5.0)
    ap.add_argument('--filter-person', dest='filter_person', type=float, default=0.5)
    ap.add_argument('--filter-light', dest='filter_light', type=float, default=0.1)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    import rospy
    from e2e.msg import YoloSign

    rospy.init_node('yolo_sign_publisher', anonymous=True)
    pub = rospy.Publisher(args.topic, YoloSign, queue_size=10)
    rate = rospy.Rate(args.rate)
    stream = SignStream(filter_default=args.filter_default,
                        filter_person=args.filter_person,
                        filter_light=args.filter_light,
                        thresholds=SIGN_AREA_THRESHOLDS)   # 面积阈值在本文件开头
    try:
        with open(args.file, 'w') as f:
            f.write('timestamp\n')
    except (IOError, OSError) as e:
        rospy.logwarn('清空标志文件失败: %s', e)
    rospy.loginfo('yolo_sign_publisher: %s -> %s（%.0f Hz）', args.file, args.topic, args.rate)
    while not rospy.is_shutdown():
        for sign, area in stream.poll(read_signs(args.file), rospy.get_time()):
            msg = YoloSign()
            msg.sign_type = sign
            msg.area = float(area)
            msg.stamp = rospy.Time.now()
            pub.publish(msg)
            rospy.loginfo('标志 %s area=%.0f', sign, area)
        rate.sleep()


if __name__ == '__main__':
    main()