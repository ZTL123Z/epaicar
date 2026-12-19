"""e2e_deepLearing 数据采集节点 v2：锁帧同步 + 二进制掩码 + train/test 交错抽帧。

结合两个来源的优点：
- e2e/data_collect_keyboard3.py（车上验证可正常跑）：ROS /cmd_vel 订阅 +
  config/perspective.json 透视，依赖最新指令值，链路简单可靠；
- DeepLearning_Car_Demo Data_Coll.py 的锁帧：手柄转向指令与图像在同一个
  循环里加锁同步，每帧恰好配一个「取帧瞬间」的指令（e2e_dl.labels.CmdState），
  不做时间窗匹配，不存在标签过期跳帧。

每帧产出（尺寸 = cfg.out_size，默认 160x120）：
  frames/<YYYYmmddHHMMSSmmm>_<index>_<angular_z>.jpg   彩色透视小图（BGR）
  masks/<同名>.png                                      二进制掩码 0/255，阈值来自
                                                       config/hsv.json（hsv_s.py 标定）
  labels.csv  index,filename,mask,t_frame,linear_x,angular_z,label_age,split

train/test 划分：--test-every N（默认 10）每 N 帧抽 1 帧 split=test，其余
train；同一 session 内交错，测试帧与训练帧时间上相邻（避免按时间段划分造成
分布漂移）。--test-every 0/1 关闭抽帧。

采集规则：|linear_x| >= --min-speed 才保存（静止不采）；
键盘：Enter 开始一段、q 结束一段、x 退出；Ctrl+C 退出时询问是否保留数据。
"""
import argparse
import os
import shutil
import sys
import time

import cv2
import rospy
from geometry_msgs.msg import Twist

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from e2e_dl.collector import LinkWatch, Recorder
from e2e_dl.config import PerspectiveConfig
from e2e_dl.keys import TerminalKeys, classify
from e2e_dl.labels import CmdState
from e2e_dl.session import SessionStore

WARMUP_FRAMES = 30      # 丢弃前 N 帧，等自动曝光稳定
MAX_READ_TRIES = 100
PREVIEW_SIZE = (480, 360)


def build_parser():
    parser = argparse.ArgumentParser(
        description='e2e_dl 数据采集（锁帧 + 二进制掩码 + test 抽帧）')
    parser.add_argument('--config', default=os.path.join(HERE, 'config', 'perspective.json'))
    parser.add_argument('--hsv-config', default=os.path.join(HERE, 'config', 'hsv.json'),
                        help='二进制掩码的 HSV 阈值文件（hsv_s.py 标定后保存）')
    parser.add_argument('--cam', type=int, default=0)
    parser.add_argument('--cmd-topic', default='/cmd_vel')
    parser.add_argument('--out-dir', default=os.path.join(HERE, 'data', 'raw'))
    parser.add_argument('--rate', type=float, default=10.0)
    parser.add_argument('--min-speed', type=float, default=0.05)
    parser.add_argument('--test-every', type=int, default=10,
                        help='每 N 帧抽 1 帧做 test（与训练帧时间相邻）；0/1 关闭')
    parser.add_argument('--cmd-timeout', type=float, default=3.0)
    parser.add_argument('--no-display', action='store_true')
    return parser


def frame_warning(frame_bgr):
    """画面全白/全黑时返回告警文字，否则返回 None。"""
    mean = float(frame_bgr.mean())
    if mean > 235.0 or mean < 15.0:
        return ('WARNING: frame looks blank/overexposed (mean=%.0f) - check camera index '
                '(--cam 1) / lighting / lens cap' % mean)
    return None


def open_camera(cam_index, warmup=WARMUP_FRAMES):
    """打开摄像头并丢弃前 warmup 帧，返回 (cap, 最后一帧 | None, 预热成功帧数)。"""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        return cap, None, 0
    frame, good = None, 0
    for _ in range(MAX_READ_TRIES):
        ret, f = cap.read()
        if not ret:
            continue
        frame, good = f, good + 1
        if good >= warmup:
            break
    return cap, frame, good


def confirm_keep(sessions, ask=input):
    """Ctrl+C 退出时询问是否保留本次采集的数据（n 删除）。返回 'deleted' 或 'kept'。"""
    ans = ask('保留本次采集的数据吗？(y/n，默认为 y): ')
    if ans.strip().lower() == 'n':
        for s in sessions:
            shutil.rmtree(s, ignore_errors=True)
        print('已删除本次采集数据')
        return 'deleted'
    print('已保留本次采集数据')
    return 'kept'


class DataCollector:
    def __init__(self, args):
        rospy.init_node('e2e_dl_data_collect', anonymous=True)
        self.args = args
        self.cmd = CmdState()
        self.rec = Recorder(SessionStore(args.out_dir), PerspectiveConfig.load(args.config),
                            args.min_speed, args.test_every, args.hsv_config)
        self.watch = LinkWatch(args.cmd_timeout)
        self.sessions = []
        self._write_warned = False
        rospy.Subscriber(args.cmd_topic, Twist, self.on_cmd)

    def on_cmd(self, msg):
        # 订阅线程：只更新锁内的「当前指令」；主循环每帧 snapshot（锁帧）。
        self.cmd.push(time.time(), msg.linear.x, msg.angular.z)

    def run(self):
        cap, frame, good = open_camera(self.args.cam)
        if not cap.isOpened():
            rospy.logerr('打不开摄像头 %s（Jetson 常有两个节点，画面空白可换 --cam %d）',
                         self.args.cam, 1 - self.args.cam)
            return 1
        if good < WARMUP_FRAMES:
            rospy.logwarn('摄像头预热只读到 %d/%d 帧' % (good, WARMUP_FRAMES))
        if frame is not None:
            warn = frame_warning(frame)
            if warn is not None:
                rospy.logwarn(warn)
        rospy.loginfo('掩码阈值=%s；每 %d 帧抽 1 帧做 test；min_speed=%.2f',
                      self.args.hsv_config, self.args.test_every, self.args.min_speed)
        rospy.loginfo('摄像头就绪，等待按键：Enter 开始录制，q 结束当前段，x 退出')
        fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        keys = TerminalKeys(fd)
        rate = rospy.Rate(self.args.rate)
        quit_flag = False
        try:
            while not rospy.is_shutdown():
                for action in classify(keys.poll()):
                    if action == 'enter' and not self.rec.recording:
                        session = self.rec.start()
                        self.sessions.append(session)
                        rospy.loginfo('开始录制: %s', session)
                    elif action == 'end_lap' and self.rec.recording:
                        writer = self.rec.writer
                        self.rec.stop()
                        rospy.loginfo('结束录制: %d 帧（train %d，test %d，写盘失败累计 %d）',
                                      writer.count, writer.count_train,
                                      writer.count_test, self.rec.write_failures)
                    elif action == 'quit':
                        quit_flag = True
                if quit_flag:
                    break
                ret, frame = cap.read()
                if not ret:
                    rospy.logwarn_throttle(5.0, '摄像头读帧失败')
                    rate.sleep()
                    continue
                t_frame = time.time()
                warped = self.rec.warp(frame)
                # 锁帧：取帧瞬间的手柄指令（LinkWatch 仅用 t_msg 做链路监测）
                _, _, t_msg, _ = self.cmd.snapshot()
                if self.watch.check(t_frame, t_msg):
                    rospy.logwarn('超过 %.1f 秒没有收到 %s 消息，请检查 --cmd-topic',
                                  self.args.cmd_timeout, self.args.cmd_topic)
                self.rec.on_frame(warped, t_frame, self.cmd)
                if self.rec.write_failures and not self._write_warned:
                    rospy.logwarn('写盘失败 %d 帧（磁盘满或权限？）', self.rec.write_failures)
                    self._write_warned = True
                if not self.args.no_display:
                    cv2.imshow('color', cv2.resize(warped, PREVIEW_SIZE,
                                                   interpolation=cv2.INTER_NEAREST))
                    cv2.waitKey(1)
                rate.sleep()
        finally:
            self.rec.stop()
            if self.rec.write_failures:
                rospy.loginfo('本次运行写盘失败 %d 帧', self.rec.write_failures)
            cap.release()
            keys.restore()
            cv2.destroyAllWindows()
        return 0


def main():
    args = build_parser().parse_args(rospy.myargv()[1:])
    collector = DataCollector(args)
    rc = collector.run()
    if rc == 0 and rospy.is_shutdown() and collector.sessions and sys.stdin.isatty():
        confirm_keep(collector.sessions)
    return rc


if __name__ == '__main__':
    sys.exit(main())