"""手柄指令的锁帧状态（借鉴 DeepLearning_Car_Demo Data_Coll.py 的锁帧思路）。

订阅线程 push() 更新「当前指令」，采集主循环每帧 snapshot() 一次：同一把锁
下读写，转向指令与图像在同一个循环里同步，每帧恰好配一个取帧瞬间的指令值。
不做时间窗匹配，也不存在「标签过期」跳帧。
"""
import threading


class CmdState(object):
    """锁定读写的 /cmd_vel 最新状态。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._linear_x = 0.0
        self._angular_z = 0.0
        self._t_msg = None
        self._count = 0

    def push(self, t, linear_x, angular_z):
        """订阅回调里调用：更新当前指令（t 为收到消息的本地时刻）。"""
        with self._lock:
            self._linear_x = float(linear_x)
            self._angular_z = float(angular_z)
            self._t_msg = float(t)
            self._count += 1

    def snapshot(self):
        """采集循环里调用：返回 (linear_x, angular_z, t_msg, 收到的消息条数)。"""
        with self._lock:
            return (self._linear_x, self._angular_z, self._t_msg, self._count)