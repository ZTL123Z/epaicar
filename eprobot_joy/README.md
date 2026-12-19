# eprobot_joy

PS2 手柄遥控节点：直读 `/dev/input/js0`，把摇杆映射成 `geometry_msgs/Twist` 发到 `cmd_vel`（20 Hz）。
2026-12 加固版：拔手柄立刻发一帧零速并每秒重连、读错误分类（不再刷屏）、加速键有上限、新增 `joy` 话题回反馈。

## 冻结接口（对接外部的一律未动）

| 项 | 值 | 说明 |
|---|---|---|
| 话题 `cmd_vel` | `geometry_msgs/Twist`，队列 1000，20 Hz | 名字/频率与旧版完全一致 |
| `~joystick_device` | `/dev/input/js0` | 设备路径 |
| `~maxLinear_x` | 代码默认 `0.4` / launch `0.15` | 最大线速度 m/s（2026-12-17 起采集默认 0.15） |
| `~maxLinear_y` | 代码默认 `0.4` / launch `0.1` | 侧向（差速底盘自动忽略） |
| `~maxAngular_z` | 代码默认 `1.5` / launch `1.2` | 最大角速度 rad/s（2026-12-17 起采集默认 1.2；摇杆线性映射：`az = maxAngular_z * right_h / 32767`） |
| `~joystick_mode` | 代码默认 `1` / launch `2` | 按键布局，见下表 |
| `launch/eprobot_ps2_control.launch` | 0.15 / 0.1 / 1.2 / 2 | 采集默认值；`btn_*` = 8 / 6 / 9 / 7（板上实测） |

轴映射（冻结）：0 左横、1 左纵、2 右横、3 右纵；满量程 `32767`；死区 `|v| < 0.09` 归零；倒车（`linear.x <= 0`）时 `angular.z` 符号翻号（`v==0` 原地转走 `+` 分支，与旧版一致）。

## 新增参数（缺省 = 旧行为）

| 参数 | 默认 | 作用 |
|---|---|---|
| `~deadband` | `0.09` | 线速度死区 |
| `~holonomic` | `true` | `false` 时 `linear.y` 置零 |
| `~publish_joy` | `true` | 是否发布 `joy` 话题 |
| `~joy_topic` | `joy` | 新反馈话题名（`sensor_msgs/Joy`：4 归一化 axes + buttons） |
| `~max_linear_cap` | `1.0` | 加速键可调到的线速度上限（m/s） |
| `~max_angular_cap` | `3.0` | 加速键可调到的角速度上限（rad/s） |
| `~log_cmd` | `true` | 实时打印 `/cmd_vel` 的 `angular.z`：值变化即打（10 Hz 节流），按住不变每 1 s 重打，松手归零打一次；`log_cmd:=false` 关闭 |
| `~btn_lin_up` | 随 `~joystick_mode`（M1: 6 / M2: 4） | 「线速度 +0.05」按键编号；`-1` 禁用 |
| `~btn_lin_down` | 随 `~joystick_mode`（M1: 8 / M2: 6） | 「线速度 −0.05」按键编号；`-1` 禁用 |
| `~btn_ang_up` | 随 `~joystick_mode`（M1: 7 / M2: 5） | 「角速度 +0.1」按键编号；`-1` 禁用 |
| `~btn_ang_down` | 随 `~joystick_mode`（M1: 9 / M2: 7） | 「角速度 −0.1」按键编号；`-1` 禁用 |

按键编号合法范围 `[-1, 15]`，超范围启动时打 WARN 并按 `-1` 处理。**每次按键按下节点都会打 `button N pressed (map: ...)` 日志**——手柄按键对不上时先看这个。

> 本车实测（2026-12-14，红灯亮模式）：物理「加线速」键编号为 **8**、「加角速」为 **9**（旧默认表 MODE_2 的 4/5 在此手柄上是不存在的模拟键）。launch 已显式写入 `btn_lin_up=8 btn_lin_down=6 btn_ang_up=9 btn_ang_down=7`。

## 按钮表（默认编号，可被 `btn_*` 参数覆盖）

| 功能（参数） | `JS_MODE_1`（红灯灭） | `JS_MODE_2`（红灯亮，launch 默认） |
|---|---|---|
| 线速度 +0.05（`btn_lin_up`） | 6 | 4 |
| 线速度 −0.05（`btn_lin_down`） | 8 | 6 |
| 角速度 +0.1（`btn_ang_up`） | 7 | 5 |
| 角速度 −0.1（`btn_ang_down`） | 9 | 7 |

### 找不到「加」键怎么办（按键编号现场定位）

不同批次 PS2 兼容手柄的按键编号经常和默认表对不上（症状：按「减」有反应、按「加」没反应）。三步定位：

1. **看节点日志**：启动节点后按几下你想要的键，日志打印 `button N pressed`——N 就是这颗键的编号。然后带参数启动即可，不用改代码：
   `roslaunch eprobot_joy eprobot_ps2_control.launch btn_lin_up:=N btn_ang_up:=M`
2. **备用：`rostopic echo /joy`**：按下时看 `buttons` 数组哪个下标变 1，下标即编号。
3. **日志和 buttons 都没反应？** 该键可能是**模拟扳机**（L2/R2 类，报的是 axes 事件不是按键事件）——`rostopic echo /joy` 看 `axes` 是否按下时跳变。是的话换一颗数字键当「加」键，把它的编号配到 `btn_lin_up`/`btn_ang_up` 上。

定好编号后固化进 launch：

```xml
<param name="btn_lin_up" value="N"/>
<param name="btn_ang_up" value="M"/>
```

## 实时角速度打印（2026-12-18）

`roslaunch eprobot_joy eprobot_ps2_control.launch` 的终端里直接看 `cmd_vel:` 行：

```
[ INFO] [...]: cmd_vel: linear.x=0.150 angular.z=-0.346 (right_h=9585, max_angular_z=1.20)
```

- 推右摇杆：`angular.z` 随推杆深度线性变化（满杆 = ±`maxAngular_z`），`right_h` 是原始轴值（±32767）。
- 值变化即打（10 Hz 节流）；按住不动每 1 s 重打一次；松手归零打一条 0。
- 不想要：`roslaunch eprobot_joy eprobot_ps2_control.launch log_cmd:=false`。
- 节流判定在 `joy_math::should_log_cmd`，gtest 用 `CmdLog.*` 三项覆盖。

## 与 `e2e_resnet18` 采集/推理互斥

本节点与 `e2e_resnet18` 的 `infer_node.py` **都发布 `/cmd_vel`**，同一时刻只能启动一个：

- 采集数据：只启 `eprobot_joy`（roslaunch 本包）+ 采集器，**不**启动推理节点；
- 端到端推理：只启 `infer_node.py`，**不**启动本节点。

## 验收

```bash
cd ~/talos_ws && source /opt/ros/melodic/setup.bash
catkin_make --pkg eprobot_joy && make -C build/eprobot_joy test_joy_math && devel/lib/eprobot_joy/test_joy_math   # gtest 14 项全过
roslaunch eprobot_joy eprobot_ps2_control.launch &
rosrun eprobot_joy joy_check.py --duration 20 --max-lin 0.4 --max-ang 2.4
# 期间前后推杆 + 倒车右打杆；期望打印 failures: 0，退出码 0
rostopic hz /cmd_vel     # ≈ 20 Hz
rostopic echo -n1 /joy   # axes 长度 4
```

拔手柄（或 `sudo chmod 000 /dev/input/js0`）：`/cmd_vel` 应立刻收到一帧全 0，日志出现 `device lost, publishing zero and reconnecting`；插回 1 s 内恢复 20 Hz。

注：`joy_check.py` 的 `rospy` 在 `main()` 里延迟导入，纯函数 `check_samples` 可脱离 ROS 用 `python3 -m unittest test.test_joy_check` 测试；板上若 `python3` 无 rospy，`rosrun` 会按 shebang 走系统 python。
