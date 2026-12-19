#ifndef EPROBOT_JOY_JOY_MATH_H
#define EPROBOT_JOY_JOY_MATH_H

namespace joy_math {

// sizeof(struct js_event)（time4 + value2 + type1 + number1），暴露出来避免
// 测试与调用方 include <linux/joystick.h>。
static const int JS_EVENT_SIZE = 8;

struct Command {
  double linear_x;
  double linear_y;
  double angular_z;
};

enum ReadResult {
  kOk,         // 读到完整一个 js_event
  kNoEvent,    // EAGAIN/EWOULDBLOCK：非阻塞读暂时无事件
  kDeviceGone, // ENODEV/EIO/EBADF：设备消失或句柄失效
  kError       // 其余（含短读）
};

// 旧实现（eprobot_joy.cpp:95-102）的逐位等价翻译（中间量按 float 运算后 widen）：
//   ly = max_linear_y / 32767 * left_h  * (-1)
//   lx = max_linear_x / 32767 * left_v  * (-1)，|lx| < deadband 时归零
//   az = (lx > 0) ? -max_angular_z/32767*right_h : +max_angular_z/32767*right_h
// 注意 lx == 0（死区）时走 +1 分支，与旧代码一致。
// holonomic=false 时 linear_y 置 0（旧行为是默认保留）。
Command command_from_axes(int left_h, int left_v, int right_h, int right_v,
                          double max_linear_x, double max_linear_y,
                          double max_angular_z, double deadband = 0.09,
                          bool holonomic = true);

// raw / 32767.0，夹到 [-1, 1]（-32768 会略超 1）。
double normalize_axis(int raw);

// 夹到 [lo, hi]。
double clamp_max(double value, double lo, double hi);

// 判定表：bytes == JS_EVENT_SIZE → kOk；
// bytes < 0 且 errno ∈ {EAGAIN, EWOULDBLOCK} → kNoEvent；
// bytes < 0 且 errno ∈ {ENODEV, EIO, EBADF} → kDeviceGone；其余 → kError。
ReadResult classify_read(int bytes, int err_no);

// 按键事件判定：忽略内核 INIT 合成位（type|0x80）。
static const unsigned char JS_EVENT_INIT = 0x80;
static const unsigned char JS_EVENT_BUTTON = 0x01;
bool is_button_event(unsigned char type);

// 增/减 × 线/角 4 个调速动作的按键编号；-1 = 禁用该动作。
struct ButtonMap {
  int lin_up;
  int lin_down;
  int ang_up;
  int ang_down;
};
ButtonMap mode1_default();  // {6, 8, 7, 9}（红灯不亮）
ButtonMap mode2_default();  // {4, 6, 5, 7}（红灯亮）

// 按下编号 number 的键时按 map 调速：线速度 up += 0.05、down 在 > 0.1 时 -= 0.05；
// 角速度 up += 0.1、down 在 > 0.1 时 -= 0.1。
// 命中任一动作返回 true（重复编号按 lin_up→lin_down→ang_up→ang_down 顺序
// 只命中第一个）。上限 clamp 由调用方负责。
bool apply_button(const ButtonMap& m, int number, float* max_lin, float* max_ang);

// cmd_vel 实时日志节流（~log_cmd）：
//   - 值有变化（|Δlin|>1e-4 或 |Δang|>1e-3）：距上次打印 dt ≥ min_interval 才打（默认 10 Hz）
//   - 值没变：非零（按住摇杆）且 dt ≥ hold_interval 时重打一次（默认 1 s）；零值不重复
bool should_log_cmd(double lin, double ang, double last_lin, double last_ang,
                    double dt, double min_interval = 0.1, double hold_interval = 1.0);

}  // namespace joy_math

#endif  // EPROBOT_JOY_JOY_MATH_H
