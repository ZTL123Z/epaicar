#include "eprobot_joy/joy_math.h"

#include <algorithm>
#include <cerrno>
#include <cmath>

namespace joy_math {

Command command_from_axes(int left_h, int left_v, int right_h, int right_v,
                          double max_linear_x, double max_linear_y,
                          double max_angular_z, double deadband,
                          bool holonomic) {
  // 与旧实现逐位一致：旧代码参数是 float，中间运算全在 float 里做，最后才
  // widen 成 double 存进 Twist；这里复刻同样的 float 中间量。
  double ly = (double)((float)max_linear_y / 32767.0f * (float)left_h * -1.0f);
  double lx = (double)((float)max_linear_x / 32767.0f * (float)left_v * -1.0f);
  if (lx < deadband && lx > -deadband) lx = 0.0;
  double az = (lx > 0) ? (double)((float)max_angular_z / 32767.0f * (float)right_h * -1.0f)
                       : (double)((float)max_angular_z / 32767.0f * (float)right_h * 1.0f);
  if (!holonomic) ly = 0.0;
  Command c;
  c.linear_x = lx;
  c.linear_y = ly;
  c.angular_z = az;
  return c;
}

double normalize_axis(int raw) {
  double v = raw / 32767.0;
  return std::min(1.0, std::max(-1.0, v));
}

double clamp_max(double value, double lo, double hi) {
  return std::min(hi, std::max(lo, value));
}

ReadResult classify_read(int bytes, int err_no) {
  if (bytes == JS_EVENT_SIZE) return kOk;
  if (bytes < 0) {
    if (err_no == EAGAIN || err_no == EWOULDBLOCK) return kNoEvent;
    if (err_no == ENODEV || err_no == EIO || err_no == EBADF) return kDeviceGone;
  }
  return kError;
}

bool is_button_event(unsigned char type) {
  return (type & (unsigned char)~JS_EVENT_INIT) == JS_EVENT_BUTTON;
}

ButtonMap mode1_default() { return ButtonMap{6, 8, 7, 9}; }
ButtonMap mode2_default() { return ButtonMap{4, 6, 5, 7}; }

bool apply_button(const ButtonMap& m, int number, float* max_lin, float* max_ang) {
  // 线速度按 0.05 步进，角速度按 0.1 步进。
  if (number == m.lin_up)        { *max_lin += 0.05f; return true; }
  if (number == m.lin_down)      { if (*max_lin > 0.1f) *max_lin -= 0.05f; return true; }
  if (number == m.ang_up)        { *max_ang += 0.1f; return true; }
  if (number == m.ang_down)      { if (*max_ang > 0.1f) *max_ang -= 0.1f; return true; }
  return false;
}

bool should_log_cmd(double lin, double ang, double last_lin, double last_ang,
                    double dt, double min_interval, double hold_interval) {
  const bool changed = std::fabs(lin - last_lin) > 1e-4 || std::fabs(ang - last_ang) > 1e-3;
  if (changed) return dt >= min_interval;
  return (lin != 0.0 || ang != 0.0) && dt >= hold_interval;
}

}  // namespace joy_math
