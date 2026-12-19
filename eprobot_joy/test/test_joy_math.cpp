#include <gtest/gtest.h>

#include <cmath>
#include <cerrno>

#include "eprobot_joy/joy_math.h"

namespace {

struct Legacy {
  double lx, ly, az;
};

// 旧实现的逐字复制（float 中间运算 + widen，与 eprobot_joy.cpp 的 float 参数一致）
Legacy legacy(int lh, int lv, int rh, double mlx, double mly, double maz) {
  double ly = (double)((float)mly / 32767.0f * (float)lh * -1.0f);
  double lx = (double)((float)mlx / 32767.0f * (float)lv * -1.0f);
  if (lx < 0.09 && lx > -0.09) lx = 0;
  double az = (lx > 0) ? (double)((float)maz / 32767.0f * (float)rh * -1.0f)
                       : (double)((float)maz / 32767.0f * (float)rh * 1.0f);
  return Legacy{lx, ly, az};
}

}  // namespace

TEST(JoyMath, FullForwardIsMaxSpeed) {
  joy_math::Command c = joy_math::command_from_axes(0, -32767, 0, 0, 0.4, 0.1, 2.4);
  EXPECT_NEAR(c.linear_x, 0.4, 1e-6);   // float 运算的 1 ULP 量级
  EXPECT_DOUBLE_EQ(c.angular_z, 0.0);
  EXPECT_DOUBLE_EQ(c.linear_y, 0.0);
}

TEST(JoyMath, DeadbandZeroesLinearButKeepsOmegaRule) {
  joy_math::Command c = joy_math::command_from_axes(0, -1000, 32767, 0, 0.4, 0.1, 2.4);
  EXPECT_DOUBLE_EQ(c.linear_x, 0.0);                 // 0.4/32767*1000 ≈ 0.0122 < 0.09
  EXPECT_NEAR(c.angular_z, 2.4, 1e-6);               // 旧行为：lx==0 走 +1 分支（float ULP）
}

TEST(JoyMath, ReverseFlipsOmegaSign) {
  joy_math::Command fwd = joy_math::command_from_axes(0, -32767, 32767, 0, 0.4, 0.1, 2.4);
  joy_math::Command rev = joy_math::command_from_axes(0, 32767, 32767, 0, 0.4, 0.1, 2.4);
  EXPECT_NEAR(fwd.angular_z, -2.4, 1e-6);
  EXPECT_NEAR(rev.angular_z, 2.4, 1e-6);
}

TEST(JoyMath, LateralKeptByDefaultDroppedWhenNotHolonomic) {
  EXPECT_NEAR(joy_math::command_from_axes(-32767, 0, 0, 0, 0.4, 0.1, 2.4).linear_y, 0.1, 1e-6);
  EXPECT_DOUBLE_EQ(joy_math::command_from_axes(-32767, 0, 0, 0, 0.4, 0.1, 2.4, 0.09, false).linear_y, 0.0);
}

TEST(JoyMath, MatchesLegacyOnFullGrid) {
  const int vals[] = {-32768, -32767, -20000, -1000, 0, 1000, 20000, 32767};
  for (int lh : vals)
    for (int lv : vals)
      for (int rh : vals) {
        joy_math::Command c = joy_math::command_from_axes(lh, lv, rh, 0, 0.4, 0.1, 2.4);
        Legacy ref = legacy(lh, lv, rh, 0.4, 0.1, 2.4);
        ASSERT_DOUBLE_EQ(c.linear_x, ref.lx);
        ASSERT_DOUBLE_EQ(c.linear_y, ref.ly);
        ASSERT_DOUBLE_EQ(c.angular_z, ref.az);
      }
}

TEST(JoyMath, NormalizeAxisClampsToUnitRange) {
  EXPECT_DOUBLE_EQ(joy_math::normalize_axis(0), 0.0);
  EXPECT_DOUBLE_EQ(joy_math::normalize_axis(32767), 1.0);
  EXPECT_DOUBLE_EQ(joy_math::normalize_axis(-32767), -1.0);
  EXPECT_DOUBLE_EQ(joy_math::normalize_axis(-32768), -1.0);   // 略超 1，夹住
}

TEST(JoyMath, ClampMaxKeepsRange) {
  EXPECT_DOUBLE_EQ(joy_math::clamp_max(1.7, 0.1, 1.0), 1.0);
  EXPECT_DOUBLE_EQ(joy_math::clamp_max(0.05, 0.1, 1.0), 0.1);
  EXPECT_DOUBLE_EQ(joy_math::clamp_max(0.5, 0.1, 1.0), 0.5);
}

// [RF-5] 设备不存在 / 被重新枚举：必须能区分出「设备没了」
TEST(JoyMath, ClassifyReadDistinguishesOutcomes) {
  EXPECT_EQ(joy_math::classify_read(joy_math::JS_EVENT_SIZE, 0), joy_math::kOk);
  EXPECT_EQ(joy_math::classify_read(-1, EAGAIN), joy_math::kNoEvent);      // [RF-2]
  EXPECT_EQ(joy_math::classify_read(-1, EWOULDBLOCK), joy_math::kNoEvent);
  EXPECT_EQ(joy_math::classify_read(-1, ENODEV), joy_math::kDeviceGone);   // [RF-1]
  EXPECT_EQ(joy_math::classify_read(-1, EIO), joy_math::kDeviceGone);      // [RF-1]
  EXPECT_EQ(joy_math::classify_read(-1, EBADF), joy_math::kDeviceGone);
  EXPECT_EQ(joy_math::classify_read(5, 0), joy_math::kError);
}

// [RF-3] 加速键漂移必须有上限
TEST(JoyMath, SpeedCapStopsDrift) {
  double mx = 0.4;
  for (int i = 0; i < 40; ++i) mx = joy_math::clamp_max(mx + 0.1, 0.1, 1.0);
  EXPECT_DOUBLE_EQ(mx, 1.0);
  EXPECT_DOUBLE_EQ(joy_math::clamp_max(0.0, 0.1, 1.0), 0.1);   // 旧下限 0.1 保持
}

// ---- configurable speed-adjust buttons ----
TEST(ButtonMap, Mode1DefaultsMatchLegacy) {          // 默认=现状：6加线 8减线 7加角 9减角
  float lin=0.4f, ang=1.5f;
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode1_default(), 6, &lin, &ang));
  EXPECT_FLOAT_EQ(0.45f, lin); EXPECT_FLOAT_EQ(1.5f, ang);
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode1_default(), 8, &lin, &ang));
  EXPECT_FLOAT_EQ(0.4f, lin);
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode1_default(), 7, &lin, &ang));
  EXPECT_FLOAT_EQ(1.6f, ang);
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode1_default(), 9, &lin, &ang));
  EXPECT_FLOAT_EQ(1.5f, ang);
}
TEST(ButtonMap, FloorAndMiss) {                       // 下限 0.1；未配置号返回 false
  float lin=0.1f, ang=0.1f;
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode1_default(), 8, &lin, &ang));
  EXPECT_FLOAT_EQ(0.1f, lin);                        // 不再下探
  EXPECT_FALSE(joy_math::apply_button(joy_math::mode1_default(), 3, &lin, &ang));
}
TEST(ButtonMap, Mode2AndDisabled) {                   // 模式2默认；-1 禁用
  float lin=0.4f, ang=1.5f;
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode2_default(), 4, &lin, &ang));
  EXPECT_FLOAT_EQ(0.45f, lin);
  EXPECT_TRUE(joy_math::apply_button(joy_math::mode2_default(), 6, &lin, &ang));
  EXPECT_FLOAT_EQ(0.4f, lin);
  joy_math::ButtonMap m = joy_math::mode1_default(); m.lin_up = -1;
  EXPECT_FALSE(joy_math::apply_button(m, 6, &lin, &ang));      // 6 不再是加线键
}
TEST(ButtonMap, DuplicateNumberFirstWins) {          // 重复编号先命中者生效
  joy_math::ButtonMap m = joy_math::mode1_default(); m.lin_down = 6;
  float lin=0.4f, ang=1.5f;
  EXPECT_TRUE(joy_math::apply_button(m, 6, &lin, &ang));
  EXPECT_FLOAT_EQ(0.45f, lin);                        // lin_up 先命中
}
TEST(ButtonEvents, InitBitIgnored) {
  EXPECT_TRUE(joy_math::is_button_event(0x01));      // JS_EVENT_BUTTON
  EXPECT_TRUE(joy_math::is_button_event(0x81));      // | JS_EVENT_INIT
  EXPECT_FALSE(joy_math::is_button_event(0x02));     // axis
}

// ---- cmd_vel 实时日志节流（~log_cmd）----
TEST(CmdLog, ChangedValueLogsAfterThrottle) {
  // ang 变了且 dt ≥ min_interval → 打
  EXPECT_TRUE(joy_math::should_log_cmd(0.15, 0.3, 0.15, 0.2, 0.2));
  // dt < min_interval → 节流掉，等下一个窗口
  EXPECT_FALSE(joy_math::should_log_cmd(0.15, 0.3, 0.15, 0.2, 0.05));
  // linear 变（ang 没变）也算变化
  EXPECT_TRUE(joy_math::should_log_cmd(0.2, 0.2, 0.15, 0.2, 0.2));
}

TEST(CmdLog, HoldRepeatsEverySecondButZeroIsSilent) {
  // 按住不变（非零）→ 1 s 重打一次
  EXPECT_TRUE(joy_math::should_log_cmd(0.15, 0.3, 0.15, 0.3, 1.0));
  EXPECT_FALSE(joy_math::should_log_cmd(0.15, 0.3, 0.15, 0.3, 0.9));
  // 归零后不重复刷屏
  EXPECT_FALSE(joy_math::should_log_cmd(0.0, 0.0, 0.0, 0.0, 5.0));
}

TEST(CmdLog, ReleaseZeroIsLoggedAsChange) {
  // 松手：0.3 → 0 是变化，过了节流就直接打（让终端看到回到 0）
  EXPECT_TRUE(joy_math::should_log_cmd(0.0, 0.0, 0.0, 0.3, 0.2));
}
