#include "eprobot_joy.h"
#include <string.h>
#include <errno.h>
// 防御性 #undef：eprobot_joy.h 在第 20 行先 include joy_math.h、宏定义在其后，
// 因此同名声明当前并不会被破坏；但若某个 TU 在宏定义之后再引 joy_math.h，
// JS_EVENT_BUTTON/INIT 宏会破坏其中的同名常量声明——此处撤销宏以杜绝该风险。
#undef JS_EVENT_BUTTON
#undef JS_EVENT_INIT
#include "eprobot_joy/joy_math.h"

eprobot_joy::eprobot_joy()
{
    joystick_fd = -1;
    leftVertical    = rightVertical  = 0;
    rightHorizontal = leftHorizontal = 0;
    button_state.resize(16, 0);
    log_cmd_ = true;
    last_log_lin_ = 0.0;
    last_log_ang_ = 0.0;
    last_log_time_ = ros::WallTime::now();

    ros::NodeHandle nh_private("~");
    nh_private.param<std::string>("joystick_device", joystick_device, "/dev/input/js0");
    nh_private.param<float>("maxLinear_x", maxLinear_x, 0.4);
    nh_private.param<float>("maxLinear_y", maxLinear_y, 0.4);
    nh_private.param<float>("maxAngular_z", maxAngular_z, 1.5);
	nh_private.param<int>("joystick_mode", joystick_mode, JS_MODE_1);

    // 调速按键编号：缺省随 joystick_mode（与旧硬编码一致）；-1 禁用
    joy_math::ButtonMap preset = (joystick_mode == JS_MODE_2) ? joy_math::mode2_default()
                                                              : joy_math::mode1_default();
    nh_private.param<int>("btn_lin_up",   btn_lin_up,   preset.lin_up);
    nh_private.param<int>("btn_lin_down", btn_lin_down, preset.lin_down);
    nh_private.param<int>("btn_ang_up",   btn_ang_up,   preset.ang_up);
    nh_private.param<int>("btn_ang_down", btn_ang_down, preset.ang_down);
    {
        const char* names[4] = {"btn_lin_up", "btn_lin_down", "btn_ang_up", "btn_ang_down"};
        int* vals[4] = {&btn_lin_up, &btn_lin_down, &btn_ang_up, &btn_ang_down};
        for (int i = 0; i < 4; ++i)
            if (*vals[i] < -1 || *vals[i] > 15)
            {
                ROS_WARN("%s=%d out of button-number range [-1,15], treated as -1 (disabled)", names[i], *vals[i]);
                *vals[i] = -1;
            }
    }
    // 启动即打印生效的按键表：一眼确认 launch/命令行参数是否真的加载了
    ROS_INFO("speed buttons: lin_up=%d lin_down=%d ang_up=%d ang_down=%d (joystick_mode=%d, -1=disabled)",
             btn_lin_up, btn_lin_down, btn_ang_up, btn_ang_down, joystick_mode);

    // 新增参数（缺省 = 旧行为）
    nh_private.param<double>("deadband", deadband, 0.09);    nh_private.param<bool>("holonomic", holonomic, true);
    nh_private.param<bool>("publish_joy", publish_joy, true);
    nh_private.param<std::string>("joy_topic", joy_topic, "joy");
    nh_private.param<double>("max_linear_cap", max_linear_cap, 1.0);
    nh_private.param<double>("max_angular_cap", max_angular_cap, 3.0);
    nh_private.param<bool>("log_cmd", log_cmd_, true);
    if (log_cmd_)
        ROS_INFO("cmd_vel log on: prints angular.z when it changes (10 Hz throttle), repeats every 1 s while held");

    ros::NodeHandle n;
    cmd_vel_pub = n.advertise<geometry_msgs::Twist>("cmd_vel",1000);
    joy_pub = n.advertise<sensor_msgs::Joy>(joy_topic, 1000);

    joystick_fd = open(joystick_device.c_str(), O_RDONLY | O_NONBLOCK); /* read write for force feedback? */
    if (joystick_fd < 0)
    {
        ROS_ERROR("open %s failed: %s (retry every 1 s)", joystick_device.c_str(), strerror(errno));
    }
    else
    {
        ROS_INFO("Open joystick device success!");
    }
}

 eprobot_joy::~eprobot_joy()
{
    if (joystick_fd >= 0)
        close(joystick_fd);
}


void eprobot_joy::publish_joystick_event()
{
    ros::Rate rosSleep(20);
    while(ros::ok())
    {
        // 设备未连上（构造失败或途中丢失）：1 s 重试一次，期间不发 cmd_vel
        if (joystick_fd < 0)
        {
            joystick_fd = open(joystick_device.c_str(), O_RDONLY | O_NONBLOCK);
            if (joystick_fd < 0)
            {
                ROS_ERROR_THROTTLE(1.0, "open %s failed: %s (retry every 1 s)",
                                   joystick_device.c_str(), strerror(errno));
                ros::Duration(1.0).sleep();
                ros::spinOnce();
                continue;
            }
            ROS_INFO("Open joystick device success!");
        }

        memset(&jse, 0, sizeof(jse));
        int bytes = read(joystick_fd, &jse, sizeof(jse));
        switch (joy_math::classify_read(bytes, errno))
        {
            case joy_math::kNoEvent:
                // 非阻塞读暂时没有事件：静默，继续按 20 Hz 发布最后指令
                break;
            case joy_math::kDeviceGone:
                ROS_ERROR("[%s] device lost, publishing zero and reconnecting",
                          joystick_device.c_str());
                close(joystick_fd);
                joystick_fd = -1;
                vel_msg_ = geometry_msgs::Twist();   // 全 0，防止拔手柄后继续走
                cmd_vel_pub.publish(vel_msg_);
                rosSleep.sleep();
                ros::spinOnce();
                continue;
            case joy_math::kError:
                ROS_WARN_THROTTLE(5.0, "short/err read: %d bytes errno=%d", bytes, errno);
                rosSleep.sleep();
                ros::spinOnce();
                continue;
            case joy_math::kOk:
            default:
                jse.type &= (unsigned char)~joy_math::JS_EVENT_INIT;
                if (jse.type == JS_EVENT_AXIS)
                {
                    switch (jse.number)
                    {
                        case 0: this->leftHorizontal  = jse.value; break;
                        case 1: this->leftVertical    = jse.value; break;
                        case 2: this->rightHorizontal = jse.value; break;
                        case 3: this->rightVertical   = jse.value; break;

                        default: break;
                    }
                }
                if (joy_math::is_button_event(jse.type))
                {
                    if (jse.number < (int)button_state.size())
                        button_state[jse.number] = (jse.value == JS_EVENT_BUTTON_DOWN) ? 1 : 0;
                }
                if (joy_math::is_button_event(jse.type) && jse.value == JS_EVENT_BUTTON_DOWN)
                {
                    // 每次按键都打编号：现场定位手柄实际编号用
                    ROS_INFO("button %d pressed (map: lin_up=%d lin_down=%d ang_up=%d ang_down=%d)",
                             jse.number, btn_lin_up, btn_lin_down, btn_ang_up, btn_ang_down);
                    joy_math::ButtonMap map = {btn_lin_up, btn_lin_down, btn_ang_up, btn_ang_down};
                    if (joy_math::apply_button(map, jse.number, &maxLinear_x, &maxAngular_z))
                    {
                        // 加速键漂移上限（新增行为，只夹不改语义）
                        maxLinear_x = joy_math::clamp_max(maxLinear_x, 0.1, max_linear_cap);
                        maxAngular_z = joy_math::clamp_max(maxAngular_z, 0.1, max_angular_cap);
                        ROS_INFO("maxLinear_x,maxAngular_z = [%f  %f]", maxLinear_x, maxAngular_z);
                    }
                    else
                    {
                        // 未映射的键：直接给出可执行的修复建议，省去翻文档
                        ROS_WARN("button %d not mapped; to use it for speed adjust restart with "
                                 "btn_lin_up:=%d (or btn_lin_down/btn_ang_up/btn_ang_down)",
                                 jse.number, jse.number);
                    }
                }
                break;
        }

        joy_math::Command c = joy_math::command_from_axes(leftHorizontal, leftVertical,
                                                          rightHorizontal, rightVertical,
                                                          maxLinear_x, maxLinear_y, maxAngular_z,
                                                          deadband, holonomic);
        vel_msg_.linear.x = c.linear_x;
        vel_msg_.linear.y = c.linear_y;
        vel_msg_.angular.z = c.angular_z;
        cmd_vel_pub.publish(vel_msg_);

        // 实时打印角速度：值变化即打（10 Hz 节流）；按住不变每 1 s 重打；归零打一次
        if (log_cmd_)
        {
            const ros::WallTime now = ros::WallTime::now();
            const double dt = (now - last_log_time_).toSec();
            if (joy_math::should_log_cmd(c.linear_x, c.angular_z,
                                         last_log_lin_, last_log_ang_, dt))
            {
                last_log_lin_ = c.linear_x;
                last_log_ang_ = c.angular_z;
                last_log_time_ = now;
                ROS_INFO("cmd_vel: linear.x=%.3f angular.z=%.3f (right_h=%d, max_angular_z=%.2f)",
                         c.linear_x, c.angular_z, rightHorizontal, maxAngular_z);
            }
        }

        if (publish_joy)
        {
            sensor_msgs::Joy joy_msg;
            joy_msg.axes.push_back(joy_math::normalize_axis(leftHorizontal));
            joy_msg.axes.push_back(joy_math::normalize_axis(leftVertical));
            joy_msg.axes.push_back(joy_math::normalize_axis(rightHorizontal));
            joy_msg.axes.push_back(joy_math::normalize_axis(rightVertical));
            joy_msg.buttons = button_state;
            joy_pub.publish(joy_msg);
        }

        rosSleep.sleep();
        ros::spinOnce();
    }
}


int main(int argc, char *argv[])
{
    ros::init(argc, argv, "joy_controller");
    ROS_INFO("[ZHAIWEIFENG] joy controller node start! ");

    eprobot_joy  eprobot_joystick;
    eprobot_joystick.publish_joystick_event();
}
