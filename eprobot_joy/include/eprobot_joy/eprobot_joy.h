#ifndef __EPROBOT_JOY_H__
#define __EPROBOT_JOY_H__

#include <stdio.h>
#include "ros/ros.h"
#include <iostream>
#include <math.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <serial/serial.h>
#include <stdbool.h>
#include <tf/transform_broadcaster.h>
#include <std_msgs/String.h>
#include <geometry_msgs/Twist.h>
#include <sensor_msgs/Joy.h>
#include <vector>
#include "eprobot_joy/joy_math.h"

using namespace std;

#define JS_EVENT_BUTTON         0x01        /* button pressed/released */
#define JS_EVENT_AXIS           0x02        /* joystick moved */
#define JS_EVENT_INIT           0x80        /* initial state of device */
#define JS_EVENT_BUTTON_DOWN    0X01

#define JS_MODE_1				1
#define JS_MODE_2				2	

struct js_event {
    unsigned int time;      /* event timestamp in milliseconds */
    short value;            /* value */
    unsigned char type;     /* event type */
    unsigned char number;   /* axis/button number */
};

class eprobot_joy{

private:

    int leftHorizontal, leftVertical, rightHorizontal, rightVertical;
    int joystick_fd,joystick_mode;
    float maxLinear_x, maxLinear_y, maxAngular_z;
    // 调速按键编号（缺省随 joystick_mode；-1 禁用；合法范围 [-1,15]）
    int btn_lin_up, btn_lin_down, btn_ang_up, btn_ang_down;
    string joystick_device;
    struct js_event jse;
    ros::NodeHandle n;
    ros::Publisher cmd_vel_pub;
    geometry_msgs::Twist vel_msg_;
    // 新增（默认值 = 旧行为，见 README 表）
    ros::Publisher joy_pub;
    double deadband, max_linear_cap, max_angular_cap;
    bool holonomic, publish_joy;
    string joy_topic;
    std::vector<int> button_state;
    // cmd_vel 实时日志（~log_cmd 默认 true）：角速度变化即打（10 Hz 节流），按住不变每 1 s 重打
    bool log_cmd_;
    double last_log_lin_, last_log_ang_;
    ros::WallTime last_log_time_;

public:
    eprobot_joy();
    ~eprobot_joy();
    void publish_joystick_event();
    void joystick_process();
};

#endif