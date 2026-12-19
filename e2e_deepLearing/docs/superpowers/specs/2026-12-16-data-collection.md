# e2e_deepLearing 数据采集 Spec

日期：2026-12-16　状态：待用户审阅

## 背景

- e2e（车端 `/home/epaicar/talos_ws/src/e2e`，PC 端 `E:\epaicar\e2e`）：ROS 1 节点用 `cv2.VideoCapture` 读摄像头，透视到 160×120，按 `/cmd_vel` 的 `angular_z` 打标签，10 Hz 存彩色小图。现有数据 3293 帧、81% 标签恰为 0，转向标签多为 1~2 帧尖峰；车端直行已确认有问题。
- DeepLearning_Car_Demo-master（PaddlePaddle，`E:\epaicar\DeepLearning_Car_Demo-master`）：黄线二值掩码 120×120 输入；手柄采集时**每一帧都保存**，同时把当帧的转向指令逐帧写进标签文件；约 8000 帧（7200 训练 / 800 测试），能稳定巡线。
- 对比结论：两边的模型同族（5 卷积 + 2~3 全连接），差距主要不在模型，而在数据——逐帧连续标签、录制时保存全部帧（含直行）、输入单一且训练/推理同源、数据量。
- 新项目 `e2e_deepLearing` 的目标：e2e 的 ROS/透视/车端链路 + demo 的数据纪律。本 spec 只覆盖第一步：**数据采集**（后续的掩码预处理、数据集切分、训练、导出、TensorRT 部署另写 spec/计划）。

## 目标

车上跑一个 ROS 节点，操作员用手柄按平时方式开车（`eprobot_joy` 发布 `/cmd_vel`），节点 10 Hz 保存：

1. 透视后的彩色小图 160×120（`config/perspective.json` 的 `out_size`，BGR JPEG）；
2. 每帧对应的 `(linear_x, angular_z)` 标签（来自时间上不晚于该帧、且不超过 0.15 s 的最近一条 `/cmd_vel`）；
3. 一行一帧的 `labels.csv`。

录制由终端按键控制：Enter 开始、q 结束、x 退出；不录制不写盘。

## 非目标

- 黄线掩码 / HSV 预处理、数据集切分、训练、导出 ONNX、TensorRT 部署。
- 不修改 `E:\epaicar\e2e` 与 `E:\epaicar\DeepLearning_Car_Demo-master`（只读参考）。
- 不做相机延迟补偿（与 demo 一致：帧读完时取时间戳）。

## 采集规则

- 主循环 10 Hz：`cap.read()` → `t_frame = time.time()` → 透视 → 记录判定。
- 录制中 + `latest_before(t_frame, 0.15)` 有标签 + `|linear_x| >= 0.05`：写 `frames/` 与 `labels.csv`。
- `t > t_frame` 的标签不用；`t_frame - t` 超过 0.15 s 视为过期，不写该帧（计入 stale）。
- `angular_z == 0` 的直行帧照常保存（demo 的“直行也要有标签”）；静止帧（`|linear_x| < 0.05`）不保存。
- 摄像头读帧失败：跳过本次循环。
- 超过 3 s 没收到 `/cmd_vel`：日志告警一次。
- 退出（x / Ctrl+C）：关闭 CSV、释放摄像头、恢复终端；已写数据保留。

## 数据格式

```
<out-dir>/session_<YYYYMMDD_HHMMSS>/
  frames/000000_-0.3000.jpg     160×120 BGR 彩色透视图，文件名 = 6 位序号_角速度
  labels.csv                    index,filename,t_frame,linear_x,angular_z,label_age
```

- `t_frame`：读完该帧时的 `time.time()`，3 位小数。
- `label_age`：`t_frame - t_cmd`，3 位小数。
- 同一秒内第二次新建会话：目录名加 `_2`、`_3` 后缀，不复用已有目录。

## 来自两边的选择

| 项 | 来源 |
|---|---|
| `perspective.json` / `build_homography` / `warp`、160×120 | e2e（`e2e_preprocess/config.py`、`geometry.py`） |
| `/cmd_vel` 订阅、`LabelBuffer` 时间戳匹配、`TerminalKeys` | e2e（`e2e_preprocess/recorder.py`、`keys.py`） |
| 录制期间每帧都存（含直行）、标签逐帧落盘成独立文件 | DeepLearning_Car_Demo（`Data_Coll.py`：图像与当前转向同循环写盘；`data.txt` 标签文件） |
| 只存彩色图，掩码/HSV 留到离线预处理 | e2e `data_collect_keyboard3.py` + demo `Img_Handle.py` 离线转掩码 |
| 代码结构 | 新项目：纯 Python 包 `e2e_dl/` + 一个 ROS 壳 `data_collect.py` |
