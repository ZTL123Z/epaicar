# EPAICAR 智能巡线小车

基于 ROS 的智能小车项目：PS2 手柄遥控 + 端到端深度学习巡线 + YOLO 目标识别 / DeepStream 加速部署。

远程仓库：`git@github.com:ZTL123Z/epaicar.git`

## 目录结构

| 目录 | 说明 |
|---|---|
| `eprobot_start/` | 底盘驱动与 ROS 包：`ai_racecar.py` 底盘节点、各 `launch/`（`AIcar_joy.launch` 等）、SLAM/导航参数 |
| `eprobot_joy/` | PS2 手柄遥控节点：读 `/dev/input/js0`，20 Hz 发布 `/cmd_vel`，支持按键现场加减速 |
| `e2e_deepLearing/` | 端到端巡线主工程：透视/HSV 标定、数据采集、数据清洗、训练、TensorRT 部署、实车推理 |
| `yolov5-master/` | YOLOv5 训练工程（`my_data/` 为自建数据集与超参配置） |
| `DeepStream-Yolo/` | 在 DeepStream 里用 TensorRT 加速部署 YOLO |

各子工程细节见各自 README：`e2e_deepLearing/README.md`、`e2e_deepLearing/巡线流程.md`、`eprobot_joy/README.md`。

## 环境说明

- **车端**：Ubuntu 18.04 + ROS Melodic（`source /opt/ros/melodic/setup.bash`），TensorRT 8.2、torch 1.10、DeepStream 6.0。
  车上唯一可用的运行栈是系统 `/usr/bin/python3`——其他 conda 环境的 numpy/cv2 会 `Illegal instruction`，脚本内置保护会自动换回系统 python。
- **PC**：Windows + Python 虚拟环境，用于标定、数据清洗、训练、单测。
- **目录约定**：`eprobot_start`、`eprobot_joy`、`e2e_deepLearing` 放在车上 `/home/epaicar/talos_ws/src/`；
  `DeepStream-Yolo` 在 `/opt/nvidia/deepstream/deepstream-6.0/sources/DeepStream-Yolo`。

## 1. eprobot_start —— 启动小车底盘

```bash
roslaunch eprobot_start AIcar_joy.launch    # 底盘节点 base_control（PID 参数见 launch）
```

## 2. eprobot_joy —— 启动手柄控制

```bash
roslaunch eprobot_joy eprobot_ps2_control.launch
```

- 线速度默认 **0.15 m/s**、角速度上限 **1.2 rad/s**；按键 **8** 加线速 / **6** 减线速 / **9** 加角速 / **7** 减角速（重启 launch 恢复默认）。
- 终端实时打印 `cmd_vel:` 行；`log_cmd:=false` 可关闭。拔手柄自动发零速并等待重连。
- 与推理节点都会发 `/cmd_vel`，采集和巡线时同一时刻只能启动一个。

## 3. e2e_deepLearing —— 端到端巡线

### 3.1 透视标定（首次 / 换相机位置后）

```bash
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 datasetsTool/calibrate_perspective.py --cam 0 --config config/perspective.json
```

### 3.2 HSV 阈值标定（首次 / 换场地光照后）

```bash
python3 datasetsTool/hsv_s.py --cam 0
```

滑条调到「只有车道线」为白色后保存，写入 `config/hsv.json`。

### 3.3 数据采集

```bash
## 启动底盘
roslaunch eprobot_start AIcar_joy.launch
## 启动手柄
roslaunch eprobot_joy eprobot_ps2_control.launch
## 启动数据采集
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 datasetsTool/data_collect.py
```

**Enter** 开始录制 → 手柄开车沿车道跑（直道、弯道都要跑够）→ **q** 结束本段，**x** 退出 → 数据存到 `data/raw/session_<时间戳>/`
（`frames/` 160×120 透视彩色图、`masks/` 二值掩码、`labels.csv` 逐帧标签）。
打舵要渐进画弧线，压线立即按 **q** 结束本段重录。

### 3.4 清洗 + 生成数据列表

```bash
python3 datasetsTool/clean_dataset.py          # 只看报告（找压线/丢线/标签毛刺帧）
python3 datasetsTool/clean_dataset.py --apply  # 从列表里剔除坏帧（留 .bak）
python3 datasetsTool/create_data_lists.py --split-by session   # 按 session 整段划分 train/val/test
```

### 3.5 训练模型

```bash
python3 modelsTool/train.py
```

默认读 `<data-dir>/lists`，输出到 `runs/train_<时间戳>/`，自动保存验证最优的 `model_best.pth`。
（Windows 上 `--num-workers` 保持 0。）

### 3.6 导出 TensorRT 引擎（必须在车上编译）

```bash
python3 modelsTool/deploy.py --build-engine     # pth → ONNX → onnxsim → trtexec FP16 引擎
```

产物在 `results/*_fp16.engine`。

### 3.7 巡线

```bash
## 启动底盘
roslaunch eprobot_start AIcar_joy.launch
## 启动巡线
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 car_line.py
```

自动找 `results/` 最新 `.engine`。窗口内按键：**r** 起步、**s** 停车、**q** 退出（退出自动发停车）。
速度整形参数：`--speed`（默认 0.15）、`--max-angular`（建议显式写 1.2 与采集一致）、`--steer-knee` / `--steer-comp` / `--turn-slow` / `--steer-rate` / `--accel`，诊断可加 `--record /tmp/steer.csv`。

### 3.8 巡线 + 识别

```bash
## 启动底盘
roslaunch eprobot_start AIcar_joy.launch
## 启动 yolo
cd /opt/nvidia/deepstream/deepstream-6.0/sources/DeepStream-Yolo
deepstream-app -c deepstream_app_config.txt
## 启动 yolo 订阅
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 yolo_sing_publisher.py
## 启动巡线
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 car_line.py
```

## 4. yolov5-master —— 训练 YOLO 模型

```bash
cd yolov5-master
# 数据集配置 / 超参在 my_data/ 下（mydata.yaml、mydata_yolov5n.yaml 等）
python train.py --data my_data/mydata.yaml --weights yolov5s.pt --img 640
```

## 5. DeepStream-Yolo —— 小车上加速部署 YOLO

```bash
cd /opt/nvidia/deepstream/deepstream-6.0/sources/DeepStream-Yolo
# 详细的 build 与配置见本目录 README.md / docs/
deepstream-app -c deepstream_app_config.txt
```

配套的自定义推理库在 `nvdsinfer_custom_impl_Yolo/`，`config_infer_primary*.txt` 对应各种 YOLO 版本的推理配置。

## 6. 常用命令速查

### 6.1 数据采集

```bash
## 启动底盘
roslaunch eprobot_start AIcar_joy.launch
## 启动手柄
roslaunch eprobot_joy eprobot_ps2_control.launch
## 启动数据采集
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 datasetsTool/data_collect.py
```

### 6.2 巡线

```bash
## 启动底盘
roslaunch eprobot_start AIcar_joy.launch
## 启动巡线
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 car_line.py
```

### 6.3 巡线加识别

```bash
## 启动底盘
roslaunch eprobot_start AIcar_joy.launch
## 启动yolo
cd /opt/nvidia/deepstream/deepstream-6.0/sources/DeepStream-Yolo
deepstream-app -c deepstream_app_config.txt
## 启动yolo订阅
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 yolo_sing_publisher.py
## 启动巡线
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 car_line.py
```

### 6.4 单测（PC）

```python
python -m unittest discover -s tests -v
```

## 7. 常见问题

- **巡线跑不正**：先查数据（`clean_dataset.py` / `eval_bands.py`），不要在车端继续加"整形"。
- **压线帧多**：`clean_dataset.py` 报告里 `edge` 一栏即「线已贴边但标签还接近直行」的帧，确认后 `--apply` 剔除。
- **采集数据只有黑/白屏**：摄像头号不对，试 `--cam 1`。
- **引擎必须在车上编**：绑定本机 GPU 与 TensorRT 版本，PC 上编出来的 `.engine` 不能用。
- **`runs/`、`results/`、`data/` 不入库**：模型与采集数据都可由流程重建，见 `e2e_deepLearing/.gitignore`。
