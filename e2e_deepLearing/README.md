# e2e_deepLearing

e2e（ROS + 透视 + 彩色图）与 DeepLearning_Car_Demo（锁帧采集）结合的数据采集项目。

## 目录
- `datasetsTool/` 车上运行的标定/采集工具：
  - `data_collect.py` 数据采集节点（锁帧 + 二进制掩码 + train/test 抽帧）
  - `calibrate_perspective.py` 交互式透视标定
  - `hsv_s.py` HSV 阈值标定器（摄像头 0 实时调黄/红阈值，保存 config/hsv.json）
-`modelsTool/` 训练与模型部署（需要 torch）：
  - `train.py` 端到端训练（产物 runs/train_<时间戳>/）
  - `deploy.py` 部署一体化：pth → ONNX(opset 11) → onnxsim 简化 → trtexec FP16 引擎
- `e2e_dl/` 采集/标定共用库（透视、掩码、会话、键盘、锁帧状态等）
- `config/` 参数全部变量化：
  - `perspective.json` 透视源/目的点、输出尺寸、车道半宽、消失线 y
  - `hsv.json` 黄/红 HSV 上下限（hsv_s.py 标定后写入）
- `tests/` 单元测试（PC 上运行）

## 数据格式
<data/raw>/session_<YYYYMMDD_HHMMSS>/
  frames/<YYYYmmddHHMMSSmmm>_<index>_<angular_z>.jpg   160×120 透视彩色小图（BGR）
  masks/<同名>.png                                      160×120 二值掩码 0/255
                                                       （阈值 = config/hsv.json）
  labels.csv   index,filename,mask,t_frame,linear_x,angular_z,label_age,split

- 锁帧：手柄转向指令（angular_z）与图像在同一个采集循环里加锁同步（CmdState），
  每帧配一个「取帧瞬间」的 /cmd_vel，不做时间窗匹配、无标签过期跳帧；
- split：--test-every 10（默认）每 10 帧抽 1 帧 split=test，其余 train；
  同一 session 内交错，测试帧与训练帧时间上相邻；--test-every 0/1 关闭；
- 文件名时间是保存时刻（毫秒）；index 从 0 递增；
- 录制中 |linear_x| < 0.05 的帧不保存（静止不采）；摄像头读帧失败不保存。

## 车上运行
1. 把本目录拷到车上 /home/epaicar/talos_ws/src/e2e_deepLearing（自包含，无需 e2e）；
2. source /opt/ros/melodic/setup.bash
3. source <ros 工作空间>/devel/setup.bash（POSTOOL 节点一般会起 roscore；单独跑可先 roscore）
4. 按平时方式启动手柄节点，确认 /cmd_vel 有输出：rostopic echo -n 1 /cmd_vel
5. cd /home/epaicar/talos_ws/src/e2e_deepLearing
   python3 datasetsTool/data_collect.py --cam 0 --config config/perspective.json --out-dir data/raw

按键：Enter 开始录制；q 结束本次录制；x 退出。
启动时先丢弃前 30 帧预热（等自动曝光稳定），画面全白/全黑（均值 >235 或 <15）会告警并提示换 --cam 1。
掩码阈值启动时读一次 config/hsv.json（先用 hsv_s.py 标定好）。
Ctrl+C 退出时询问：`保留本次采集的数据吗？(y/n，默认为 y)`，n 删除本次所有 session。

## 透视标定（PC 或车上，有图形界面时）
python3 datasetsTool/calibrate_perspective.py --cam 0 --config config/perspective.json
lines 模式：左车道线点 2 下、右车道线点 2 下；c 自动提议；Enter 预览；s 保存（同时写 lane_half_width/vanishing_y）；r 复位；q 退出。
从图片：python3 datasetsTool/calibrate_perspective.py --image frame.jpg --mode corners（手点 4 角点）。

## HSV 阈值标定（PC 或车上，有图形界面时）
python3 datasetsTool/hsv_s.py --cam 0
摄像头 0 实时画面 + 滑块调黄、红范围1、红范围2 的 HSV 上下限（H 0-180，S/V 0-255）；显示模式可切组合/仅黄/仅红。
「保存阈值」写入 config/hsv.json（与透视参数一样作为 config 下的变量）；
calibrate_perspective.py 自动找线（c 键）、e2e_dl.mask.lane_mask 与数据采集的掩码
读取同一份阈值。

## 后续：多圈合并生成列表 + 训练

采集的多圈数据都在 --data-dir（默认 data/raw）下即可合到一起训练：

1. 生成列表（车上或 PC，纯标准库）:
   ```
   python3 datasetsTool/create_data_lists.py --data-dir data/raw
   ```
   - 合并全部 session_*/labels.csv，按采集时逐帧定好的 split 写 lists/train.txt、test.txt；
   - 可选 --val-every 20：每 20 个训练帧抽 1 帧做验证集（时间上相邻）；
   - 多圈后直道帧占比常偏高，--straight-max-ratio 0.6 把训练集直道帧
     （|angular_z|<=0.05）压到六成以内（只动训练集，测试集不动）；
   - 图片缺失的行自动跳过；打印各 session 帧数、直道占比、角度直方图。

2. 训练（需要 torch，PC 或车上 python3 都能跑；目录直接指向数据根目录）:
   ```
   python modelsTool/train.py --data-dir data/raw
   ```
   - 配方与 e2e 能跑直线的 train.py 一致：AutoDriveNet + Adam(1e-4) + MSELoss，
     batch 32、100 轮、输入 3x120x160（透视小图）；
   - --input hsv（默认，老链路配方 BGR->HSV->/255）/ color（原始 BGR）/
     mask（读 masks/*.png，DeepLearning_Car_Demo 风格）；
     输入变换统一走 e2e_dl/input.py 的 to_input()——将来车端推理必须用
     同一函数、同一 mode，checkpoint 里存了 input_mode 防止不一致；
   - 输出 runs/train_<时间戳>/：model_last.pth（每轮覆盖）、model_best.pth
     （验证 MSE 最优）、log.csv（epoch,train_loss,val_loss）、tensorboard（装了才开）；
   - 新增一圈数据：重跑 create_data_lists（列表覆盖重建）后，可用
     --resume runs/<上次>/model_last.pth 续训（log.csv 追加），或直接整体重训。
## 测试（PC）
E:\epaicar\.venv\Scripts\python.exe -m unittest discover -s tests -v
## 实车推理（车上）

```
python3 modelsTool/deploy.py --build-engine    # 先把 runs/ 最新模型编成 results/*.engine
python3 car_line.py                        # 自动找 results/ 最新 .engine
python3 car_line.py --engine results/train_x_model_best_fp16.engine --cam 0
```

注意：车上唯一可用的运行栈是系统 `/usr/bin/python3`（ROS melodic + CUDA torch
+ TensorRT + cv2）。archiconda `pycuda` 等环境里的 numpy/cv2 import 即
Illegal instruction、torch CUDA 初始化也会崩——脚本已内置保护：用任何非系统
python 启动都会自动换回 `/usr/bin/python3` 重启（PC 上不受影响）。

结合 e2e/trtCrun1.py 与 DeepLearning_Car_Demo Auto_Driver.py 的优点：

- 预处理与训练严格同一链路：config/perspective.json 透视（e2e_dl.geometry）→
  e2e_dl.input.to_input()，mode 按引擎名回查 runs/ 对应 checkpoint 里的
  input_mode（hsv/color/mask）；mask 与调试红线叠层用 config/hsv.json 阈值。
  回查不到且未用 --input-mode 指定时拒绝启动。
- 锁帧：摄像头缓冲设 1 帧 + 起步前排空积压；「一帧 → 一次输入 → 一次推理 →
  一次发布」在同一次循环内，发的速度对应刚看到的画面。右窗口显示的就是网络
  真实输入（从张量反推回 BGR），所见即所喂。
- 按键 r 起步（--speed 0.15 线速度 + 模型转向，|angular| 上限 --max-angular 0.6）、
  s 停车（继续显示推理，发零速）、q 退出；终端或 OpenCV 窗口均可。退出时自动发停车。
- 推理走 TensorRT FP16 引擎（车上 trtexec 编译，GPU 延迟 ~1ms）；引擎默认
  自动取 results/ 最新 .engine。需要 tensorrt + torch CUDA（车上已带），
  显存缓冲用 torch 张量分配，不依赖 pycuda。
## 模型部署（modelsTool/deploy.py）

把 e2e 老项目的三个"优化"步骤合成一份代码（对应 e2e/部署流程.md 第 5/6/7 节）：
pth → ONNX(opset 11，TorchScript 导出器) → onnxsim 简化 → onnxruntime 数值自检 → trtexec FP16 引擎。

```powershell
# PC 全链路（装了 onnx/onnxsim/onnxruntime 时：导出+简化+数值自检）
python modelsTool/deploy.py                                # 自动选 runs/ 最新 model_best.pth
python modelsTool/deploy.py --ckpt runs/train_xxx/model_best.pth
# 产物: results/train_xxx_model_best.onnx / _simplified.onnx
```

```bash
# 车上（trtexec 引擎必须在车上编——引擎绑定板子的 GPU + TensorRT 版本）
python3 modelsTool/deploy.py --build-engine                # 车上导出+编引擎（缺 onnxsim 自动跳过简化）
python3 modelsTool/deploy.py --onnx results/train_xxx_model_best_simplified.onnx --build-engine
# 产物: results/train_xxx_model_best(_simplified)_fp16.engine
```

- 车上 python3 = torch 1.10 + onnx 1.10 + tensorrt 8.2，缺 onnxsim/onnxruntime——
  对应步骤自动跳过，不影响 trtexec 编引擎；
- --ckpt 不传时自动选 runs/ 最新 model_best.pth（与 car_line.py 选引擎同一「最新优先」逻辑）；
- e2e/car/trtCrun1.py 换引擎：把 ENGINE_PATH 指到 results/ 下的 .engine；
  car_line.py 自动使用 results/ 最新 .engine（可 --engine 指定）。