#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""car_line.py —— 实车推理节点（对应 e2e/car/trtCrun1.py，本仓库版本）。

结合两个来源的优点：
- e2e/car/trtCrun1.py：ROS /cmd_vel 控制、r/s/q 单键、config/perspective.json
  透视、黑底白字 overlay、未起步只发零速（安全）；
- DeepLearning_Car_Demo Auto_Driver.py：等新帧再推理的锁帧思想 —— 本实现用
  CAP_PROP_BUFFERSIZE=1 + 起步前排空积压帧，保证「一帧 -> 一次输入 -> 一次
  推理 -> 一次发布」都在同一次循环里，发布的一定对应刚看到的画面。

关键契约（防老项目「训练/实车预处理不一致」问题）：
  - 透视 warp 与采集/标定同一份 config/perspective.json（e2e_dl.geometry）；
  - 网络输入用 e2e_dl.input.to_input() —— 与训练 modelsTool/train.py 同一函数，
    mode 从 checkpoint 的 input_mode 读出（hsv=老链路配方 / color / mask）；
    mask 模式的阈值用 config/hsv.json（e2e_dl.mask.lane_mask）；
  - checkpoint 缺 input_mode 直接拒绝加载。
  - 显示窗口画的「input」就是网络真实输入（从张量反推回 BGR），所见即所喂。
  - 发布即模型输出（行为克隆契约）：标签 angular_z 是采集时 /cmd_vel 的
    原样记录（datasetsTool/data_collect.py），运行时模型输出也必须原样下发
    ——不做斜坡平缓、不做拐点整形、不做弯道减速，任何再加工都是训练/执行
    不一致。仅保留两个非行为变换：未起步一律发 0（安全），|angular| 限幅
    --max-angular（默认 1.2 = 采集手柄角速上限，只挡模型离群值）；
    线速度恒定 --speed（默认 0.15 = 采集线速）。

模型：TensorRT 引擎（results/ 下 .engine；由 modelsTool/deploy.py
--build-engine 生成，引擎绑定本板 GPU/TRT 版本，默认自动取最新一个）。
input_mode 引擎里不存 —— 优先读引擎同名 sidecar json（deploy.py 编译
引擎时写入），其次 runs/<训练名>/meta.json（train.py 写入），最后才回退
torch.load checkpoint（老产物兜底），都没有必须显式 --input-mode，否则
拒绝启动。前三级都不 import torch（冷启动从 ~2 分钟降到 ~20 秒）。
显存缓冲优先 ctypes 直连 libcudart（免 torch），找不到 libcudart 才
回退 torch CUDA 张量。

用法（车上）:
    python3 car_line.py                       # 自动找 results/ 最新 .engine
    python3 car_line.py --engine results/train_x_model_best_fp16.engine --cam 0
    （用哪个 python 启动都行：检测到非系统 python3（如 conda 环境）会自动
     换回 /usr/bin/python3 重启——archiconda 环境的 numpy/cv2/torch 在本板会崩）
按键：r 起步（--speed 线速度 + 模型转向），s 停车（继续显示推理），q 退出；
终端或 OpenCV 窗口焦点均可。
"""

import argparse
import ctypes
import json
import os
import sys
import time

SYSTEM_PYTHON = '/usr/bin/python3'


def _needs_system_python(exe_path, machine, system_python_exists):
    """是否应换系统 python3 重启（纯函数，便于单测）。

    车上正确运行栈是 /usr/bin/python3（ROS melodic + CUDA torch 1.10 +
    TensorRT 8.2 + cv2 4.5.5）。archiconda pycuda 等环境里的 numpy/cv2
    在本板 import 即 Illegal instruction，torch 一初始化 CUDA 也崩。
    只在 aarch64 且系统 python3 存在时生效；PC/CI 不受影响。
    """
    if exe_path == SYSTEM_PYTHON or not system_python_exists:
        return False
    return machine == 'aarch64'


def _clean_pythonpath(pythonpath):
    """去掉 PYTHONPATH 里指向 conda/archiconda 的目录（ROS 的保留）。"""
    parts = [p for p in (pythonpath or '').split(':')
             if p and 'conda' not in p.lower()]
    return ':'.join(parts) if parts else None


def _uname_machine():
    try:
        return os.uname().machine
    except AttributeError:  # Windows / 部分 CI
        return 'x86_64'


def _ensure_system_python(argv):
    """若被非系统 python（如 conda pycuda 环境）启动，换系统 python3 重启。"""
    if not _needs_system_python(sys.executable, _uname_machine(),
                                os.path.exists(SYSTEM_PYTHON)):
        return
    print('WARNING: 当前解释器 %s 在本板不可用（其 numpy/cv2/torch 会崩溃），'
          '自动改用 %s 重启…' % (sys.executable, SYSTEM_PYTHON))
    sys.stdout.flush()
    sys.stderr.flush()
    env = dict(os.environ)
    cleaned = _clean_pythonpath(env.get('PYTHONPATH'))
    if cleaned is None:
        env.pop('PYTHONPATH', None)
    else:
        env['PYTHONPATH'] = cleaned
    os.execve(SYSTEM_PYTHON, [SYSTEM_PYTHON] + list(argv), env)


if __name__ == '__main__':
    # 必须放在 cv2/numpy/torch 之前：conda 环境里它们 import 即崩，
    # 只有先换回系统 python3 才有机会跑起来。
    _ensure_system_python(sys.argv)

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from e2e_dl.config import PerspectiveConfig
from e2e_dl.geometry import build_homography, warp
from e2e_dl.input import to_input
from e2e_dl.keys import TerminalKeys
from e2e_dl.mask import lane_mask, load_hsv_config
from e2e_dl.signs import SignGate

# ===================== 交通标志动作参数（现场调整就改这里）=====================
# 标志只改线速（红灯停 / 行人停 / 人行横道停 / 限速降速），转向永远是模型输出。
# 面积阈值在 yolo_sing_publisher.py 文件开头，达不到阈值的标志不会发到这里。
# 红灯没有固定时长：一直停到再次看到绿灯（锁存）；红灯要先用「解除限速」解锁才生效
#   （实车红灯标志在解除限速标志之后，之前看到也不会提前停）。
# 反应时间（看到后先按原速走这么多秒再停）：人行横道 SIGN_CROSSWALK_REACTION、
#   红灯 SIGN_RED_REACTION；行人/限速/解除限速/绿灯为 0（看到立即生效）。
# 每个标志都只有一次机会（红灯/绿灯/行人/人行横道/限速/解除限速）：
#   生效一次后再看到不再动作；按 r 重新起步（gate.reset）后全部恢复。
# 限速：看到限速标志降到 SIGN_LIMIT_SPEED；看到解除限速标志或过 SIGN_LIMIT_DURATION
#   秒后自动恢复 --speed（正常线速）。
SIGN_PERSON_STOP = 2.0        # 行人：停车保持秒数
SIGN_CROSSWALK_STOP = 2.5    # 人行横道：停车秒数
SIGN_CROSSWALK_REACTION = 2.0  # 人行横道：看到后先以原速走的反应秒数
SIGN_RED_REACTION = 2.3       # 红灯：看到后先以原速走的反应秒数，到点才停（锁存到绿灯）
SIGN_LIMIT_DURATION = 45.0    # 限速标志生效秒数，超时自动恢复 --speed
SIGN_LIMIT_SPEED = 0.12       # 限速时的线速（m/s）；正常线速是 --speed（0.15）
# ===========================================================================

WARMUP_FRAMES = 10
WINDOW_CAM = 'car_line camera'
WINDOW_INPUT = 'car_line model input'
KEY_START = ('r', 'R')
KEY_STOP = ('s', 'S')
KEY_QUIT = ('q', 'Q')


def build_parser():
    ap = argparse.ArgumentParser(description='实车推理: 透视小图 -> angular_z -> /cmd_vel')
    ap.add_argument('--engine', default=None,
                    help='TensorRT 引擎路径；默认自动找 results/ 最新 .engine')
    ap.add_argument('--input-mode', dest='input_mode', default=None,
                    choices=('hsv', 'color', 'mask'),
                    help='显式输入模式；默认按引擎名回查 runs/ 对应 checkpoint')
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'perspective.json'))
    ap.add_argument('--hsv-config', default=os.path.join(HERE, 'config', 'hsv.json'),
                    help='掩码阈值（mask 模式的模型输入 + 调试红线叠层共用）')
    ap.add_argument('--cam', type=int, default=0)
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    ap.add_argument('--speed', type=float, default=0.15,
                    help='正常线速度（m/s，默认 0.15；限速时走 SIGN_LIMIT_SPEED）')
    ap.add_argument('--rate', type=float, default=15.0)
    ap.add_argument('--max-angular', type=float, default=1.2,
                    help='转向安全上限 |angular_z|，应等于采集时手柄角速上限；'
                         '仅挡模型离群值，正常输出不会被改动')
    ap.add_argument('--record', default=None, metavar='CSV',
                    help='逐帧记录转向日志（诊断）: t,raw,pub_lin,pub_ang,started')
    ap.add_argument('--sign-topic', default='/yolo_sign',
                    help='YOLO 标志订阅（yolo_sing_publisher 发布）；空字符串=停用')
    ap.add_argument('--slow-speed', type=float, default=SIGN_LIMIT_SPEED,
                    help='限速标志下发的线速（默认取文件开头 SIGN_LIMIT_SPEED）')
    ap.add_argument('--limit-duration', type=float,
                    default=SIGN_LIMIT_DURATION,
                    help='限速持续秒数（默认取文件开头 SIGN_LIMIT_DURATION）')
    ap.add_argument('--person-hold', type=float, default=SIGN_PERSON_STOP,
                    help='行人停车保持秒数（默认取文件开头 SIGN_PERSON_STOP）')
    ap.add_argument('--crosswalk-stop', type=float,
                    default=SIGN_CROSSWALK_STOP,
                    help='人行横道停车秒数（默认取文件开头 SIGN_CROSSWALK_STOP）')
    ap.add_argument('--crosswalk-reaction', type=float,
                    default=SIGN_CROSSWALK_REACTION,
                    help='人行横道反应时间秒（默认取文件开头 '
                         'SIGN_CROSSWALK_REACTION）')
    ap.add_argument('--red-reaction', type=float, default=SIGN_RED_REACTION,
                    help='红灯反应时间秒（默认取文件开头 SIGN_RED_REACTION）')
    ap.add_argument('--no-display', action='store_true')
    return ap


def pick_model(runs_dir):
    """runs/ 下最新一次训练的 model_best.pth（没有 best 用 model_last.pth）。"""
    if not os.path.isdir(runs_dir):
        return None
    candidates = []
    for name in os.listdir(runs_dir):
        d = os.path.join(runs_dir, name)
        if not os.path.isdir(d):
            continue
        for fname in ('model_best.pth', 'model_last.pth'):
            p = os.path.join(d, fname)
            if os.path.isfile(p):
                # 目录 mtime = 该次训练最新写入时间；False(best) 排在同目录 last 前
                candidates.append((os.path.getmtime(d), fname == 'model_last.pth', p))
                break
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][2]


def pick_engine(results_dir):
    """results/ 下最新的 .engine（modelsTool/deploy.py 的编译产物）。"""
    if not os.path.isdir(results_dir):
        return None
    candidates = []
    for name in os.listdir(results_dir):
        p = os.path.join(results_dir, name)
        if os.path.isfile(p) and name.endswith('.engine'):
            candidates.append((os.path.getmtime(p), p))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][1]


def _strip_engine_suffix(base):
    """train_x_model_best_fp16 -> train_x_model_best（去掉 engine 标记）。"""
    for suffix in ('_fp16.engine', '_simplified.engine', '.engine'):
        if base.endswith(suffix):
            return base[:-len(suffix)]
    return base


def _split_run_stem(base):
    """train_x_model_best -> (train_x, model_best)。

    stem 本身含下划线（model_best/model_last），run 目录名也含
    （train_2026…），末位切分会切错：先按已知 stem 匹配，再退回末位
    切分（自定义权重名）。切不出返回 (None, None)。
    """
    for stem in ('model_best', 'model_last'):
        prefix = '_' + stem
        if base.endswith(prefix):
            return base[:-len(prefix)], stem
    if '_' not in base:
        return None, None
    run_dir, stem = base.rsplit('_', 1)
    return run_dir, stem


def engine_to_run_dir(engine_path, runs_dir):
    """引擎文件名 -> runs/ 下对应训练目录，找不到返回 None。"""
    run_dir, _ = _split_run_stem(_strip_engine_suffix(
        os.path.basename(engine_path)))
    if not run_dir:
        return None
    d = os.path.join(runs_dir, run_dir)
    return d if os.path.isdir(d) else None


def engine_to_ckpt(engine_path, runs_dir):
    """引擎文件名 -> 对应 checkpoint（train_x_model_best_fp16.engine ->
    runs/train_x/model_best.pth），找不到返回 None。"""
    run_dir, stem = _split_run_stem(_strip_engine_suffix(
        os.path.basename(engine_path)))
    if not run_dir or not stem:
        return None
    ckpt = os.path.join(runs_dir, run_dir, stem + '.pth')
    return ckpt if os.path.isfile(ckpt) else None


def engine_sidecar_path(engine_path):
    """引擎 sidecar：引擎名 .engine 换 .json，与 deploy.py 写入规则一致
    （保留 _fp16 等标记，不做 stem 解析）。"""
    if engine_path.endswith('.engine'):
        return engine_path[:-len('.engine')] + '.json'
    return engine_path + '.json'


def _read_input_mode_json(path):
    """读 json 里的合法 input_mode（sidecar / meta.json 共用），否则 None。"""
    try:
        with open(path) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError):
        return None
    mode = data.get('input_mode') if isinstance(data, dict) else None
    return mode if mode in ('hsv', 'color', 'mask') else None


def engine_input_mode(engine_path, runs_dir, explicit=None):
    """引擎不存 input_mode：显式参数 > sidecar json > runs meta.json >
    torch.load checkpoint（老产物兜底）。

    前三级不 import torch（秒回）；最后一级才付 torch 冷导入的代价。
    全都拿不到且未显式指定 -> ValueError 拒绝启动，防止「训练用 hsv、
    推理喂 color」这类静默不一致。
    """
    if explicit:
        return explicit
    mode = _read_input_mode_json(engine_sidecar_path(engine_path))
    if not mode:
        run_dir = engine_to_run_dir(engine_path, runs_dir)
        if run_dir:
            mode = _read_input_mode_json(os.path.join(run_dir, 'meta.json'))
    if not mode:
        ckpt = engine_to_ckpt(engine_path, runs_dir)
        if ckpt:
            import torch
            data = torch.load(ckpt, map_location='cpu')
            mode = data.get('input_mode') if isinstance(data, dict) else None
            if mode not in ('hsv', 'color', 'mask'):
                mode = None
    if mode:
        return mode
    raise ValueError(
        '无法确定 input_mode：%s 无 sidecar json，%s 下也没有 meta.json/'
        '对应 checkpoint 可读。\n'
        '用 --input-mode hsv|color|mask 显式指定（必须与训练时一致）。'
        % (engine_path, runs_dir))


_CUDART_CANDIDATES = (
    'libcudart.so', 'libcudart.so.10.2', 'libcudart.so.11.0',
    '/usr/local/cuda/lib64/libcudart.so',
)
_CUDA_MEMCPY_H2D = 1  # cudaMemcpyHostToDevice
_CUDA_MEMCPY_D2H = 2  # cudaMemcpyDeviceToHost


def _load_cudart():
    """ctypes 直连 libcudart：有它就不用 import torch（冷启动差几十秒）。"""
    for name in _CUDART_CANDIDATES:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


class _Cudart(object):
    """libcudart 的最小封装：malloc / free / memcpy，够 TRT 推理用。"""

    def __init__(self, lib):
        self._lib = lib
        self._errstr = None
        try:
            lib.cudaGetErrorString.restype = ctypes.c_char_p
            lib.cudaGetErrorString.argtypes = [ctypes.c_int]
            self._errstr = lib.cudaGetErrorString
        except AttributeError:  # 个别裁剪版没有该符号，退回错误码
            pass
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.c_size_t]
        lib.cudaMalloc.restype = ctypes.c_int
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaFree.restype = ctypes.c_int
        lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_size_t, ctypes.c_int]
        lib.cudaMemcpy.restype = ctypes.c_int

    def check(self, code, what):
        if code != 0:
            if self._errstr is not None:
                msg = self._errstr(code).decode('utf-8', 'replace')
            else:
                msg = 'error %d' % code
            raise RuntimeError('CUDA %s 失败: %s' % (what, msg))

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self.check(self._lib.cudaMalloc(ctypes.byref(p), nbytes), 'malloc')
        return p.value

    def free(self, ptr):
        if ptr:
            self.check(self._lib.cudaFree(ptr), 'free')

    def memcpy(self, dst, src, nbytes, kind):
        self.check(self._lib.cudaMemcpy(dst, src, nbytes, kind), 'memcpy')


class TRTRunner(object):
    """TensorRT 引擎推理。

    显存缓冲优先走 ctypes 直连 libcudart（免 torch，冷启动 ~20 秒），
    找不到 libcudart 时回退 torch CUDA 张量（PC/备用路径）。
    engine 由 modelsTool/deploy.py --build-engine 生成（explicit batch，
    静态 shape Nx3x120x160）。run(x) 接受 float32 (3,120,160)，返回转向值。
    """

    def __init__(self, engine_path):
        import tensorrt as trt  # 车上才有；PC 单测不实例化本类
        lib = _load_cudart()
        if lib is not None:
            self._backend = 'cudart'
            self._cuda = _Cudart(lib)
        else:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('找不到 libcudart 且 torch CUDA 不可用，'
                                   'TensorRT 引擎无法运行')
            self._backend = 'torch'
            self._torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            self._engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError('引擎反序列化失败: %s（引擎须在本板用 deploy.py 编译）'
                               % engine_path)
        self._ctx = self._engine.create_execution_context()
        self._in_idx = self._out_idx = None
        for i in range(self._engine.num_bindings):
            if self._engine.binding_is_input(i):
                self._in_idx = i
            else:
                self._out_idx = i
        if self._engine.get_binding_dtype(self._in_idx) != trt.float32:
            raise RuntimeError('引擎输入不是 float32（本项目 deploy.py 只导出 fp32 IO）')
        in_shape = tuple(self._engine.get_binding_shape(self._in_idx))
        out_shape = tuple(self._engine.get_binding_shape(self._out_idx))
        if len(in_shape) != 4 or in_shape[1:] != (3, 120, 160):
            raise RuntimeError('引擎输入 shape=%s 不是 (N,3,120,160)，'
                               '不是本项目 deploy.py 导出的模型' % (in_shape,))
        self.in_shape = in_shape
        if self._backend == 'cudart':
            in_n = int(np.prod(in_shape))
            out_n = int(np.prod(out_shape))
            self._d_in = self._cuda.malloc(in_n * 4)
            self._d_out = self._cuda.malloc(out_n * 4)
            self._out = np.empty(out_n, dtype=np.float32)
        else:
            torch = self._torch
            self._in = torch.zeros(in_shape, device='cuda')
            self._out_t = torch.zeros(out_shape, device='cuda')

    def backend(self):
        return self._backend

    def run(self, x):
        """x: float32 (3,120,160) -> 转向值 float。"""
        if tuple(x.shape) != (3, 120, 160):
            raise ValueError('输入必须是 (3,120,160)，收到 %s' % (x.shape,))
        if self._backend == 'cudart':
            arr = np.ascontiguousarray(x, dtype=np.float32)
            self._cuda.memcpy(self._d_in, arr.ctypes.data, arr.nbytes,
                              _CUDA_MEMCPY_H2D)
            if hasattr(self._ctx, 'set_binding_shape'):
                self._ctx.set_binding_shape(self._in_idx, self.in_shape)
            if not self._ctx.execute_v2([self._d_in, self._d_out]):
                raise RuntimeError('TensorRT execute_v2 失败')
            self._cuda.memcpy(self._out.ctypes.data, self._d_out,
                              self._out.nbytes, _CUDA_MEMCPY_D2H)
            return float(self._out.reshape(-1)[0])
        torch = self._torch
        self._in[0].copy_(torch.from_numpy(np.ascontiguousarray(x, np.float32)))
        if hasattr(self._ctx, 'set_binding_shape'):
            self._ctx.set_binding_shape(self._in_idx, tuple(self._in.shape))
        if not self._ctx.execute_v2([self._in.data_ptr(), self._out_t.data_ptr()]):
            raise RuntimeError('TensorRT execute_v2 失败')
        torch.cuda.synchronize()
        return float(self._out_t.reshape(-1)[0].item())

    def __del__(self):
        cuda = getattr(self, '_cuda', None)
        if cuda is not None and getattr(self, '_backend', '') == 'cudart':
            try:
                cuda.free(getattr(self, '_d_in', None))
                cuda.free(getattr(self, '_d_out', None))
            except Exception:
                pass


def clamp(value, limit):
    if not limit or limit <= 0:
        return value
    return max(-limit, min(limit, value))


def make_twist(steering, speed, started, max_angular):
    """(linear_x, angular_z)：行为克隆——模型输出原样下发。
    未起步或 speed==0 一律 0/0（停车安全）；|angular| 超上限时限幅（只挡离群值）。"""
    if not started or not speed:
        return 0.0, 0.0
    return float(speed), float(clamp(steering, max_angular))


def apply_signs(gate, steering, base_speed, started, max_angular, now):
    """标志只改线速：红灯/行人/人行横道 -> 0（停），限速 -> --slow-speed；
    转向永远是模型输出（不分左右，不做任何转向动作）。"""
    return make_twist(steering, gate.speed(base_speed, now), started,
                      max_angular)


def key_action(ch):
    """单键 -> 'start' / 'stop' / 'quit' / None。"""
    if ch in KEY_START:
        return 'start'
    if ch in KEY_STOP:
        return 'stop'
    if ch in KEY_QUIT:
        return 'quit'
    return None


def build_input(warped_bgr, input_mode, hsv_cfg):
    """锁帧核心：本帧 -> 本帧的网络输入（与训练共用 to_input；mask 模式先做
    config/hsv.json 阈值的 lane_mask）。返回 float32 (3,H,W) 0..1。"""
    if input_mode == 'mask':
        m = lane_mask(warped_bgr, hsv_cfg)
        return to_input(m, 'mask')
    return to_input(warped_bgr, input_mode)


def input_visual(net, input_mode):
    """网络输入张量 -> 可显示 BGR（显示的就是模型真实看到的）。"""
    bgr = np.clip(net.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    if input_mode == 'hsv':
        bgr = cv2.cvtColor(bgr, cv2.COLOR_HSV2BGR)
    return bgr


def overlay_lane_mask(vis_bgr, hsv_cfg):
    """把 config 阈值下的车道掩码画成红色叠层（调试：看阈值是否压住线）。"""
    m = lane_mask(vis_bgr, hsv_cfg)
    vis_bgr = vis_bgr.copy()
    vis_bgr[m > 0] = (0, 0, 255)
    return vis_bgr


def draw_overlay(vis_bgr, steering, infer_ms, input_mode, started, note=None):
    """左上角黑底白字：转向（=实际下发值）、耗时、模式、标志状态。"""
    label = 'steer=%.3f' % steering
    lines = [label + ('' if started else '  [STOP]'),
             'infer=%.1fms  mode=%s' % (infer_ms, input_mode)]
    if note:
        lines.append('sign=%s' % note)
    fs = 0.32
    sizes = [cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0] for s in lines]
    w = max(s[0] for s in sizes) + 4
    h = sum(s[1] for s in sizes) + 4 + 2 * len(lines)
    cv2.rectangle(vis_bgr, (0, 0), (w, h), (0, 0, 0), -1)
    y = 2
    for s, (tw, th) in zip(lines, sizes):
        y += th
        cv2.putText(vis_bgr, s, (2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 255, 255), 1, cv2.LINE_AA)
        y += 2
    return vis_bgr


def drain_frames(cap, n=2):
    """丢弃 n 帧积压（起步瞬间排掉站立期的旧画面，锁帧防旧图驱动）。"""
    for _ in range(n):
        cap.grab()


def open_camera(cam_index, warmup=WARMUP_FRAMES):
    """开摄像头 + 设 1 帧缓冲（尽量只留最新帧）+ 丢 warmup 帧等曝光。
    返回 (cap, 预热成功帧数, 全白全黑告警 | None)。"""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        return cap, 0, None
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    good, last = 0, None
    for _ in range(warmup * 3):
        ret, f = cap.read()
        if not ret:
            continue
        last, good = f, good + 1
        if good >= warmup:
            break
    warn = None
    if last is not None:
        mean = float(last.mean())
        if mean > 235.0 or mean < 15.0:
            warn = ('WARNING: 画面全白/全黑 (mean=%.0f)，检查 --cam 1 / 光照 / 镜头盖'
                    % mean)
    return cap, good, warn


def run(args):
    import rospy
    from geometry_msgs.msg import Twist

    t0 = time.time()

    def _stage(msg):
        print('[car_line %5.1fs] %s' % (time.time() - t0, msg), flush=True)

    engine_path = args.engine or pick_engine(os.path.join(HERE, 'results'))
    if not engine_path:
        rospy.logerr('找不到引擎：results/ 下没有 .engine —— 先运行 '
                     'python3 modelsTool/deploy.py --build-engine，'
                     '或用 --engine 指定路径')
        return 1
    try:
        _stage('读 input_mode（sidecar/meta.json，不加载 torch）…')
        input_mode = engine_input_mode(engine_path, os.path.join(HERE, 'runs'),
                                       explicit=args.input_mode)
        _stage('input_mode=%s，反序列化引擎（ctypes 直连 cudart，免 torch）…'
               % input_mode)
        engine = TRTRunner(engine_path)
        _stage('引擎就绪（%s 后端）' % engine.backend())
    except ImportError:
        print('错误: 当前 python 没有 tensorrt / CUDA，无法加载引擎')
        return 1
    except Exception as e:
        print('错误: 加载引擎失败: %s' % e)
        return 1

    cfg = PerspectiveConfig.load(args.config)
    hsv_cfg = load_hsv_config(args.hsv_config)
    out_w, out_h = int(cfg.out_size[0]), int(cfg.out_size[1])

    rospy.init_node('e2e_dl_car_line', anonymous=True)
    cmd_pub = rospy.Publisher(args.cmd_topic, Twist, queue_size=1)
    rate = rospy.Rate(args.rate)

    gate = SignGate(limit_speed=args.slow_speed,
                    limit_duration=args.limit_duration,
                    person_hold=args.person_hold,
                    crosswalk_stop=args.crosswalk_stop,
                    crosswalk_reaction=args.crosswalk_reaction,
                    red_reaction=args.red_reaction)
    if args.sign_topic:
        from e2e.msg import YoloSign

        last_log = [None]

        def _on_sign(msg):
            gate.on_sign(msg.sign_type, rospy.get_time())
            reason = gate.reason(rospy.get_time())
            if (msg.sign_type, reason) != last_log[0]:
                last_log[0] = (msg.sign_type, reason)
                rospy.loginfo('标志: %s area=%.0f -> reason=%s',
                              msg.sign_type, msg.area, reason)

        rospy.Subscriber(args.sign_topic, YoloSign, _on_sign)
        rospy.loginfo('标志订阅: %s（红/行人/人行横道->停，限速->%.2f，'
                      '人行横道反应 %.1fs 且只生效一次；转向仍由模型）'
                      '；动作参数见文件开头 SIGN_* 常量',
                      args.sign_topic, args.slow_speed,
                      args.crosswalk_reaction)
    else:
        rospy.loginfo('标志订阅已停用（--sign-topic 为空）')

    _stage('打开摄像头 %d…' % args.cam)
    cap, warmed, warn = open_camera(args.cam)
    if not cap.isOpened():
        rospy.logerr('打不开摄像头 %d（Jetson 常有两个节点，画面空白可换 --cam %d）',
                     args.cam, 1 - args.cam)
        return 1
    if warmed < WARMUP_FRAMES:
        rospy.logwarn('摄像头预热只读到 %d/%d 帧' % (warmed, WARMUP_FRAMES))
    if warn:
        rospy.logwarn(warn)

    rospy.loginfo('引擎: %s（input_mode=%s）', engine_path, input_mode)
    rospy.loginfo('透视: %s out_size=(%d,%d)；恒速 %.2f（=采集线速）；'
                  '|angular|<=%.2f（仅挡离群值）；模型输出原样下发（行为克隆）',
                  args.config, out_w, out_h, args.speed, args.max_angular)
    rospy.loginfo('按键: r 起步 / s 停车（继续推理显示）/ q 退出（终端或图像窗口）')

    fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    keys = TerminalKeys(fd)
    if not args.no_display:
        cv2.namedWindow(WINDOW_CAM, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_CAM, out_w, out_h)
        cv2.namedWindow(WINDOW_INPUT, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_INPUT, out_w, out_h)

    started = False
    quit_flag = False
    M, M_size = None, None
    steering, infer_ms = 0.0, 0.0
    t_start = time.time()
    record_fp = None
    if args.record:
        record_fp = open(args.record, 'w', 1)
        record_fp.write('t,raw,pub_lin,pub_ang,started\n')
        rospy.loginfo('转向日志: %s（退出后可分析）', args.record)

    def handle(ch):
        """返回是否需要退出。"""
        nonlocal started
        action = key_action(ch)
        if action == 'start' and not started:
            started = True
            gate.reset()
            drain_frames(cap, 2)
            rospy.loginfo('起步: 恒速 %.2f m/s + 模型转向' % args.speed)
        elif action == 'stop' and started:
            started = False
            rospy.loginfo('停车（继续推理显示）')
        elif action == 'quit':
            return True
        return False

    try:
        while not rospy.is_shutdown():
            for ch in keys.poll():
                if handle(ch):
                    quit_flag = True
            if quit_flag:
                rospy.loginfo('收到 q，退出。')
                break

            ret, frame = cap.read()
            if not ret:
                rospy.logwarn_throttle(5.0, '摄像头读帧失败')
                rate.sleep()
                continue

            frame_h, frame_w = frame.shape[:2]
            if M is None or M_size != (frame_w, frame_h):
                M = build_homography(cfg, frame_w, frame_h)
                M_size = (frame_w, frame_h)
            warped = warp(frame, M, cfg.out_size)

            # ---- 锁帧：本帧 -> 本输入 -> 本推理 -> 本发布，同一次循环 ----
            net = build_input(warped, input_mode, hsv_cfg)
            t0 = time.time()
            steering = engine.run(net)
            infer_ms = (time.time() - t0) * 1000.0

            # ---- 行为克隆: 模型输出原样下发（未起步=0，超上限才限幅） ----
            now = rospy.get_time()
            lin, ang = apply_signs(gate, steering, args.speed, started,
                                   args.max_angular, now)
            twist = Twist()
            twist.linear.x = lin
            twist.angular.z = ang
            cmd_pub.publish(twist)
            rospy.loginfo_throttle(2.0, 'steer=%.3f  pub=(%.2f, %.3f)  infer=%.0fms',
                                   steering, lin, ang, infer_ms)
            if record_fp:
                record_fp.write('%.3f,%.4f,%.4f,%.4f,%d\n'
                                % (time.time() - t_start, steering, lin, ang,
                                   int(started)))

            if not args.no_display:
                note = gate.reason(now)
                vis_cam = draw_overlay(overlay_lane_mask(warped, hsv_cfg),
                                       ang, infer_ms, input_mode, started,
                                       note=note)
                vis_in = draw_overlay(input_visual(net, input_mode),
                                      ang, infer_ms, input_mode, started,
                                      note=note)
                cv2.imshow(WINDOW_CAM, vis_cam)
                cv2.imshow(WINDOW_INPUT, vis_in)
                win_key = cv2.waitKey(1) & 0xFF
                if win_key != 255 and win_key < 128:
                    if handle(chr(win_key)):
                        break
            rate.sleep()
    except rospy.ROSInterruptException:
        pass
    finally:
        try:
            stop = Twist()
            cmd_pub.publish(stop)
        except Exception:
            pass
        if record_fp:
            record_fp.close()
        cap.release()
        keys.restore()
        if not args.no_display:
            cv2.destroyAllWindows()
        rospy.loginfo('car_line 退出，已发停车指令。')
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == '__main__':
    sys.exit(main())