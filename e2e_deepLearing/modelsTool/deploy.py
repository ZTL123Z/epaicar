#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型部署一体化（把 e2e 老项目三个"优化"脚本合成一个，见 e2e/部署流程.md 第 5/6/7 节）。

    e2e/export_onnx.py       pth -> ONNX（opset 11 / 动态 batch）
    e2e/onnx_simplified.py   ONNX -> onnxsim 简化
    trtexec（车上）           ONNX -> TensorRT FP16 引擎

一条命令从训练产物走到可上车的引擎，全在这一份代码里：

    torch.load -> torch.onnx.export(opset 11) -> opset/IR 兼容化
    -> onnxsim 简化 -> onnxruntime 数值自检 -> trtexec --fp16 编译

用法（仓库根目录）：

    PC 全链路（torch + onnx + onnxsim + onnxruntime，缺哪个自动跳过哪步，
    但数值自检只有装了 onnxruntime 才会做——发布前建议在 PC 上装齐）：
        python modelsTool/deploy.py
        python modelsTool/deploy.py --ckpt runs/train_xxx/model_best.pth

    车上（python3 带 torch + onnx，缺 onnxsim/onnxruntime 自动跳过；
    trtexec 编译引擎必须在车上做——引擎绑定板子的 GPU + TensorRT 版本）：
        python3 modelsTool/deploy.py --build-engine

    PC 导出+简化后把 onnx 拷到车上，只编引擎（不重新导出）：
        python3 modelsTool/deploy.py --onnx results/xxx_simplified.onnx --build-engine

    不传 --ckpt 时自动选 runs/ 最新一次训练的 model_best.pth
    （与 car_line.py 的 pick_model 同一选模逻辑）。

产物默认写到 results/（名字带上训练目录，避免不同 run 的 model_best.onnx 互相覆盖）：
    <训练目录名>_<权重名>.onnx
    <训练目录名>_<权重名>_simplified.onnx      （装了 onnxsim 才有）
    <同名>_fp16.engine                          （--build-engine 才有）
"""

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from e2e_dl.input import INPUT_HEIGHT, INPUT_WIDTH, to_input

TRTEXEC_CANDIDATES = ('/usr/src/tensorrt/bin/trtexec',)
VERIFY_TOL = 1e-4


def pick_default_ckpt(runs_dir=None):
    """runs/ 最新一次训练的 model_best.pth（无 best 用 model_last.pth）。

    直接复用 car_line.py 的 pick_model —— 训练产物选哪份，部署端和
    推理端必须同一个答案。
    """
    try:
        import car_line
    except ImportError:
        return None
    return car_line.pick_model(runs_dir or os.path.join(REPO, 'runs'))


def base_name(ckpt_path):
    """产物基础名 = <父目录名>_<权重名>（各 run 的 model_best 互不覆盖）。

    ckpt 直接放在仓库根（如 ve7.pth）时退回文件名本身。
    """
    p = os.path.abspath(ckpt_path)
    stem = os.path.splitext(os.path.basename(p))[0]
    parent = os.path.basename(os.path.dirname(p))
    if parent in ('', os.path.basename(REPO)):
        return stem
    return parent + '_' + stem


def load_checkpoint(ckpt_path):
    """pth -> (AutoDriveNet eval, input_mode)。

    兼容两种格式：本仓库 train.py 的 {'model', 'input_mode', ...} 和
    e2e 老 train.py 的 {'model', ...}（input_mode 缺省 hsv）。
    """
    import torch
    from e2e_dl.model import AutoDriveNet
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
        input_mode = ckpt.get('input_mode', 'hsv')
    else:
        state_dict, input_mode = ckpt, 'hsv'
    model = AutoDriveNet()
    model.load_state_dict(state_dict)
    model.eval()
    return model, input_mode


def trace_input(img_path, input_mode):
    """trace 示例输入。--img 给了就按训练同一链路 to_input() 变换；
    缺省全零张量（网络无数据依赖分支，零输入即可 trace）。"""
    arr = None
    if img_path:
        import cv2
        img = cv2.imread(img_path)
        if img is None:
            raise SystemExit('❌ 读图失败: %s' % img_path)
        arr = to_input(img, input_mode)
        print('🔍 trace 输入: %s (mode=%s)' % (img_path, input_mode))
    else:
        arr = np.zeros((3, INPUT_HEIGHT, INPUT_WIDTH), np.float32)
        print('ℹ️ 未传 --img，用全零张量 trace (3x%dx%d, mode=%s)' %
              (INPUT_HEIGHT, INPUT_WIDTH, input_mode))
    import torch
    return torch.from_numpy(arr).unsqueeze(0)

def export_onnx(model, x, out_path):
    """pth -> ONNX（opset 11 / 动态 batch / input-output 命名与 trtCrun 一致）。

    优先老 TorchScript 导出器：产出 opset11 / IR6，跟车上老 TensorRT 最稳。
    torch>=2.9 默认 dynamo 导出器会产 opset18/IR10，必须显式 dynamo=False；
    torch 1.x（车上）没有 dynamo 参数，直接老导出器。
    """
    import torch
    kw = dict(export_params=True, opset_version=11,
              do_constant_folding=True,
              input_names=['input'], output_names=['output'],
              dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}})
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        try:
            torch.onnx.export(model, x, out_path, dynamo=False, **kw)
            print('ℹ️ 使用 TorchScript 导出器 (dynamo=False)')
            return
        except TypeError as e:
            print('ℹ️ dynamo=False 不可用(%s)，改用默认导出器' % e)
    torch.onnx.export(model, x, out_path, **kw)


def compat_onnx(path):
    """opset 强制 11、IR<=7、删 opset14 才有的 Reshape.allowzero 属性。

    老 TorchScript 导出器产出的本来就是 opset11/IR6，这一步是统一兜底；
    返回 (ir_version, opset)。没装 onnx（跳过，trtexec 照样能编）返回 None。
    """
    try:
        import onnx
    except ImportError:
        print('⚠️ 没装 onnx，跳过兼容化（trtexec 仍可编译）')
        return None
    m = onnx.load(path)
    for node in m.graph.node:
        for a in list(node.attribute):
            if a.name == 'allowzero':
                node.attribute.remove(a)
    if len(m.opset_import) == 0:
        oi = m.opset_import.add()
        oi.domain = ''
    m.opset_import[0].version = 11
    m.ir_version = min(m.ir_version or 7, 7)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return m.ir_version, m.opset_import[0].version


def verify_with_onnxruntime(path, ref_in, ref_out):
    """onnxruntime vs PyTorch 数值自检。

    返回 True/False；没装 onnxruntime 返回 None（跳过，不算失败）。
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print('⚠️ 没装 onnxruntime，跳过数值自检（发布前建议在 PC 上验一次）')
        return None
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    got = sess.run(None, {'input': ref_in.numpy()})[0]
    diff = float(np.max(np.abs(got - ref_out)))
    print('✅ 数值自检: %s 与 PyTorch 最大误差 %.2e（阈值 %.0e）' %
          (os.path.basename(path), diff, VERIFY_TOL))
    if diff >= VERIFY_TOL:
        return False
    return True


def simplify_onnx(src, dst):
    """onnxsim 常量折叠（只折 Shape/Gather/Concat 一类节点，权重不动）。

    返回输出路径；没装 onnxsim 或简化失败返回 None（引擎可从未简化 onnx 编译）。
    """
    try:
        import onnx
        from onnxsim import simplify
    except ImportError:
        print('⚠️ 没装 onnxsim，跳过简化（trtexec 用未简化 onnx 也能编引擎）')
        return None
    m, check = simplify(onnx.load(src))
    if not check:
        print('❌ onnxsim 简化失败，保留未简化 onnx')
        return None
    onnx.save(m, dst)
    print('✅ ONNX 简化: %s -> %s' % (src, dst))
    return dst

def find_trtexec(explicit=None):
    """找 trtexec：显式路径 > PATH > /usr/src/tensorrt/bin。找不到返回 None。"""
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    cand = shutil.which('trtexec')
    if cand:
        return cand
    for p in TRTEXEC_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def build_engine(onnx_path, engine_path, trtexec, fp16=True):
    """trtexec --onnx ... --saveEngine ... [--fp16]，完整日志落在 <engine>.trtexec.log。"""
    cmd = [trtexec, '--onnx=' + onnx_path, '--saveEngine=' + engine_path]
    if fp16:
        cmd.append('--fp16')
    print('🚀 编译引擎: %s' % ' '.join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            universal_newlines=True)
    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        lines.append(line)
        low = line.lower()
        if ('error' in low or 'failed' in low or 'passed' in low
                or line.startswith('&&&&') or low.startswith('[e]')):
            print('   ' + line[:160])
    proc.wait()
    log_path = engine_path + '.trtexec.log'
    with open(log_path, 'w') as f:
        f.write('\n'.join(lines))
    ok = proc.returncode == 0 and os.path.isfile(engine_path)
    if ok:
        print('✅ 引擎已生成: %s（日志 %s）' % (engine_path, log_path))
    else:
        print('❌ 引擎编译失败 returncode=%s（完整日志 %s）' %
              (proc.returncode, log_path))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='pth -> ONNX -> onnxsim 简化 -> trtexec FP16 引擎（一体化）')
    ap.add_argument('--ckpt', default=None,
                    help='训练产物 pth；缺省自动选 runs/ 最新 model_best.pth')
    ap.add_argument('--onnx', default=None,
                    help='从现成 onnx 开始（跳过导出；PC 导出简化后车上只编引擎用）')
    ap.add_argument('--img', default=None,
                    help='trace 输入图（任意尺寸 BGR，按 input_mode 走 to_input）；缺省全零')
    ap.add_argument('--out-dir', default=os.path.join(REPO, 'results'),
                    help='产物目录（默认 results/）')
    ap.add_argument('--build-engine', action='store_true',
                    help='调 trtexec 编 FP16 引擎（必须在车上执行）')
    ap.add_argument('--no-fp16', action='store_true', help='编非 fp16 引擎')
    ap.add_argument('--no-simplify', action='store_true', help='跳过 onnxsim 简化')
    ap.add_argument('--no-verify', action='store_true', help='跳过 onnxruntime 数值自检')
    ap.add_argument('--trtexec', default=None,
                    help='trtexec 路径（缺省 PATH 或 /usr/src/tensorrt/bin 里找）')
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    artifacts = []
    engine_path = None
    input_mode = None

    # ---------- 1. 起点：现成 onnx，或从 pth 导出 ----------
    if args.onnx:
        if not os.path.isfile(args.onnx):
            print('❌ 找不到 onnx: %s' % args.onnx)
            return 1
        onnx_path = args.onnx
        ref_in = ref_out = None
        print('🔍 从现成 ONNX 开始: %s' % onnx_path)
    else:
        ckpt = args.ckpt or pick_default_ckpt()
        if ckpt is None:
            print('❌ 没找到训练产物：传 --ckpt，或先跑 modelsTool/train.py')
            return 1
        print('🚀 代码开始运行...')
        print('🔍 正在加载模型: %s' % ckpt)
        try:
            model, input_mode = load_checkpoint(ckpt)
        except Exception as e:
            print('❌ 加载模型失败: %s' % e)
            return 1
        print('✅ 模型加载完成 (input_mode=%s)' % input_mode)

        onnx_path = os.path.join(args.out_dir, base_name(ckpt) + '.onnx')
        ref_in = trace_input(args.img, input_mode)
        import torch
        with torch.no_grad():
            ref_out = model(ref_in).numpy()
        try:
            export_onnx(model, ref_in, onnx_path)
            print('✅ ONNX 已保存: %s' % onnx_path)
        except Exception as e:
            print('❌ ONNX 导出失败: %s' % e)
            return 1
        artifacts.append(onnx_path)

    # ---------- 2. 兼容化 + 数值自检 ----------
    info = compat_onnx(onnx_path)
    if info:
        print('✅ 已兼容化: opset %s / IR %s' % (info[1], info[0]))
    if not args.no_verify:
        if ref_in is None:
            print('ℹ️ --onnx 模式没有 PyTorch 参考，跳过数值自检')
        else:
            ok = verify_with_onnxruntime(onnx_path, ref_in, ref_out)
            if ok is False:
                print('❌ 数值自检未过，产物不可信，先别上车')
                return 1

    # ---------- 3. onnxsim 简化 ----------
    final_onnx = onnx_path
    if not args.no_simplify:
        stem = os.path.splitext(onnx_path)[0]
        if stem.endswith('_simplified'):
            print('ℹ️ 输入已是简化文件，跳过再简化')
        else:
            out = simplify_onnx(onnx_path, stem + '_simplified.onnx')
            if out:
                final_onnx = out
                artifacts.append(out)
                if not args.no_verify and ref_in is not None:
                    ok = verify_with_onnxruntime(final_onnx, ref_in, ref_out)
                    if ok is False:
                        print('❌ 简化后数值不对，别上车')
                        return 1

    # ---------- 4. trtexec 引擎 ----------
    if args.build_engine:
        trt = find_trtexec(args.trtexec)
        if trt is None:
            print('❌ 找不到 trtexec（--trtexec 指定路径；引擎必须在车上编）')
            return 1
        stem = os.path.splitext(final_onnx)[0]
        engine_path = stem + ('.engine' if args.no_fp16 else '_fp16.engine')
        if not build_engine(final_onnx, engine_path, trt,
                            fp16=not args.no_fp16):
            return 1
        artifacts.append(engine_path)
        # sidecar json：car_line.py 启动时秒读 input_mode（免 torch.load 权重）
        sidecar_path = engine_path[:-len('.engine')] + '.json'
        sidecar = {'engine': os.path.basename(engine_path),
                   'input_hw': [INPUT_HEIGHT, INPUT_WIDTH],
                   'built': time.strftime('%Y-%m-%d %H:%M:%S')}
        if input_mode:
            sidecar['input_mode'] = input_mode
        try:
            with open(sidecar_path, 'w', encoding='utf-8') as f:
                json.dump(sidecar, f, ensure_ascii=False, indent=2)
            print('✅ sidecar: %s%s' % (
                sidecar_path,
                '（input_mode=%s）' % input_mode if input_mode
                else '（--onnx 模式无 input_mode，推理端回退 meta/ckpt）'))
            artifacts.append(sidecar_path)
        except (IOError, OSError) as e:
            print('⚠️ sidecar 写入失败（不影响引擎）: %s' % e)

    # ---------- 汇总 ----------
    print('\n📌 产物清单:')
    for a in artifacts or [onnx_path]:
        print('   %s' % a)
    if engine_path:
        print('\n下一步: e2e/car/trtCrun1.py 的 ENGINE_PATH 改成引擎路径；'
              '\n       car_line.py 自动使用 results/ 最新 .engine。')
    else:
        print('\n下一步: 车上运行 python3 modelsTool/deploy.py '
              '--onnx <simplified.onnx> --build-engine 编引擎；'
              '\n       car_line.py 自动使用 results/ 最新 .engine。')
    return 0


if __name__ == '__main__':
    sys.exit(main())