# -*- coding: utf-8 -*-
"""按弯度分段评测：模型在各 |标签| 区间的误差与偏差。

用法:
    python3 modelsTool/eval_bands.py                 # 最新一次训练的 model_best.pth + val.txt
    python3 modelsTool/eval_bands.py --split train   # 看训练集（对照过拟合）
    python3 modelsTool/eval_bands.py --run runs/train_20261217_162234

解读:
    小弯段(0.15~1.0)偏差明显为负 -> 模型欠打舵（小弯压线的直接证据），补小弯数据
    各段偏差都在 ±0.05 上下     -> 模型没问题，去调车端参数（speed / steer-comp / turn-slow）
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'modelsTool'))

import numpy as np
import torch
from torch.utils.data import DataLoader

from e2e_dl.model import AutoDriveNet

try:
    from train import AutoDriveDataset          # 与训练完全同一套预处理
except ImportError:
    from modelsTool.train import AutoDriveDataset

DEFAULT_BANDS = (0.0, 0.15, 0.5, 1.0, 1.5, 99.0)
BAND_NAMES = ['直道 <0.15', '小弯 0.15~0.5', '中弯 0.5~1.0',
              '大弯 1.0~1.5', '满舵 >=1.5']


def latest_run(runs_dir):
    best = None
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, 'model_best.pth')):
            best = d
    return best


def load_state(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict):
        for key in ('model', 'state_dict', 'model_state'):
            if key in ckpt:
                return ckpt[key]
    return ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default=None, help='runs/xxx 目录；默认取最新的')
    ap.add_argument('--split', default='val', choices=['val', 'train', 'test'])
    ap.add_argument('--list', dest='list_path', default=None,
                    help='直接指定样本列表 txt（覆盖 --split）')
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()

    run_dir = args.run or latest_run(os.path.join(HERE, 'runs'))
    if not run_dir:
        print('runs/ 下没有可用训练目录')
        return 1
    list_path = args.list_path or os.path.join(
        HERE, 'data', 'raw', 'lists', '%s.txt' % args.split)
    ckpt_path = os.path.join(run_dir, 'model_best.pth')

    import json
    meta_path = os.path.join(run_dir, 'meta.json')
    input_mode = 'hsv'
    data_dir = os.path.join(HERE, 'data', 'raw')
    if os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        input_mode = meta.get('input_mode', input_mode)
        data_dir = meta.get('data_dir', data_dir)

    print('run=%s  ckpt=%s  input_mode=%s  data=%s'
          % (os.path.basename(run_dir), os.path.basename(ckpt_path),
             input_mode, data_dir))

    dataset = AutoDriveDataset(data_dir, list_path, input_mode)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False,
                        num_workers=2)

    net = AutoDriveNet()
    net.load_state_dict(load_state(ckpt_path))
    net.eval()

    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(net(x).view(-1).numpy())
            labels.append(y.view(-1).numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    err = preds - labels

    print('\n共 %d 帧   总体 MAE=%.4f   平均偏差=%+.4f'
          % (len(labels), float(np.abs(err).mean()), float(err.mean())))
    print('\n%-16s %6s %8s %9s %9s %9s'
          % ('弯度段', '帧数', 'MAE', '平均偏差', '偏差std', '最大|err|'))
    for i, name in enumerate(BAND_NAMES):
        lo = DEFAULT_BANDS[i]
        hi = DEFAULT_BANDS[i + 1]
        sel = (np.abs(labels) >= lo) & (np.abs(labels) < hi)
        n = int(sel.sum())
        if n == 0:
            print('%-16s %6d %8s %9s %9s %9s' % (name, 0, '-', '-', '-', '-'))
            continue
        e = err[sel]
        print('%-16s %6d %8.4f %+9.4f %9.4f %9.4f'
              % (name, n, float(np.abs(e).mean()), float(e.mean()),
                 float(e.std()), float(np.abs(e).max())))
    print('\n偏差为负 = 模型输出比标签小（欠打舵 -> 小弯压线）')
    print('偏差为正 = 模型输出比标签大（打过舵 -> 转过）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
