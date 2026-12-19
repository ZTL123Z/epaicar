#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端训练（对应 e2e/train.py；数据来自 data_collect.py 多圈合并的列表）。

在装了 torch 的 PC 或车上运行（仓库根目录）:
    python datasetsTool/create_data_lists.py --data-dir data/raw
    python modelsTool/train.py --data-dir data/raw

配方与 e2e 能跑直线的 train.py 一致: AutoDriveNet + Adam(1e-4) + MSELoss，
输入 3x120x160，输入变换统一走 e2e_dl.input.to_input(mode)。
输出 runs/train_<时间戳>/: model_last.pth（每轮覆盖）、model_best.pth（验证
MSE 最优）、log.csv、tensorboard（装了才启用）。checkpoint 里记录
input_mode / data_dir —— 车端推理节点必须用同一 mode 加载。
"""

import argparse
import csv
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from e2e_dl.input import INPUT_MODES, to_input
from e2e_dl.model import AutoDriveNet


class AutoDriveDataset(Dataset):
    """列表文件数据集，每行: <相对 data_dir 的路径> <angular_z>。

    --input mask 时改读 masks/ 下的同名 png（frames/xx.jpg -> masks/xx.png）。
    """

    def __init__(self, data_dir, list_path, input_mode):
        self.data_dir = data_dir
        self.input_mode = input_mode
        self.samples = []
        with open(list_path, encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    self.samples.append((parts[0], float(parts[1])))
        if not self.samples:
            raise ValueError('列表为空: %s' % list_path)

    def __len__(self):
        return len(self.samples)

    def _read_image(self, path):
        if self.input_mode == 'mask':
            path = path.replace('/frames/', '/masks/')[:-4] + '.png'
            img = cv2.imread(os.path.join(self.data_dir, path),
                            cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(os.path.join(self.data_dir, path),
                             cv2.IMREAD_COLOR)
        if img is None:
            raise IOError('读取图片失败: %s' % path)
        return img

    def __getitem__(self, i):
        path, angle = self.samples[i]
        x = torch.from_numpy(to_input(self._read_image(path), self.input_mode))
        y = torch.tensor([angle], dtype=torch.float32)
        return x, y


def evaluate(model, loader, criterion, device):
    """返回 (MSE, MAE)；MAE 单位为 angular_z（rad/s），便于直接对照舵量。"""
    model.eval()
    total, abs_total, count = 0.0, 0.0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            pred = model(imgs)
            loss = criterion(pred.float(), labels)
            total += loss.item() * imgs.size(0)
            abs_total += (pred.float() - labels).abs().sum().item()
            count += imgs.size(0)
    return total / max(count, 1), abs_total / max(count, 1)


def parse_gpus(spec):
    """'0' / '0,1' -> [0] / [0, 1]。"""
    ids = []
    for part in str(spec).split(','):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise SystemExit('--gpus 只接受逗号分隔的显卡序号（如 0 或 0,1），收到: %s'
                             % spec)
        ids.append(int(part))
    return ids or [0]


def unwrap(model):
    """DataParallel 包过一层，存权重/导出要用里面的裸模型。"""
    return model.module if isinstance(model, nn.DataParallel) else model


def main(argv=None):
    ap = argparse.ArgumentParser(description='端到端训练: 透视小图 -> angular_z')
    ap.add_argument('--data-dir', default=os.path.join(REPO, 'data', 'raw'),
                    help='采集根目录（其下 lists/ 要有 train.txt）')
    ap.add_argument('--lists-dir', default=None,
                    help='列表目录，默认 <data-dir>/lists；'
                         '用 create_data_lists.py --out-dir 生成的自定义目录时指定')
    ap.add_argument('--input', default='hsv', choices=INPUT_MODES,
                    help='输入模式，默认 hsv（老 e2e 跑直线配方）；'
                         '必须与将来车端推理一致；mask 模式读 masks/*.png')
    ap.add_argument('--batch-size', type=int, default=128,
                    help='默认 128（batch 32 时单卡利用率太低）；实测见 README/提交记录')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=2e-4,
                    help='batch 32 的老配方是 1e-4；batch 放大到 128 时按 '
                         'linear scaling 该给 4e-4，这里取 sqrt scaling 的 2e-4 '
                         '更稳（实测 3 轮内 4e-4 略快，长训无 schedule 时偏激进）')
    ap.add_argument('--num-workers', type=int, default=0,
                    help='Windows 默认 0；实测开 4（配合 persistent_workers）'
                         '每轮 21s -> 4.9s，开 8 -> 2.8s，首轮要多花 40~70s 起进程')
    ap.add_argument('--prefetch-factor', type=int, default=2,
                    help='仅 num_workers>0 时生效')
    ap.add_argument('--gpus', default='0',
                    help='用哪几张卡，默认 "0"；两张卡写 "0,1"（DataParallel）')
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=None,
                    help='混合精度；不写 = CUDA 上开、CPU 上关')
    ap.add_argument('--seed', type=int, default=256)
    ap.add_argument('--resume', default=None,
                    help='续训 checkpoint 路径（如 runs/train_x/model_last.pth）')
    ap.add_argument('--out-dir', default=None, help='默认 runs/train_<时间戳>')
    args = ap.parse_args(argv)

    lists_dir = args.lists_dir or os.path.join(args.data_dir, 'lists')
    train_list = os.path.join(lists_dir, 'train.txt')
    if not os.path.isfile(train_list):
        print('错误: 缺少 %s' % train_list)
        print('先运行: python3 datasetsTool/create_data_lists.py --data-dir %s'
              % args.data_dir)
        return 1
    val_list = os.path.join(lists_dir, 'val.txt')
    test_list = os.path.join(lists_dir, 'test.txt')

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # 必须在任何 CUDA 调用之前设置，否则 torch 已经拿到全部卡
    gpu_ids = parse_gpus(args.gpus)
    if torch.cuda.is_available():
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(i) for i in gpu_ids)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        print('设备:', ', '.join(torch.cuda.get_device_name(i)
                                for i in range(torch.cuda.device_count())))
    else:
        print('设备: CPU')

    use_amp = args.amp if args.amp is not None else (device.type == 'cuda')
    if use_amp and device.type != 'cuda':
        print('提示: CPU 上 AMP 无收益，已关闭')
        use_amp = False
    multi_gpu = (device.type == 'cuda' and len(gpu_ids) > 1
                 and torch.cuda.device_count() > 1)
    print('AMP: %s    GPU: %s' % ('开' if use_amp else '关',
                                  '2 卡 DataParallel' if multi_gpu else '单卡'))

    train_set = AutoDriveDataset(args.data_dir, train_list, args.input)
    val_set = (AutoDriveDataset(args.data_dir, val_list, args.input)
               if os.path.isfile(val_list) else None)
    test_set = (AutoDriveDataset(args.data_dir, test_list, args.input)
                if os.path.isfile(test_list) else None)
    print('样本: train %d, val %d, test %d；输入模式 %s'
          % (len(train_set), len(val_set) if val_set else 0,
             len(test_set) if test_set else 0, args.input))

    # num_workers=0 时 persistent_workers / prefetch_factor 会直接报错，按需传
    dl_kwargs = dict(num_workers=args.num_workers,
                     pin_memory=(device.type == 'cuda'))
    if args.num_workers > 0:
        dl_kwargs['persistent_workers'] = True
        dl_kwargs['prefetch_factor'] = args.prefetch_factor
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        **dl_kwargs)
    val_loader = (DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             **dl_kwargs)
                  if val_set else None)

    model = AutoDriveNet().to(device)
    if multi_gpu:
        model = nn.DataParallel(model, device_ids=list(range(len(gpu_ids))))
    criterion = nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_epoch, best = 1, float('inf')
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        unwrap(model).load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best = ckpt.get('best_val', float('inf'))
        if ckpt.get('input_mode') and ckpt['input_mode'] != args.input:
            print('警告: 续训模型 input_mode=%s 与本次 --input %s 不一致'
                  % (ckpt['input_mode'], args.input))
        print('从 %s 续训，epoch %d 起' % (args.resume, start_epoch))

    out_dir = args.out_dir or os.path.join(
        REPO, 'runs', time.strftime('train_%Y%m%d_%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    print('输出目录:', out_dir)
    # meta.json：车端推理节点秒读 input_mode（免 torch.load 整个权重）
    try:
        with open(os.path.join(out_dir, 'meta.json'), 'w',
                  encoding='utf-8') as f:
            json.dump({'input_mode': args.input,
                       'data_dir': os.path.abspath(args.data_dir),
                       'created': time.strftime('%Y-%m-%d %H:%M:%S')},
                      f, ensure_ascii=False, indent=2)
    except (IOError, OSError):
        pass

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=out_dir)
    except Exception:
        writer = None
        print('（未装 tensorboard，跳过监控；log.csv 仍会记录）')

    def save_ckpt(name, epoch):
        torch.save({'model': unwrap(model).state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'best_val': best,
                    'input_mode': args.input,
                    'data_dir': os.path.abspath(args.data_dir)},
                   os.path.join(out_dir, name))

    log_path = os.path.join(out_dir, 'log.csv')
    resume_same_dir = bool(args.resume) and os.path.isfile(log_path)
    if not resume_same_dir:
        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss',
                                    'train_mae', 'val_mae'])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total, abs_total, count = 0.0, 0.0, 0
        t0 = time.time()
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                pred = model(imgs)
                loss = criterion(pred.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * imgs.size(0)
            abs_total += (pred.detach().float() - labels).abs().sum().item()
            count += imgs.size(0)
        train_sec = time.time() - t0
        train_loss = total / max(count, 1)
        train_mae = abs_total / max(count, 1)

        val_loss = val_mae = None
        if val_loader is not None:
            val_loss, val_mae = evaluate(model, val_loader, criterion, device)
            if val_loss < best:
                best = val_loss
                save_ckpt('model_best.pth', epoch)
        if writer is not None:
            writer.add_scalar('train/MSE', train_loss, epoch)
            writer.add_scalar('train/MAE', train_mae, epoch)
            if val_loss is not None:
                writer.add_scalar('val/MSE', val_loss, epoch)
                writer.add_scalar('val/MAE', val_mae, epoch)
        print('epoch %d/%d  train %.6f/%.4f%s  %.1fs'
              % (epoch, args.epochs, train_loss, train_mae,
                 ('  val %.6f/%.4f' % (val_loss, val_mae))
                 if val_loss is not None else '', train_sec))
        with open(log_path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([epoch, '%.6f' % train_loss,
                                    ('%.6f' % val_loss)
                                    if val_loss is not None else '',
                                    '%.6f' % train_mae,
                                    ('%.6f' % val_mae)
                                    if val_mae is not None else ''])
        save_ckpt('model_last.pth', epoch)

    if writer is not None:
        writer.close()
    if test_set is not None and len(test_set):
        test_loader = DataLoader(test_set, batch_size=args.batch_size,
                                 shuffle=False, **dl_kwargs)
        test_mse, test_mae = evaluate(model, test_loader, criterion, device)
        print('测试集 MSE: %.6f  MAE: %.4f' % (test_mse, test_mae))
    if device.type == 'cuda':
        peak = torch.cuda.max_memory_allocated()
        print('峰值显存: %.0f MB (%.2f GB)' % (peak / 1024 ** 2, peak / 1024 ** 3))
    print('完成。模型在 %s' % out_dir)
    if val_loader is not None:
        print('最优验证 MSE: %.6f（model_best.pth）' % best)
    return 0


if __name__ == '__main__':
    sys.exit(main())