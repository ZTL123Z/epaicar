#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把多个采集 session 合并成训练/测试列表（对应 e2e/create_data_lists.py
与 Demo 的 Create_Data_Liet.py；split 已在采集时逐帧定好，这里只做合并）。

用法（仓库根目录，车上或 PC 均可，纯标准库）:
    python3 datasetsTool/create_data_lists.py --data-dir data/raw

可选:
    --split-by session          整段划分：session_* 随机（固定 seed）分配到
                                train/val/test，不再按帧抽（默认 frame = 现有行为）
    --val-ratio 0.15            整段划分时给 val 的 session 比例（默认 0.15）
    --test-ratio 0.15           整段划分时给 test 的 session 比例（默认 0.15）
    --val-every 20              每 20 个训练帧抽 1 帧做验证集（时间上相邻）
    --straight-max-ratio 0.6    训练集直道帧(|angular_z|<=0.05)占比上限
                                （多圈采集后直道占比过高时用；只动训练集）
    --exclude-file <file>       坏帧清单（clean_dataset.py 生成），命中不进列表
    --out-dir <dir>             列表输出目录，默认 <data-dir>/lists

--split-by session 时 --val-every / --straight-max-ratio 不生效（打印提示），
采集时逐帧写下的 split 列也被忽略：整段划分下 val/test 与 train 在时间上完全
不重叠，是唯一不会让「相邻帧同时进训练和验证」的划分方式。

生成 train.txt / test.txt（可选 val.txt），每行:
    <相对 data-dir 的 frames 路径> <angular_z>
路径用 '/' 分隔，训练时按 data_dir 拼接。
"""

import argparse
import csv
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

STRAIGHT_EPS = 0.05


def iter_sessions(data_dir):
    if not os.path.isdir(data_dir):
        return
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if (name.startswith('session_') and os.path.isdir(path)
                and os.path.isfile(os.path.join(path, 'labels.csv'))):
            yield name, os.path.join(path, 'labels.csv')


def load_rows(data_dir):
    """返回 [(img_relpath, angular_z, split)]，按 session 与采集顺序。"""
    rows = []
    for name, csv_path in iter_sessions(data_dir):
        with open(csv_path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                img = '%s/frames/%s' % (name, r['filename'])
                rows.append((img, float(r['angular_z']), r['split']))
    return rows


def drop_missing_files(data_dir, rows):
    """图片文件不在磁盘上的行剔除（例如手工删过文件）。"""
    missing = {r[0] for r in rows
               if not os.path.isfile(os.path.join(data_dir, r[0]))}
    if missing:
        print('警告: %d 帧图片缺失已跳过（例如 %s）' % (len(missing), sorted(missing)[0]))
        rows = [r for r in rows if r[0] not in missing]
    return rows


def is_straight(angle):
    return abs(angle) <= STRAIGHT_EPS


def histogram(rows, width=0.05):
    """角度直方图文本，看标签分布是否偏直道。"""
    bins = Counter(int(a / width) for _, a, _ in rows)
    if not bins:
        return '  （无数据）'
    out = []
    for b in range(min(bins), max(bins) + 1):
        n = bins.get(b, 0)
        if n:
            out.append('  [% .2f, % .2f) : %d' % (b * width, (b + 1) * width, n))
    return '\n'.join(out)


def write_list(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for img, angle, _ in rows:
            f.write('%s %s\n' % (img, angle))
    print('%s: %d 条' % (os.path.basename(path), len(rows)))


def cap_straight(train_rows, max_ratio, rng):
    """训练集直道帧超过占比上限时随机丢弃多余直道帧。"""
    n = len(train_rows)
    if n == 0 or max_ratio >= 1.0:
        return train_rows, 0
    straight = [i for i, r in enumerate(train_rows) if is_straight(r[1])]
    target = int(max_ratio * n)
    if len(straight) <= target:
        return train_rows, 0
    drop = set(rng.sample(straight, len(straight) - target))
    kept = [r for i, r in enumerate(train_rows) if i not in drop]
    return kept, len(drop)


def assign_sessions(session_names, val_ratio, test_ratio, seed):
    """按 session 整段划分，返回 (train_names, val_names, test_names) 三个 set。

    固定 seed 打乱后按比例切分，val/test 至少各 1 段，train 至少 1 段。
    段数不足或比例过大时抛 ValueError（调用方负责打印并退出）。
    """
    names = sorted(session_names)
    n = len(names)
    if n < 3:
        raise ValueError('只有 %d 个 session，不足以整段划分 train/val/test'
                         % n)
    rng = random.Random(seed)
    rng.shuffle(names)
    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
    n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
    if n_val + n_test >= n:
        raise ValueError('%d 个 session 里要拿 %d 个给 val/test，训练集就空了'
                         % (n, n_val + n_test))
    n_train = n - n_val - n_test
    return (set(names[:n_train]),
            set(names[n_train:n_train + n_val]),
            set(names[n_train + n_val:]))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='合并采集 session 生成训练/测试列表')
    ap.add_argument('--data-dir', default=os.path.join(REPO, 'data', 'raw'),
                    help='采集输出根目录（含 session_*，默认 <repo>/data/raw）')
    ap.add_argument('--out-dir', default=None,
                    help='列表输出目录，默认 <data-dir>/lists')
    ap.add_argument('--split-by', choices=('frame', 'session'), default='frame',
                    help='frame = 沿用采集时逐帧 split（默认，现有行为）；'
                         'session = 整段划分，val/test 与 train 时间上不重叠')
    ap.add_argument('--val-ratio', type=float, default=0.15,
                    help='--split-by session 时给 val 的 session 比例（默认 0.15）')
    ap.add_argument('--test-ratio', type=float, default=0.15,
                    help='--split-by session 时给 test 的 session 比例（默认 0.15）')
    ap.add_argument('--val-every', type=int, default=0,
                    help='>1 时每 N 个训练帧抽 1 帧做验证集（默认关闭）')
    ap.add_argument('--straight-max-ratio', type=float, default=1.0,
                    help='训练集直道帧占比上限，默认 1.0 不限制')
    ap.add_argument('--seed', type=int, default=256)
    ap.add_argument('--exclude-file', default=None,
                    help='坏帧清单文件（每行 "<relpath> [原因]"，见 clean_dataset.py）；'
                         '命中的帧不进任何列表')
    args = ap.parse_args(argv)

    rows = load_rows(args.data_dir)
    if not rows:
        print('错误: %s 下没有可用的 session_*' % args.data_dir)
        return 1
    if args.exclude_file:
        if not os.path.isfile(args.exclude_file):
            print('错误: --exclude-file 不存在: %s' % args.exclude_file)
            return 1
        excl = set()
        with open(args.exclude_file, encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if parts:
                    excl.add(parts[0])
        before = len(rows)
        rows = [r for r in rows if r[0] not in excl]
        print('排除清单 %s: 剔除 %d 帧，剩 %d'
              % (args.exclude_file, before - len(rows), len(rows)))
    rows = drop_missing_files(args.data_dir, rows)
    if not rows:
        print('错误: 过滤后没有剩余帧')
        return 1

    per_session = Counter(r[0].split('/')[0] for r in rows)
    print('发现 %d 个 session:' % len(per_session))
    for name, n in sorted(per_session.items()):
        print('  %s: %d 帧' % (name, n))

    val = []
    if args.split_by == 'session':
        print('按 session 整段划分（本模式下 args.val_every=%d / '
              'args.straight_max_ratio=%.2f 不生效，采集时的逐帧 split 列也忽略）'
              % (args.val_every, args.straight_max_ratio))
        session_names = sorted({r[0].split('/')[0] for r in rows})
        try:
            train_names, val_names, test_names = assign_sessions(
                session_names, args.val_ratio, args.test_ratio, args.seed)
        except ValueError as e:
            print('错误: %s' % e)
            return 1
        train = [r for r in rows if r[0].split('/')[0] in train_names]
        val = [r for r in rows if r[0].split('/')[0] in val_names]
        test = [r for r in rows if r[0].split('/')[0] in test_names]
        for label, names, items in (('train', train_names, train),
                                    ('val', val_names, val),
                                    ('test', test_names, test)):
            print('  %-5s %2d 段 %5d 帧: %s'
                  % (label, len(names), len(items), ', '.join(sorted(names))))
    else:
        train = [r for r in rows if r[2] == 'train']
        test = [r for r in rows if r[2] == 'test']
        other = len(rows) - len(train) - len(test)
        if other:
            print('警告: %d 帧 split 异常（既非 train 也非 test），已忽略' % other)
        if not train:
            print('错误: 没有 split=train 的帧')
            return 1
        if not test:
            print('警告: 没有 split=test 的帧，test.txt 为空')

        if args.val_every > 1:
            val = [r for i, r in enumerate(train)
                   if (i + 1) % args.val_every == 0]
            train = [r for i, r in enumerate(train)
                     if (i + 1) % args.val_every != 0]

        if args.straight_max_ratio < 1.0:
            rng = random.Random(args.seed)
            train, dropped = cap_straight(train, args.straight_max_ratio, rng)
            if dropped:
                print('直道降采样: 训练集丢弃 %d 帧直道（seed=%d，测试集不动）'
                      % (dropped, args.seed))

    out_dir = args.out_dir or os.path.join(args.data_dir, 'lists')
    os.makedirs(out_dir, exist_ok=True)
    write_list(os.path.join(out_dir, 'train.txt'), train)
    if val:
        write_list(os.path.join(out_dir, 'val.txt'), val)
    write_list(os.path.join(out_dir, 'test.txt'), test)

    straight_all = sum(1 for r in rows if is_straight(r[1]))
    print('\n合计 %d 帧: train %d, val %d, test %d'
          % (len(train) + len(val) + len(test), len(train), len(val), len(test)))
    print('直道帧占比（合并原始数据）: %.1f%%（%d/%d）'
          % (100.0 * straight_all / len(rows), straight_all, len(rows)))
    print('\n角度直方图（全部帧，bin 宽 0.05）:')
    print(histogram(rows))
    return 0


if __name__ == '__main__':
    sys.exit(main())