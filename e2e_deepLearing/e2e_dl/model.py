# -*- coding: utf-8 -*-
"""AutoDriveNet（结构与 e2e / urban-traffic 完全一致，输入 3x120x160）。

需要 torch —— 只被 modelsTool/train.py、modelsTool/deploy.py 与 car_line.py 导入；
车上 python3 已带 torch。
"""

import torch.nn as nn


class AutoDriveNet(nn.Module):
    """端到端: 透视小图 -> 转向角速度 angular_z（回归，MSE）。"""

    def __init__(self):
        super(AutoDriveNet, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2), nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2), nn.ELU(),
            nn.Conv2d(36, 48, 5, stride=2), nn.ELU(),
            nn.Conv2d(48, 64, 3), nn.ELU(),
            nn.Conv2d(64, 64, 3), nn.ELU(),
            nn.Dropout(0.5))
        self.linear_layers = nn.Sequential(
            nn.Linear(64 * 8 * 13, 100), nn.ELU(),
            nn.Linear(100, 50), nn.ELU(),
            nn.Linear(50, 10),
            nn.Linear(10, 1))

    def forward(self, input):
        input = input.view(input.size(0), 3, 120, 160)
        output = self.conv_layers(input)
        output = output.view(output.size(0), -1)
        output = self.linear_layers(output)
        return output