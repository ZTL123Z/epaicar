import json
import os

_POINT_KEYS = ('src_points', 'dst_points')


class PerspectiveConfig:
    def __init__(self, src_points, dst_points, out_size, lane_half_width, vanishing_y):
        self.src_points = [[float(v) for v in p] for p in src_points]
        self.dst_points = [[float(v) for v in p] for p in dst_points]
        self.out_size = [int(out_size[0]), int(out_size[1])]
        self.lane_half_width = float(lane_half_width)
        self.vanishing_y = float(vanishing_y)

    def to_dict(self):
        return {
            'src_points': [list(p) for p in self.src_points],
            'dst_points': [list(p) for p in self.dst_points],
            'out_size': list(self.out_size),
            'lane_half_width': self.lane_half_width,
            'vanishing_y': self.vanishing_y,
        }

    def save(self, path):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def default(cls):
        """缺少标定文件时的默认参数（与随包的 config/perspective.json 一致）。"""
        return cls(
            src_points=[[0.050816109733544106, 0.9990740740740741],
                        [0.2655356595251211, 0.05],
                        [0.7039552094199337, 0.05],
                        [0.9186747592115106, 0.9990740740740741]],
            dst_points=[[0.25, 1.0], [0.25, 0.0], [0.75, 0.0], [0.75, 1.0]],
            out_size=[160, 120], lane_half_width=37.0, vanishing_y=0.0)

    @classmethod
    def from_dict(cls, data):
        for key in _POINT_KEYS:
            if len(data.get(key, [])) != 4:
                raise ValueError('%s must have exactly 4 points' % key)
        return cls(
            src_points=data['src_points'],
            dst_points=data['dst_points'],
            out_size=data['out_size'],
            lane_half_width=data.get('lane_half_width', 37.0),
            vanishing_y=data.get('vanishing_y', 0.0),
        )

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))

_HSV_KEYS = ('yellow_lower', 'yellow_upper', 'red_lower1', 'red_upper1',
             'red_lower2', 'red_upper2')


class HsvConfig:
    """HSV 车道阈值（datasetsTool/hsv_s.py 标定，保存为 config/hsv.json）。"""

    def __init__(self, yellow_lower, yellow_upper, red_lower1, red_upper1,
                 red_lower2, red_upper2):
        values = (yellow_lower, yellow_upper, red_lower1, red_upper1,
                  red_lower2, red_upper2)
        for key, vals in zip(_HSV_KEYS, values):
            if len(vals) != 3:
                raise ValueError('%s must have exactly 3 values' % key)
        self.yellow_lower = [int(v) for v in yellow_lower]
        self.yellow_upper = [int(v) for v in yellow_upper]
        self.red_lower1 = [int(v) for v in red_lower1]
        self.red_upper1 = [int(v) for v in red_upper1]
        self.red_lower2 = [int(v) for v in red_lower2]
        self.red_upper2 = [int(v) for v in red_upper2]

    def to_dict(self):
        return {key: list(getattr(self, key)) for key in _HSV_KEYS}

    def save(self, path):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def default(cls):
        """默认阈值（与原 e2e_preprocess/mask.py 的固定值一致）。"""
        return cls(yellow_lower=[18, 50, 150], yellow_upper=[40, 255, 255],
                   red_lower1=[0, 80, 80], red_upper1=[15, 255, 255],
                   red_lower2=[165, 80, 80], red_upper2=[180, 255, 255])

    @classmethod
    def from_dict(cls, data):
        for key in _HSV_KEYS:
            vals = data.get(key)
            if not isinstance(vals, (list, tuple)) or len(vals) != 3:
                raise ValueError('%s must be a list of 3 values' % key)
        return cls(**{key: data[key] for key in _HSV_KEYS})

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))