# e2e_deepLearing 数据采集 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新建 `E:\epaicar\e2e_deepLearing` 的数据采集端：车上 ROS 节点以 10 Hz 保存透视彩色小图（160×120）与逐帧 `/cmd_vel` 标签到会话目录（`frames/` + `labels.csv`）。

**Architecture:** `e2e_dl/` 是纯 Python 包（config、geometry、labels、session、collector、keys），不 import rospy，PC 上用 `unittest` 可测；`data_collect.py` 是唯一的 ROS 壳：摄像头 → `LabelBuffer` → `Recorder` → `FrameWriter`。透视参数沿用 e2e 的 `config/perspective.json`。

**Tech Stack:** Python 3、OpenCV、numpy；车端 ROS 1 melodic（rospy、geometry_msgs/Twist；车端 `python3` 已有 rospy / cv2 4.5.5 / numpy 1.13.3）；测试用标准库 `unittest`（PC：`E:\epaicar\.venv\Scripts\python.exe`，Python 3.13 + cv2 5.1.0 + numpy 2.5.5，无 pytest）。

**Spec:** `docs/superpowers/specs/2026-12-16-data-collection.md`

## Global Constraints

- 项目根 `E:\epaicar\e2e_deepLearing`；车端放在 `/home/epaicar/talos_ws/src/e2e_deepLearing`（`data/` 不随代码同步）。
- 不改 `E:\epaicar\e2e` 与 `E:\epaicar\DeepLearning_Car_Demo-master`。
- `e2e_dl/*.py` 不得 import rospy；rospy / geometry_msgs 只允许出现在 `data_collect.py`。
- 只依赖 cv2、numpy 与标准库（车端另加 rospy、geometry_msgs）；不安装 pytest 等新包。
- 输出图尺寸＝`config/perspective.json` 的 `out_size`（160×120），JPEG；`labels.csv` 表头固定 `index,filename,t_frame,linear_x,angular_z,label_age`。
- 默认值：`cam=0`、`cmd_topic=/cmd_vel`、`rate=10.0`、`min_speed=0.05`、`max_label_age=0.15`、`cmd_timeout=3.0`。
- 路径一律相对脚本位置解析（`os.path.dirname(os.path.abspath(__file__))`），不依赖 cwd。
- 测试命令（在项目根）：`E:\epaicar\.venv\Scripts\python.exe -m unittest discover -s tests -v`；每次 commit 前必须全过。

## Review Focus

- 标签时刻晚于帧或超过 0.15 s 的 `/cmd_vel` 样本不得用于该帧（Task 2）。
- 直行帧（`angular_z == 0`、`linear_x >= 0.05`）必须保存，不能只存转弯帧（Task 3）。
- 静止帧（`|linear_x| < 0.05`）不得写图片也不得写 CSV 行（Task 3）。
- 同一秒内重复开始录制不得复用/覆盖已有会话目录（Task 3）。
- 未录制状态（第一次 Enter 之前、按 q 之后）`on_frame` 不得写盘（Task 4）。
- `/cmd_vel` 断流超过 3 s 只告警一次，不刷屏（Task 4）。

---

### Task 1: 项目骨架 + 透视配置与几何

**Files:**
- Create: `E:\epaicar\e2e_deepLearing\.gitignore`
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\__init__.py`（空）
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\config.py`
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\geometry.py`
- Create: `E:\epaicar\e2e_deepLearing\config\perspective.json`
- Create: `E:\epaicar\e2e_deepLearing\tests\__init__.py`（空）
- Create: `E:\epaicar\e2e_deepLearing\tests\test_geometry.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `PerspectiveConfig(src_points, dst_points, out_size, lane_half_width, vanishing_y)`；`PerspectiveConfig.load(path)`；`to_dict()`；`save(path)`；`from_dict(d)`（校验 `src_points`/`dst_points` 各 4 个点，否则 `ValueError('%s must have exactly 4 points' % key)`；忽略多余键，如旧 `hsv`）
  - `build_homography(cfg, frame_w, frame_h) -> np.ndarray`（3×3 float32）
  - `warp(frame_bgr, M, out_size=(160, 120)) -> np.ndarray`

- [ ] **Step 1: 建项目目录与 git**

```powershell
New-Item -ItemType Directory -Force -Path E:\epaicar\e2e_deepLearing\e2e_dl, E:\epaicar\e2e_deepLearing\tests, E:\epaicar\e2e_deepLearing\config | Out-Null
Set-Location E:\epaicar\e2e_deepLearing
git init
```

`.gitignore`：

```
__pycache__/
*.pyc
data/
```

- [ ] **Step 2: 写失败的测试 `tests/test_geometry.py`**

```python
import os
import tempfile
import unittest

import cv2
import numpy as np

from e2e_dl.config import PerspectiveConfig
from e2e_dl.geometry import build_homography, warp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(HERE, 'config', 'perspective.json')


class TestGeometry(unittest.TestCase):
    def test_homography_maps_calibration_corners_to_dst(self):
        cfg = PerspectiveConfig.load(CONFIG)
        M = build_homography(cfg, 1920, 1080)
        src = np.float32(cfg.src_points) * np.float32([1920, 1080])
        dst = np.float32(cfg.dst_points) * np.float32(cfg.out_size)
        got = cv2.perspectiveTransform(src.reshape(-1, 1, 2), M).reshape(-1, 2)
        self.assertTrue(np.allclose(got, dst, atol=1e-3))

    def test_warp_returns_out_size_bgr(self):
        cfg = PerspectiveConfig.load(CONFIG)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        out = warp(frame, build_homography(cfg, 1920, 1080), tuple(cfg.out_size))
        self.assertEqual(out.shape, (120, 160, 3))
        self.assertEqual(out.dtype, np.uint8)


class TestConfig(unittest.TestCase):
    def test_load_calibrated_file(self):
        cfg = PerspectiveConfig.load(CONFIG)
        self.assertEqual(cfg.out_size, [160, 120])
        self.assertEqual(len(cfg.src_points), 4)
        self.assertEqual(len(cfg.dst_points), 4)

    def test_save_load_round_trip(self):
        cfg = PerspectiveConfig.load(CONFIG)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'p.json')
            cfg.save(path)
            self.assertEqual(PerspectiveConfig.load(path).to_dict(), cfg.to_dict())
```

- [ ] **Step 3: 跑测试确认失败**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_geometry -v`
Expected: ERROR `ModuleNotFoundError: No module named 'e2e_dl'`

- [ ] **Step 4: 实现 `config/perspective.json`、空 `e2e_dl/__init__.py` / `tests/__init__.py`、`e2e_dl/config.py`、`e2e_dl/geometry.py`**

`config/perspective.json`（与 e2e 已标定值一致）：

```json
{
  "src_points": [
    [0.050816109733544106, 0.9990740740740741],
    [0.2655356595251211, 0.05],
    [0.7039552094199337, 0.05],
    [0.9186747592115106, 0.9990740740740741]
  ],
  "dst_points": [
    [0.25, 1.0],
    [0.25, 0.0],
    [0.75, 0.0],
    [0.75, 1.0]
  ],
  "out_size": [160, 120],
  "lane_half_width": 37.0,
  "vanishing_y": 0.0
}
```

`e2e_dl/config.py`：`PerspectiveConfig` 存 `src_points`（4×2 float）、`dst_points`（4×2 float）、`out_size`（`[w, h]` int）、`lane_half_width`（float）、`vanishing_y`（float）；`to_dict()` 只输出这 5 个键（`out_size` 为 list）；`load(path)` 用 `json.load(open(path, encoding='utf-8'))`；`save(path)` 建父目录后 `json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)`。

`e2e_dl/geometry.py`：

```python
def build_homography(cfg, frame_w, frame_h):
    src = np.float32(cfg.src_points) * np.float32([frame_w, frame_h])
    dst = np.float32(cfg.dst_points) * np.float32(cfg.out_size)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float32)


def warp(frame_bgr, M, out_size=(160, 120)):
    return cv2.warpPerspective(frame_bgr, M, (int(out_size[0]), int(out_size[1])),
                               flags=cv2.INTER_LINEAR)
```

- [ ] **Step 5: 跑测试确认通过**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_geometry -v`
Expected: 4 tests PASS

- [ ] **Step 6: commit**

```powershell
git add -A
git commit -m "feat: perspective config and geometry"
```

### Task 2: 标签时间戳缓冲 `LabelBuffer`

**Files:**
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\labels.py`
- Create: `E:\epaicar\e2e_deepLearing\tests\test_labels.py`

**Interfaces:**
- Consumes: 无
- Produces: `class LabelBuffer`：`push(t, linear_x, angular_z)`；`latest_before(t_frame, max_age=0.15) -> (linear_x, angular_z, age) | None`；`latest_time` 属性（最新样本的 `t`，空则 `None`）；`size` 属性。保留窗口 2.0 s。

- [ ] **Step 1: 写失败的测试 `tests/test_labels.py`**

```python
import unittest

from e2e_dl.labels import LabelBuffer


class TestLabelBuffer(unittest.TestCase):
    def test_empty_buffer_returns_none(self):
        self.assertIsNone(LabelBuffer().latest_before(1.0))

    def test_newest_sample_not_after_frame_wins(self):
        b = LabelBuffer()
        b.push(10.0, 0.2, 0.1)
        b.push(10.2, 0.2, 0.5)
        lin, ang, age = b.latest_before(10.25)
        self.assertEqual((lin, ang), (0.2, 0.5))
        self.assertAlmostEqual(age, 0.05)
        lin, ang, age = b.latest_before(10.1)
        self.assertEqual((lin, ang), (0.2, 0.1))
        self.assertAlmostEqual(age, 0.1)

    def test_stale_label_returns_none(self):
        b = LabelBuffer()
        b.push(10.0, 0.2, 0.1)
        self.assertIsNone(b.latest_before(10.16))
        self.assertIsNotNone(b.latest_before(10.15))

    def test_old_samples_pruned(self):
        b = LabelBuffer()
        b.push(0.0, 0.2, 0.0)
        b.push(5.0, 0.2, 0.0)
        self.assertEqual(b.size, 1)
        self.assertEqual(b.latest_time, 5.0)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_labels -v`
Expected: ERROR `ModuleNotFoundError: No module named 'e2e_dl.labels'`

- [ ] **Step 3: 实现 `e2e_dl/labels.py`**

`LabelBuffer` 内部按 `t` 递增保存 `(t, linear_x, angular_z)`（可用 `collections.deque`）；`push` 追加后弹出“最新 t − 最旧 t > 2.0”的旧样本；`latest_before` 从最新往回找第一个 `t <= t_frame` 的样本，`age = t_frame - t`，`age <= max_age` 时返回 `(linear_x, angular_z, round(age, 6))`，否则 `None`；`latest_time` 返回最新 `t`（空缓冲为 `None`）。

- [ ] **Step 4: 跑测试确认通过**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_labels -v`
Expected: 4 tests PASS

- [ ] **Step 5: commit**

```powershell
git add -A
git commit -m "feat: timestamp-matched label buffer"
```

### Task 3: 会话目录与落盘 `SessionStore` / `FrameWriter`

**Files:**
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\session.py`
- Create: `E:\epaicar\e2e_deepLearing\tests\test_session.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `SessionStore(root)`；`create() -> str`：在 `root` 下新建 `session_<YYYYMMDD_HHMMSS>`，若已存在则追加 `_2`、`_3`… 直到唯一，返回该目录的绝对路径。
  - `FrameWriter(session_dir, min_speed=0.05)`：建 `<session_dir>/frames/`，并打开 `<session_dir>/labels.csv`（utf-8，`newline=''`）写表头 `index,filename,t_frame,linear_x,angular_z,label_age`；`add(frame_bgr, t_frame, linear_x, angular_z, label_age) -> str | None`；`count` 属性；`close()`（幂等）。
  - `FrameWriter.session_dir` 属性等于 `session_dir`。

- [ ] **Step 1: 写失败的测试 `tests/test_session.py`**

```python
import csv
import os
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from e2e_dl.session import FrameWriter, SessionStore


def _frame():
    f = np.zeros((120, 160, 3), np.uint8)
    f[:, :, 1] = 180
    return f


class TestSessionStore(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_create_makes_unique_session_dirs(self):
        store = SessionStore(self.root)
        a = store.create()
        b = store.create()
        self.assertTrue(os.path.isdir(a) and os.path.isdir(b))
        self.assertTrue(os.path.basename(a).startswith('session_'))
        self.assertNotEqual(a, b)


class TestFrameWriter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.w = FrameWriter(self.dir)

    def _rows(self):
        self.w.close()
        with open(os.path.join(self.dir, 'labels.csv'), newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def test_add_writes_jpg_and_csv_row(self):
        p = self.w.add(_frame(), 100.5, 0.2, -0.3, 0.02)
        self.assertTrue(os.path.isfile(p))
        self.assertEqual(os.path.basename(p), '000000_-0.3000.jpg')
        img = cv2.imread(p)
        self.assertEqual(img.shape, (120, 160, 3))
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['filename'], '000000_-0.3000.jpg')
        self.assertEqual(rows[0]['t_frame'], '100.500')
        self.assertEqual(rows[0]['linear_x'], '0.2000')
        self.assertEqual(rows[0]['angular_z'], '-0.3000')
        self.assertEqual(rows[0]['label_age'], '0.020')

    def test_straight_frame_is_saved(self):
        self.assertIsNotNone(self.w.add(_frame(), 1.0, 0.2, 0.0, 0.0))

    def test_stationary_frame_is_skipped(self):
        self.assertIsNone(self.w.add(_frame(), 1.0, 0.01, 0.5, 0.0))
        self.assertEqual(self.w.count, 0)
        self.assertEqual(self._rows(), [])
        self.assertEqual(os.listdir(os.path.join(self.dir, 'frames')), [])

    def test_index_increments(self):
        p0 = self.w.add(_frame(), 1.0, 0.2, 0.1, 0.0)
        p1 = self.w.add(_frame(), 1.1, 0.2, 0.2, 0.0)
        self.assertTrue(os.path.basename(p0).startswith('000000_'))
        self.assertTrue(os.path.basename(p1).startswith('000001_'))
        self.assertEqual(self.w.count, 2)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_session -v`
Expected: ERROR `ModuleNotFoundError: No module named 'e2e_dl.session'`

- [ ] **Step 3: 实现 `e2e_dl/session.py`**

`FrameWriter.add`：`abs(linear_x) < min_speed` 直接返回 `None`（不建文件、不写行）；否则文件名 `'%06d_%.4f.jpg' % (index, angular_z)`，`cv2.imwrite(os.path.join(frames_dir, name), frame_bgr)` 失败返回 `None` 且不写行；成功则 CSV 行 `(index, name, '%.3f' % t_frame, '%.4f' % linear_x, '%.4f' % angular_z, '%.3f' % label_age)`，`index += 1`，返回图片路径。`SessionStore.create` 用 `time.strftime('%Y%m%d_%H%M%S')`，先 `os.makedirs(root, exist_ok=True)`，候选名存在则试 `_2`、`_3`…。

- [ ] **Step 4: 跑测试确认通过**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_session -v`
Expected: 5 tests PASS

- [ ] **Step 5: commit**

```powershell
git add -A
git commit -m "feat: session store and frame writer"
```

### Task 4: 录制核心 `Recorder` 与断流检测 `LinkWatch`

**Files:**
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\collector.py`
- Create: `E:\epaicar\e2e_deepLearing\tests\test_collector.py`

**Interfaces:**
- Consumes: `SessionStore.root`、`SessionStore.create()`（Task 3）；`FrameWriter(session_dir, min_speed)`、`.add(frame_bgr, t_frame, linear_x, angular_z, label_age)`、`.count`、`.close()`、`.session_dir`（Task 3）；`LabelBuffer.latest_before(t_frame, max_age)`、`.latest_time`（Task 2）；`PerspectiveConfig.load(path)`、`.out_size`、`.src_points`、`.dst_points`（Task 1）；`build_homography(cfg, frame_w, frame_h)`、`warp(frame_bgr, M, out_size)`（Task 1）
- Produces:
  - `class Recorder(store, cfg, min_speed=0.05, max_label_age=0.15)`：属性 `writer`（未录制为 `None`）、`recording`、`stale`；`warp(frame_bgr) -> np.ndarray`；`start() -> str`；`stop() -> None`；`on_frame(warped_bgr, t_frame, label_buffer) -> str | None`。
  - `class LinkWatch(timeout=3.0)`：`check(now, last_cmd_t) -> bool`。

- [ ] **Step 1: 写失败的测试 `tests/test_collector.py`**

```python
import os
import shutil
import tempfile
import unittest

import numpy as np

from e2e_dl.collector import LinkWatch, Recorder
from e2e_dl.config import PerspectiveConfig
from e2e_dl.labels import LabelBuffer
from e2e_dl.session import SessionStore

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(HERE, 'config', 'perspective.json')
FRAME = np.zeros((120, 160, 3), np.uint8)


class TestRecorder(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.rec = Recorder(SessionStore(self.root), PerspectiveConfig.load(CONFIG))
        self.buf = LabelBuffer()

    def test_not_recording_writes_nothing(self):
        self.buf.push(1.0, 0.2, 0.1)
        self.assertIsNone(self.rec.on_frame(FRAME, 1.05, self.buf))
        self.assertEqual(os.listdir(self.root), [])

    def test_start_saves_and_stop_closes(self):
        self.buf.push(1.0, 0.2, 0.1)
        session = self.rec.start()
        path = self.rec.on_frame(FRAME, 1.05, self.buf)
        self.assertTrue(os.path.isfile(path))
        self.assertTrue(os.path.isfile(os.path.join(session, 'labels.csv')))
        self.rec.stop()
        self.assertFalse(self.rec.recording)

    def test_stale_label_is_skipped(self):
        self.rec.start()
        self.buf.push(1.0, 0.2, 0.1)
        self.assertIsNone(self.rec.on_frame(FRAME, 1.3, self.buf))
        self.assertEqual(self.rec.stale, 1)
        self.assertEqual(self.rec.writer.count, 0)

    def test_restart_creates_new_session(self):
        self.rec.start()
        first = self.rec.writer.session_dir
        self.rec.stop()
        self.rec.start()
        self.assertNotEqual(first, self.rec.writer.session_dir)

    def test_warp_output_size(self):
        out = self.rec.warp(np.zeros((1080, 1920, 3), np.uint8))
        self.assertEqual(out.shape, (120, 160, 3))


class TestLinkWatch(unittest.TestCase):
    def test_warns_once_after_timeout(self):
        w = LinkWatch(timeout=3.0)
        self.assertFalse(w.check(100.0, None))
        self.assertFalse(w.check(103.0, None))
        self.assertTrue(w.check(103.1, None))
        self.assertFalse(w.check(104.0, None))

    def test_fresh_cmd_does_not_warn(self):
        w = LinkWatch(timeout=3.0)
        w.check(100.0, 100.0)
        self.assertFalse(w.check(102.0, 101.9))
```

- [ ] **Step 2: 跑测试确认失败**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_collector -v`
Expected: ERROR `ModuleNotFoundError: No module named 'e2e_dl.collector'`

- [ ] **Step 3: 实现 `e2e_dl/collector.py`**

`Recorder`：`__init__` 保存入参、`writer=None`、`stale=0`、`_M=None`；`recording` 返回 `self.writer is not None`；`warp` 按帧 `(h, w)` 缓存 `build_homography(cfg, w, h)`，再 `warp(frame_bgr, M, tuple(cfg.out_size))`；`start()` 设 `self.writer = FrameWriter(self.store.create(), self.min_speed)`、`self.stale = 0`，返回 `writer.session_dir`；`stop()` 关闭并置 `None`（幂等）；`on_frame(warped, t_frame, buf)`：未录制返回 `None`，`lab = buf.latest_before(t_frame, self.max_label_age)`，`lab is None` 时 `self.stale += 1` 返回 `None`，否则 `self.writer.add(warped, t_frame, lab[0], lab[1], lab[2])`。

`LinkWatch`：`__init__(timeout=3.0)` 存 `timeout`、`t0=None`、`_warned=False`；`check(now, last_cmd_t)`：`t0` 为空时设 `t0=now`；`ref = last_cmd_t if last_cmd_t is not None else t0`；未告警且 `now - ref > timeout` → 置 `_warned=True` 返回 `True`，否则 `False`。

- [ ] **Step 4: 跑测试确认通过**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_collector -v`
Expected: 7 tests PASS

- [ ] **Step 5: commit**

```powershell
git add -A
git commit -m "feat: recorder core and cmd link watch"
```

### Task 5: 终端按键 + ROS 采集节点 + README

**Files:**
- Create: `E:\epaicar\e2e_deepLearing\e2e_dl\keys.py`
- Create: `E:\epaicar\e2e_deepLearing\data_collect.py`
- Create: `E:\epaicar\e2e_deepLearing\tests\test_keys.py`
- Create: `E:\epaicar\e2e_deepLearing\README.md`

**Interfaces:**
- Consumes: Task 1–4 的 `PerspectiveConfig`、`LabelBuffer`、`SessionStore`、`Recorder`、`LinkWatch`
- Produces:
  - `e2e_dl/keys.py`：`ENTER_KEYS = ('\r', '\n')`、`QUIT_KEYS = ('x', 'X')`、`END_LAP_KEYS = ('q', 'Q')`；`class TerminalKeys(fd=None)`（`fd=None` 表示不读终端，所有方法 no-op；`active = fd is not None and termios is not None and os.isatty(fd)`）；`poll() -> list[str]`；`cooked()` 上下文管理器；`restore()`；`classify(chars) -> set[str]`（返回值 'enter' / 'quit' / 'end_lap' 的子集）
  - `data_collect.py`：`build_parser() -> argparse.ArgumentParser`；`class DataCollector`（`__init__(self, args)`、`on_cmd(msg)`、`run()`）；`main()`

- [ ] **Step 1: 写失败的测试 `tests/test_keys.py`**

```python
import unittest

from e2e_dl.keys import TerminalKeys, classify


class TestClassify(unittest.TestCase):
    def test_actions(self):
        self.assertEqual(classify(['\r']), {'enter'})
        self.assertEqual(classify(['q']), {'end_lap'})
        self.assertEqual(classify(['x']), {'quit'})
        self.assertEqual(classify(['\n', 'Q', 'x']), {'enter', 'end_lap', 'quit'})
        self.assertEqual(classify([]), set())


class TestTerminalKeysNoTty(unittest.TestCase):
    def test_inactive_is_noop(self):
        k = TerminalKeys(fd=None)
        self.assertEqual(k.poll(), [])
        with k.cooked():
            pass
        k.restore()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `E:\epaicar\.venv\Scripts\python.exe -m unittest tests.test_keys -v`
Expected: ERROR `ModuleNotFoundError: No module named 'e2e_dl.keys'`

- [ ] **Step 3: 实现 `e2e_dl/keys.py` 与 `data_collect.py`**

`e2e_dl/keys.py`：顶部 `try: import termios, tty` / `except ImportError: termios = tty = None`（Windows 上可 import）。`TerminalKeys(fd=None)`：`self.fd = fd`；`self.active = fd is not None and termios is not None and os.isatty(fd)`；`__init__` 后若 `active` 调 `tty.setcbreak(fd)`（模块级函数，保持 e2e 的写法）。`poll()`：非 active 返回 `[]`，否则 `select.select([fd], [], [], 0)` 后 `os.read(fd, 16).decode(errors='ignore')` 逐字符返回。`cooked()`：`@contextlib.contextmanager`，active 时保存 `termios.tcgetattr(fd)`、yield、`finally` 里 `tcsetattr(fd, TCSADRAIN, old)`。`classify(chars)`：返回由字符映射出的 action 集合。

`data_collect.py`（唯一 import rospy 的文件）：顶部 `import argparse, os, sys, time`、`import cv2`、`import rospy`、`from geometry_msgs.msg import Twist`；`HERE = os.path.dirname(os.path.abspath(__file__))`；`sys.path.insert(0, HERE)` 后 import `e2e_dl.*`。

- `build_parser()`：`--config` 默认 `os.path.join(HERE, 'config', 'perspective.json')`；`--cam` int 0；`--cmd-topic` 默认 `'/cmd_vel'`；`--out-dir` 默认 `os.path.join(HERE, 'data', 'raw')`；`--rate` float 10.0；`--min-speed` float 0.05；`--max-label-age` float 0.15；`--cmd-timeout` float 3.0；`--no-display` store_true。
- `DataCollector.__init__(self, args)`：`rospy.init_node('e2e_dl_data_collect', anonymous=True)`；`self.args = args`；`self.buf = LabelBuffer()`；`self.rec = Recorder(SessionStore(args.out_dir), PerspectiveConfig.load(args.config), args.min_speed, args.max_label_age)`；`self.watch = LinkWatch(args.cmd_timeout)`；`rospy.Subscriber(args.cmd_topic, Twist, self.on_cmd)`。
- `on_cmd(self, msg)`：`self.buf.push(time.time(), msg.linear.x, msg.angular.z)`。
- `run(self)`：`cap = cv2.VideoCapture(self.args.cam)`，`if not cap.isOpened(): rospy.logerr(...); return 1`；`fd = sys.stdin.fileno() if sys.stdin.isatty() else None`；`keys = TerminalKeys(fd)`；`rate = rospy.Rate(self.args.rate)`；循环 `while not rospy.is_shutdown():`：
  1. `ret, frame = cap.read()`；`if not ret: rate.sleep(); continue`
  2. `t_frame = time.time()`；`warped = self.rec.warp(frame)`
  3. `for action in classify(keys.poll()):`：`'enter'` 且 `not self.rec.recording` → `self.rec.start()` + `rospy.loginfo('开始录制: %s', session)`；`'end_lap'` 且 `self.rec.recording` → `self.rec.stop()` + `rospy.loginfo('结束录制: %d 帧（stale 跳过 %d）', count, stale)`（`count` 在 `stop()` 前从 `self.rec.writer.count` 取）；`'quit'` → `quit_flag = True`
  4. `if quit_flag: break`
  5. `if self.watch.check(t_frame, self.buf.latest_time): rospy.logwarn('超过 %.1f 秒没有收到 %s 消息，请检查 --cmd-topic', self.args.cmd_timeout, self.args.cmd_topic)`
  6. `self.rec.on_frame(warped, t_frame, self.buf)`
  7. 预览：非 `--no-display` 时 `cv2.imshow('color', cv2.resize(warped, (480, 360), interpolation=cv2.INTER_NEAREST))` 与 `cv2.waitKey(1)`
  8. `rate.sleep()`
  `finally`：`self.rec.stop()`、`cap.release()`、`keys.restore()`、`cv2.destroyAllWindows()`；返回 `0`。
- `main()`：`args = build_parser().parse_args(rospy.myargv()[1:])`；`return DataCollector(args).run()`；`if __name__ == '__main__': sys.exit(main())`。

- [ ] **Step 4: 语法与全量测试**

Run:
```powershell
Set-Location E:\epaicar\e2e_deepLearing
E:\epaicar\.venv\Scripts\python.exe -m py_compile e2e_dl\keys.py data_collect.py
E:\epaicar\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Expected: 全部 PASS（共 4+4+5+7+2 = 22 tests），`py_compile` 无输出

- [ ] **Step 5: 写 `README.md`**

```markdown
# e2e_deepLearing

e2e（ROS + 透视）与 DeepLearning_Car_Demo（逐帧标签数据纪律）结合的新项目。第一步：数据采集。

## 数据格式
<data/raw>/session_<YYYYMMDD_HHMMSS>/
  frames/<index>_<angular_z>.jpg   160×120 透视彩色小图
  labels.csv                       index,filename,t_frame,linear_x,angular_z,label_age

## 车上运行
1. 把本目录拷到车上 /home/epaicar/talos_ws/src/e2e_deepLearing
2. source /opt/ros/melodic/setup.bash
3. 按平时方式启动手柄节点，确认 /cmd_vel 有输出：rostopic echo -n 1 /cmd_vel
4. cd /home/epaicar/talos_ws/src/e2e_deepLearing
   python3 data_collect.py --cam 0 --config config/perspective.json --out-dir data/raw

按键：Enter 开始录制；q 结束本次录制；x 退出。
录制中每帧保存（含直行），标签取不晚于该帧、0.15 s 内最新的 /cmd_vel。
摄像头读帧失败、标签过期、|linear_x| < 0.05 的帧不保存。

## 测试（PC）
E:\epaicar\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- [ ] **Step 6: commit**

```powershell
git add -A
git commit -m "feat: data collection node and docs"
```

- [ ] **Step 7: 车端冒烟（有车时，人工）**

```bash
# 把工程拷到车（排除 data）
# 车上：
source /opt/ros/melodic/setup.bash
cd /home/epaicar/talos_ws/src/e2e_deepLearing
python3 data_collect.py --help
python3 data_collect.py --cam 0 --config config/perspective.json --out-dir data/raw
```
Expected: `--help` 打印全部参数；按 Enter 后开车，q 结束；检查 `ls data/raw/session_*/frames | wc -l` 与 `labels.csv` 行数（去表头）相等，且存在 `angular_z` 非零的行与 `angular_z == 0` 的直行行。
