import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.webcam_pose_demo import PoseEngine


class FakeState:
    model_id = 'yolo26n-pose'
    source_type = 'video'
    fall_mode = 'rgb'
    temporal = None
    fusion = None
    fall_temporal = None
    fall_event_fusion = None
    last_t = None

    def __init__(self):
        self.updated = []

    def update(self, image, result, source_time, recover_infer=None, rgb_result=None):
        self.updated.append((source_time, result, rgb_result, image))
        self.last_t = source_time


class FakeRgb:
    def __init__(self, infer):
        self._infer = infer

    def infer(self, image):
        return self._infer(image)


def make_engine(pose_infer, rgb_infer, state):
    engine = PoseEngine.__new__(PoseEngine)
    engine.default_model = 'yolo26n-pose'
    engine.default_fall_mode = 'rgb'
    engine.device = 'cpu'
    engine.streams = {'stream-1234567890123456': (state, time.monotonic())}
    engine.pair_executor = ThreadPoolExecutor(max_workers=2)
    engine.infer = pose_infer
    engine.rgb_backend = FakeRgb(rgb_infer)
    engine.temporal_service = None
    engine.fusion_enabled = False
    engine.fall_temporal_enabled = False
    engine.fall_event_fusion_enabled = False
    return engine


def test_parallel_pair_joins_same_frame_before_ordered_state_update():
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    both_started = threading.Barrier(2)
    started = []

    def pose(image, model_id):
        started.append(('pose', image))
        both_started.wait(timeout=2)
        return {'persons': [], 'inference_ms': 11.0, 'width': 120, 'height': 80}

    def rgb(image):
        started.append(('rgb', image))
        both_started.wait(timeout=2)
        return {'detections': [], 'raw_candidates': {'persons': [], 'fallen': []},
                'model': {'id': 'fake'}, 'inference_ms': 13.0}

    state = FakeState()
    engine = make_engine(pose, rgb, state)
    try:
        first = engine.infer_live(frame, 'stream-1234567890123456', .1,
                                  source_type='video', fall_mode='rgb', inference_strategy='parallel')
        second = engine.infer_live(frame, 'stream-1234567890123456', .2,
                                   source_type='video', fall_mode='rgb', inference_strategy='parallel')
    finally:
        engine.pair_executor.shutdown(wait=True, cancel_futures=True)

    assert [name for name, _ in started] == ['pose', 'rgb', 'pose', 'rgb']
    assert all(image is frame for _, image in started)
    assert [row[0] for row in state.updated] == [.1, .2]
    assert all(row[2] is not None and row[3] is frame for row in state.updated)
    assert first['inference_pair']['strategy'] == second['inference_pair']['strategy'] == 'parallel'
    assert first['inference_pair']['same_source_frame'] is True


def test_serial_pair_keeps_pose_then_rgb_before_tracker_update():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    calls = []

    def pose(image, model_id):
        calls.append(('pose', image))
        return {'persons': [], 'inference_ms': 4.0, 'width': 40, 'height': 40}

    def rgb(image):
        calls.append(('rgb', image))
        return {'detections': [], 'raw_candidates': {'persons': [], 'fallen': []},
                'model': {'id': 'fake'}, 'inference_ms': 6.0}

    state = FakeState()
    engine = make_engine(pose, rgb, state)
    try:
        result = engine.infer_live(frame, 'stream-1234567890123456', .1,
                                   source_type='video', fall_mode='rgb', inference_strategy='serial')
    finally:
        engine.pair_executor.shutdown(wait=True, cancel_futures=True)

    assert [name for name, _ in calls] == ['pose', 'rgb']
    assert all(image is frame for _, image in calls)
    assert state.updated[0][2] is not None
    assert result['inference_pair']['strategy'] == 'serial'
