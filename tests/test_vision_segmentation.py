import numpy as np

import config
from vision.segmentation import Segmenter


def _make_frame():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    frame[100:300, 250:400] = (200, 180, 160)
    return frame


def test_get_person_mask_shape_and_range():
    seg = Segmenter()
    mask = seg.get_person_mask(_make_frame())
    assert mask.shape == (360, 640)
    assert mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    seg.close()


def test_refine_mask_upscales_to_output_size():
    seg = Segmenter()
    raw = seg.get_person_mask(_make_frame())
    refined = seg.refine_mask(raw, (1280, 720))
    assert refined.shape == (720, 1280)
    assert refined.dtype == np.float32
    seg.close()


def test_throttled_inference_reuses_cached_mask_between_real_infers(monkeypatch):
    monkeypatch.setattr(config, "SEGMENTATION_INFER_EVERY_N_FRAMES", 3)
    seg = Segmenter()

    call_count = {"n": 0}
    real_get_mask = seg.get_person_mask

    def counting_get_person_mask(frame_bgr):
        call_count["n"] += 1
        return real_get_mask(frame_bgr)

    seg.get_person_mask = counting_get_person_mask

    frame = _make_frame()
    seg.get_person_mask_throttled(frame)  # frame 1: real infer (n=1)
    seg.get_person_mask_throttled(frame)  # frame 2: cached
    seg.get_person_mask_throttled(frame)  # frame 3: cached
    seg.get_person_mask_throttled(frame)  # frame 4: real infer again (n=2)

    assert call_count["n"] == 2, f"expected exactly 2 real inferences over 4 throttled calls at N=3, got {call_count['n']}"
    seg.close()


def test_throttled_inference_first_call_always_runs_real_inference():
    seg = Segmenter()
    mask = seg.get_person_mask_throttled(_make_frame())
    assert mask is not None
    assert mask.shape == (360, 640)
    seg.close()


def test_reset_temporal_state_clears_throttle_cache():
    seg = Segmenter()
    seg.get_person_mask_throttled(_make_frame())
    assert seg._cached_raw_mask is not None
    seg.reset_temporal_state()
    assert seg._cached_raw_mask is None
    assert seg.previous_mask is None
    seg.close()
