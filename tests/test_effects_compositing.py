import numpy as np

from effects.compositing import composite


def test_mask_one_yields_pure_background():
    H, W = 20, 20
    live = np.full((H, W, 3), 50, dtype=np.uint8)
    bg_f32 = np.full((H, W, 3), 200, dtype=np.float32)
    mask = np.ones((H, W), dtype=np.float32)
    out = composite(live, bg_f32, mask)
    assert np.allclose(out, 200)


def test_mask_zero_yields_pure_live_frame():
    H, W = 20, 20
    live = np.full((H, W, 3), 50, dtype=np.uint8)
    bg_f32 = np.full((H, W, 3), 200, dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.float32)
    out = composite(live, bg_f32, mask)
    assert np.allclose(out, 50)


def test_mask_half_yields_average():
    H, W = 20, 20
    live = np.full((H, W, 3), 50, dtype=np.uint8)
    bg_f32 = np.full((H, W, 3), 200, dtype=np.float32)
    mask = np.full((H, W), 0.5, dtype=np.float32)
    out = composite(live, bg_f32, mask)
    assert np.allclose(out, 125, atol=1)


def test_output_shape_and_dtype():
    H, W = 720, 1280
    live = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
    bg_f32 = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8).astype(np.float32)
    mask = np.random.rand(H, W).astype(np.float32)
    out = composite(live, bg_f32, mask)
    assert out.shape == (H, W, 3)
    assert out.dtype == np.uint8
