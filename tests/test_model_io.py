"""Tests for rk3588_common.model_io against legacy-final fixtures."""

import cases
import numpy as np
import pytest

from rk3588_common import model_io as io

EXPECTED = np.load(cases.EXPECTED)


def assert_close_detections(got, expected):
    """Check detections match within the exp tolerances of cases."""
    assert got.shape == expected.shape
    assert np.array_equal(got[:, 5], expected[:, 5])
    np.testing.assert_allclose(
        got[:, :4], expected[:, :4], rtol=0, atol=cases.BOX_ATOL
    )
    np.testing.assert_allclose(
        got[:, 4], expected[:, 4], rtol=0, atol=cases.SCORE_ATOL
    )


@pytest.mark.parametrize("i", range(len(cases.IMAGE_SHAPES)))
def test_preprocess(i):
    x, meta = io.preprocess(cases.images()[i])
    assert x.shape == (1, io.IMGSZ, io.IMGSZ, 3)
    assert x.dtype == np.uint8
    assert cases.digest(x) == str(EXPECTED[f"pre{i}_sha"])
    assert np.array_equal(
        np.array(meta, dtype=np.float64), EXPECTED[f"pre{i}_meta"]
    )


@pytest.mark.parametrize("m", range(len(cases.METAS)))
@pytest.mark.parametrize("c", range(len(cases.CONFS)))
def test_postprocess(m, c):
    meta, conf = cases.METAS[m], cases.CONFS[c]
    for norm in (False, True):
        got = io.postprocess(cases.synthetic_pred(norm), meta, norm, conf)
        assert np.array_equal(got, EXPECTED[f"syn_m{m}_c{c}_n{int(norm)}"])
    assert np.array_equal(
        io.postprocess(cases.threshold_pred(), meta, False, conf),
        EXPECTED[f"thr_m{m}_c{c}"],
    )
    for k, pred in enumerate(cases.dump_preds()):
        assert np.array_equal(
            io.postprocess_raw([pred], meta, True, conf_thres=conf),
            EXPECTED[f"dump{k}_m{m}_c{c}"],
        )
    for reg_max in (16, 1):
        outs = list(cases.split_outputs(reg_max))
        got = io.postprocess_raw(
            outs, meta, False, split=True, conf_thres=conf
        )
        assert_close_detections(got, EXPECTED[f"split{reg_max}_m{m}_c{c}"])


def test_fixtures_are_not_trivial():
    assert all(
        len(EXPECTED[f"dump{k}_m0_c0"]) > 0
        for k in range(len(cases.dump_preds()))
    )
    assert len(EXPECTED["thr_m0_c0"]) == 10
    assert len(EXPECTED["thr_m0_c1"]) == 300
    assert len(EXPECTED["syn_m0_c0_n0"]) > 1
    assert len(EXPECTED["nms"]) < len(cases.nms_inputs()[0])


@pytest.mark.parametrize("reg_max", [16, 1])
def test_decode_split(reg_max):
    got = io.decode_split(*cases.split_outputs(reg_max))
    expected = EXPECTED[f"dec{reg_max}"]
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    np.testing.assert_allclose(
        got[:, :4], expected[:, :4], rtol=0, atol=cases.BOX_ATOL
    )
    np.testing.assert_allclose(
        got[:, 4:], expected[:, 4:], rtol=0, atol=cases.SCORE_ATOL
    )


def test_anchors_and_strides():
    pts, st = io.anchors_and_strides()
    assert cases.digest(pts) + cases.digest(st) == str(EXPECTED["anchors_sha"])


def test_nms_xyxy():
    assert np.array_equal(
        io.nms_xyxy(*cases.nms_inputs(), io.IOU), EXPECTED["nms"]
    )


def test_list_images(tmp_path):
    for name in cases.LIST_FILES:
        (tmp_path / name).touch()
    assert [p.name for p in io.list_images(tmp_path)] == list(
        EXPECTED["list_images"]
    )


def test_constants():
    # The legacy fixture holds protocol v1. v2 makes the input size a
    # parameter, every other constant is unchanged.
    got = [io.IMGSZ, io.CONF, io.IOU, io.MAX_DET, io.MAX_NMS, io.MAX_WH]
    assert np.array_equal(np.array(got, dtype=str), EXPECTED["constants"][1:])
    assert str(EXPECTED["constants"][0]) == "v1"
    assert io.PROTOCOL_VERSION == "v2"
    assert sorted(io.IMAGE_SUFFIXES) == list(EXPECTED["suffixes"])


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"args": {"quantize": 8}}, True),
        ({"args": {"quantize": 8}, "split_head": True}, False),
        ({"args": {"quantize": 16}}, False),
        ({"args": {}}, False),
        ({}, False),
    ],
)
def test_boxes_normalized(metadata, expected):
    """Rule of legacy-final load_model and RknnDumpBackend."""
    assert io.boxes_normalized(metadata) is expected


def test_eval_conf():
    # legacy-final:ai/core/evaluator.py CONF and infer_dump.py EVAL_CONF
    assert io.EVAL_CONF == 0.001


@pytest.mark.parametrize("imgsz", [640, 960])
def test_preprocess_imgsz(imgsz):
    bgr = cases.images()[0]
    x, (_, _, _, w0, h0) = io.preprocess(bgr, imgsz)
    assert x.shape == (1, imgsz, imgsz, 3)
    assert (w0, h0) == (bgr.shape[1], bgr.shape[0])


def test_preprocess_default_is_640():
    bgr = cases.images()[0]
    assert np.array_equal(io.preprocess(bgr)[0], io.preprocess(bgr, 640)[0])


def test_postprocess_normalized_boxes_use_imgsz():
    # One box at the centre of the input, 0.25 x 0.5 of its size.
    pred = np.zeros((1, 6, 1), dtype=np.float32)
    pred[0, :4, 0] = [0.5, 0.5, 0.25, 0.5]
    pred[0, 4, 0] = 0.9
    for imgsz in (640, 960):
        det = io.postprocess(
            pred, (1.0, 0, 0, imgsz, imgsz), True, 0.25, imgsz
        )
        np.testing.assert_allclose(
            det[0, :4],
            np.array([0.375, 0.25, 0.625, 0.75]) * imgsz,
            atol=1e-3,
        )


def test_input_hw():
    assert io.input_hw(640) == (640, 640)
    assert io.input_hw((576, 1024)) == (576, 1024)


@pytest.mark.parametrize("shape", [(941, 1672), (1086, 1448), (640, 640)])
def test_preprocess_rect(shape):
    h0, w0 = shape
    bgr = np.random.default_rng(0).integers(
        0, 255, (h0, w0, 3), dtype=np.uint8
    )
    x, (gain, left, top, w0_, h0_) = io.preprocess(bgr, (576, 1024))
    assert x.shape == (1, 576, 1024, 3)
    assert (w0_, h0_) == (w0, h0)
    # the image sits inside the input; the rest is the 114 border
    inner_w, inner_h = round(w0 * gain), round(h0 * gain)
    assert inner_w <= 1024
    assert inner_h <= 576
    # fills one axis (Ultralytics rounds twice, so up to 2 px short)
    assert min(1024 - inner_w, 576 - inner_h) <= 2
    assert left >= 0
    assert top >= 0
    assert left + inner_w <= 1024
    assert top + inner_h <= 576


def test_preprocess_rect_box_round_trip():
    # A box in letterboxed input pixels maps back to the original box.
    bgr = np.zeros((941, 1672, 3), dtype=np.uint8)
    _, (gain, left, top, w0, h0) = io.preprocess(bgr, (576, 1024))
    pred = np.zeros((1, 6, 1), dtype=np.float32)
    box = np.array([200.0, 100.0, 400.0, 300.0])  # xyxy in the input
    pred[0, :4, 0] = [
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2,
        box[2] - box[0],
        box[3] - box[1],
    ]
    pred[0, 4, 0] = 0.9
    det = io.postprocess(
        pred, (gain, left, top, w0, h0), False, 0.25, (576, 1024)
    )
    np.testing.assert_allclose(
        det[0, :4],
        [
            (200 - left) / gain,
            (100 - top) / gain,
            (400 - left) / gain,
            (300 - top) / gain,
        ],
        atol=1e-3,
    )


def test_anchors_and_strides_rect():
    pts, st = io.anchors_and_strides((576, 1024))
    assert pts.shape == (72 * 128 + 36 * 64 + 18 * 32, 2)
    assert st.shape == (pts.shape[0],)
    # row-major like a (C, H, W) tensor: x runs fastest, then y
    assert pts[0].tolist() == [0.5, 0.5]
    assert pts[1].tolist() == [1.5, 0.5]
    assert pts[128].tolist() == [0.5, 1.5]
    assert pts[72 * 128 - 1].tolist() == [127.5, 71.5]
    assert pts[72 * 128].tolist() == [0.5, 0.5]  # next level starts
    assert set(st[: 72 * 128].tolist()) == {8.0}


def test_anchors_square_unchanged_by_tuple():
    a, sa = io.anchors_and_strides(640)
    b, sb = io.anchors_and_strides((640, 640))
    assert np.array_equal(a, b)
    assert np.array_equal(sa, sb)


def test_postprocess_normalized_boxes_rect():
    # Centre box, 0.25 of the width and 0.5 of the height of a
    # 576 x 1024 input.
    pred = np.zeros((1, 6, 1), dtype=np.float32)
    pred[0, :4, 0] = [0.5, 0.5, 0.25, 0.5]
    pred[0, 4, 0] = 0.9
    det = io.postprocess(pred, (1.0, 0, 0, 1024, 576), True, 0.25, (576, 1024))
    np.testing.assert_allclose(
        det[0, :4], [384.0, 144.0, 640.0, 432.0], atol=1e-3
    )
