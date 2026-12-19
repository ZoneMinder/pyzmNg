"""Tests for YoloOnnx._parse_native_e2e garbled-output detection.

Covers three scenarios:
  1. Near-zero confidences  → falls back to pre-NMS layer
  2. Identical confidences  → falls back to pre-NMS layer
  3. Valid e2e output       → returns detections directly

Also covers metadata loading when the optional ``onnx`` package is missing.
"""

from __future__ import annotations

import logging
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_yolo(*, pre_nms_layer: str | None = "pre_nms"):
    """Build a minimal YoloOnnx with the attrs _parse_native_e2e needs."""
    from pyzm.ml.backends.yolo_onnx import YoloOnnx
    from pyzm.models.config import ModelConfig

    config = ModelConfig(name="test_yolo", weights="test.onnx", disable_locks=True)
    obj = object.__new__(YoloOnnx)
    obj._config = config
    obj.net = MagicMock()
    obj.is_native_e2e = True
    obj.pre_nms_layer = pre_nms_layer
    obj._lb_scale = 1.0
    obj._lb_pad_w = 0
    obj._lb_pad_h = 0
    return obj


def _e2e_output(confs, *, n_cols=6):
    """Build a (N, 6) e2e output array with given confidence column."""
    n = len(confs)
    out = np.zeros((n, n_cols), dtype=np.float32)
    # x1, y1, x2, y2 — dummy boxes
    out[:, 0] = 10
    out[:, 1] = 10
    out[:, 2] = 50
    out[:, 3] = 50
    out[:, 4] = np.array(confs, dtype=np.float32)
    out[:, 5] = 0  # class_id
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseNativeE2E:
    """Unit tests for _parse_native_e2e garbled-output detection."""

    def test_near_zero_confs_falls_back(self):
        """All confidences < 0.01 → should fall back to pre-NMS layer."""
        yolo = _make_yolo()
        # 300 near-zero confidences (mimics garbled bird.jpg output)
        confs = np.random.uniform(0.0, 0.001, size=300).tolist()
        yolo.net.forward.return_value = _e2e_output(confs)

        fallback_result = ([0], [0.9755], [[10, 10, 40, 40]])

        blob = MagicMock()
        with patch.object(yolo, '_forward_and_parse', return_value=fallback_result) as mock_fwd:
            ids, scores, boxes = yolo._parse_native_e2e(blob, conf_threshold=0.3)

        mock_fwd.assert_called_once_with(blob, 0, 0, 0.3)
        assert yolo.is_native_e2e is False
        assert ids == [0]
        assert scores == [0.9755]

    def test_near_zero_confs_no_pre_nms(self):
        """Near-zero confs without pre_nms_layer → returns empty."""
        yolo = _make_yolo(pre_nms_layer=None)
        confs = np.random.uniform(0.0, 0.001, size=300).tolist()
        yolo.net.forward.return_value = _e2e_output(confs)

        ids, scores, boxes = yolo._parse_native_e2e(MagicMock(), conf_threshold=0.3)

        assert ids == []
        assert scores == []
        assert boxes == []

    def test_identical_confs_falls_back(self):
        """Many detections with identical confidence → falls back (existing check)."""
        yolo = _make_yolo()
        # 300 detections all with conf=0.1274 (garbled multiple.jpg pattern)
        confs = [0.1274] * 300
        yolo.net.forward.return_value = _e2e_output(confs)

        fallback_result = ([0, 1], [0.85, 0.72], [[10, 10, 40, 40], [60, 60, 90, 90]])

        blob = MagicMock()
        with patch.object(yolo, '_forward_and_parse', return_value=fallback_result) as mock_fwd:
            ids, scores, boxes = yolo._parse_native_e2e(blob, conf_threshold=0.3)

        mock_fwd.assert_called_once_with(blob, 0, 0, 0.3)
        assert yolo.is_native_e2e is False
        assert ids == [0, 1]

    def test_valid_output_returns_detections(self):
        """Valid e2e output with diverse confidences → returns detections directly."""
        yolo = _make_yolo()
        confs = [0.95, 0.87, 0.72, 0.55, 0.30]
        yolo.net.forward.return_value = _e2e_output(confs)

        ids, scores, boxes = yolo._parse_native_e2e(MagicMock(), conf_threshold=0.5)

        # Only confs >= 0.5 should remain: 0.95, 0.87, 0.72, 0.55
        assert len(ids) == 4
        assert scores == pytest.approx([0.95, 0.87, 0.72, 0.55], abs=1e-4)
        assert all(cid == 0 for cid in ids)

    def test_valid_output_no_fallback(self):
        """Valid output should NOT trigger fallback — _forward_and_parse not called."""
        yolo = _make_yolo()
        confs = [0.90, 0.80, 0.70]
        yolo.net.forward.return_value = _e2e_output(confs)

        with patch.object(yolo, '_forward_and_parse') as mock_fwd:
            yolo._parse_native_e2e(MagicMock(), conf_threshold=0.3)

        mock_fwd.assert_not_called()
        assert yolo.is_native_e2e is True


def _fake_yolo26_onnx(*, with_pre_nms: bool = True):
    """A stand-in ``onnx`` module whose load() returns a YOLO26-style graph."""
    from types import SimpleNamespace as NS

    nodes = [NS(op_type="Conv", name="/model.0/Conv")]
    if with_pre_nms:
        nodes += [NS(op_type="Transpose", name="/model.23/Transpose"),
                  NS(op_type="Split", name="/model.23/Split")]
    dims = [NS(dim_value=v) for v in (1, 300, 6)]
    model = NS(
        metadata_props=[NS(key="end2end", value="True"),
                        NS(key="names", value="{0: 'person', 1: 'car'}")],
        graph=NS(
            output=[NS(type=NS(tensor_type=NS(shape=NS(dim=dims))))],
            node=nodes,
        ),
    )
    return NS(load=lambda _path: model)


class TestNativeE2EByOpenCVVersion:
    """OpenCV 4.x runs YOLO26's built-in TopK tail wrong: junk confidences on
    every frame, and on some frames a crash ('axis is 300').  The pre-NMS layer
    is correct there, so 4.x must use it.  OpenCV 5 runs the tail correctly.
    Refs #95, ZoneMinder/zmeventnotificationNg#74
    """

    @staticmethod
    def _load(cv2_ver, **kw):
        yolo = TestMissingOnnxPackage._make()
        with patch.dict(sys.modules, {"onnx": _fake_yolo26_onnx(**kw)}), \
             patch("pyzm.ml.backends.yolo_onnx._cv2_version", return_value=cv2_ver):
            classes = yolo._load_onnx_metadata()
        assert classes == ["person", "car"]
        return yolo

    def test_opencv4_reads_pre_nms_layer(self):
        yolo = self._load((4, 13, 0))
        assert yolo.is_end2end is True
        assert yolo.is_native_e2e is False
        assert yolo.pre_nms_layer == "onnx_node!/model.23/Transpose"

    def test_opencv5_reads_native_output(self):
        yolo = self._load((5, 0, 0))
        assert yolo.is_native_e2e is True

    def test_opencv4_without_pre_nms_layer_keeps_native(self):
        """No pre-NMS layer to read → the native output is the only option."""
        yolo = self._load((4, 13, 0), with_pre_nms=False)
        assert yolo.is_native_e2e is True
        assert yolo.pre_nms_layer is None


class TestMissingOnnxPackage:
    """The optional ``onnx`` dependency is what reads labels/metadata."""

    @staticmethod
    def _make(labels=None):
        from pyzm.ml.backends.yolo_onnx import YoloOnnx
        from pyzm.models.config import ModelConfig

        obj = object.__new__(YoloOnnx)
        obj._config = ModelConfig(
            name="YOLO ONNX", weights="yolo11n.onnx", labels=labels, disable_locks=True
        )
        obj.is_end2end = False
        obj.is_native_e2e = False
        obj.pre_nms_layer = None
        return obj

    def test_import_error_is_reported_with_install_hint(self, caplog):
        """A missing onnx package must say so, and say how to fix it."""
        yolo = self._make()

        with patch.dict(sys.modules, {"onnx": None}):
            with caplog.at_level(logging.ERROR, logger="pyzm.ml"):
                assert yolo._load_onnx_metadata() is None

        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors, "missing onnx must be logged at ERROR, not swallowed at debug"
        assert "onnx" in errors[0]
        assert "pip install" in errors[0]

    def test_labels_file_still_works_without_onnx(self, tmp_path, caplog):
        """A configured labels file does not need onnx — must not raise."""
        labels = tmp_path / "labels.txt"
        labels.write_text("person\ncar\n")
        yolo = self._make(labels=str(labels))

        with patch.dict(sys.modules, {"onnx": None}):
            with caplog.at_level(logging.ERROR, logger="pyzm.ml"):
                yolo.populate_class_labels()

        assert yolo.classes == ["person", "car"]


# ---------------------------------------------------------------------------
# Input size from the model
# ---------------------------------------------------------------------------

def _fake_sized_onnx(input_shape, imgsz=None):
    """A stand-in ``onnx`` module whose model declares ``input_shape``."""
    from types import SimpleNamespace as NS

    meta = [NS(key="names", value="{0: 'dog', 1: 'person'}")]
    if imgsz is not None:
        meta.append(NS(key="imgsz", value=imgsz))
    dims = [NS(dim_value=v) for v in input_shape]
    model = NS(
        metadata_props=meta,
        graph=NS(
            input=[NS(type=NS(tensor_type=NS(shape=NS(dim=dims))))],
            output=[],
            node=[],
        ),
    )
    return NS(load=lambda _path: model)


class TestInputSizeFromModel:
    """A model exported at another size must run at that size, not at 640.

    It matters most for small objects, and an export with a fixed input
    cannot run at any other size at all. Refs #114
    """

    @staticmethod
    def _load(fake, **config):
        from pyzm.ml.backends.yolo_onnx import YoloOnnx
        from pyzm.models.config import ModelConfig

        yolo = YoloOnnx(ModelConfig(
            name="trained", weights="trained.onnx", disable_locks=True, **config,
        ))
        with patch.dict(sys.modules, {"onnx": fake}):
            assert yolo._load_onnx_metadata() == ["dog", "person"]
        return yolo

    def test_static_input_shape_sets_size(self):
        yolo = self._load(_fake_sized_onnx((1, 3, 576, 704)))
        assert (yolo.model_width, yolo.model_height) == (704, 576)

    def test_dynamic_input_uses_ultralytics_imgsz(self):
        yolo = self._load(_fake_sized_onnx((1, 3, 0, 0), imgsz="[576, 704]"))
        assert (yolo.model_width, yolo.model_height) == (704, 576)

    def test_no_size_in_model_keeps_default(self):
        yolo = self._load(_fake_sized_onnx((1, 3, 0, 0)))
        assert (yolo.model_width, yolo.model_height) == (640, 640)

    def test_explicit_size_wins_over_model(self):
        yolo = self._load(_fake_sized_onnx((1, 3, 960, 960)),
                          model_width=640, model_height=640)
        assert (yolo.model_width, yolo.model_height) == (640, 640)

    def test_gateway_discovered_model_uses_its_size(self, tmp_path):
        """pyzm.serve builds the ModelConfig from the files on disk, with no
        size; a real ONNX file exported at 704x576 must run at 704x576."""
        onnx = pytest.importorskip("onnx")
        from onnx import TensorProto, helper

        from pyzm.ml.backends.yolo_onnx import YoloOnnx
        from pyzm.ml.detector import _model_config_from_file

        graph = helper.make_graph(
            [helper.make_node("Identity", ["images"], ["output0"])],
            "tiny",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 576, 704])],
            [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 576, 704])],
        )
        model = helper.make_model(graph)
        helper.set_model_props(model, {"names": "{0: 'dog', 1: 'person'}"})
        weights = tmp_path / "trained.onnx"
        onnx.save(model, str(weights))

        yolo = YoloOnnx(_model_config_from_file(weights, tmp_path))
        yolo._config.disable_locks = True
        assert (yolo.model_width, yolo.model_height) == (640, 640)  # before load
        assert yolo._load_onnx_metadata() == ["dog", "person"]
        assert (yolo.model_width, yolo.model_height) == (704, 576)

    def test_explicit_size_off_fixed_shape_warns(self, caplog):
        """A fixed-input model cannot run at another size, so say so."""
        with caplog.at_level(logging.WARNING, logger="pyzm.ml"):
            self._load(_fake_sized_onnx((1, 3, 576, 704)), model_width=640)
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any("704x576" in w and "640x576" in w for w in warnings), warnings

    def test_explicit_size_on_dynamic_model_does_not_warn(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pyzm.ml"):
            self._load(_fake_sized_onnx((1, 3, 0, 0), imgsz="[576, 704]"),
                       model_width=640, model_height=640)
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]
