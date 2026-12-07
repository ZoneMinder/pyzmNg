"""Tests for pyzm.ml.detector -- top-level Detector API."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pyzm.models.config import (
    DetectorConfig,
    FrameStrategy,
    MatchStrategy,
    ModelConfig,
    ModelFramework,
    ModelType,
    Processor,
    ZoneMatchStrategy,
)
from pyzm.models.detection import BBox, Detection, DetectionResult


# ===================================================================
# Helpers
# ===================================================================

def _det(label: str, conf: float = 0.9) -> Detection:
    return Detection(
        label=label,
        confidence=conf,
        bbox=BBox(x1=10, y1=10, x2=50, y2=50),
        model_name="test",
    )


def _make_pipeline_mock(detections: list[Detection] | None = None) -> MagicMock:
    """Create a mock ModelPipeline."""
    pipeline = MagicMock()
    result = DetectionResult(detections=detections or [])
    pipeline.run.return_value = result
    return pipeline


# ===================================================================
# TestDetectorInit
# ===================================================================

class TestDetectorInit:
    """Tests for Detector.__init__ with various argument types."""

    def test_init_with_model_name_strings(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"])
        assert len(det._config.models) == 1
        assert det._config.models[0].name == "yolov4"

    def test_init_with_multiple_model_names(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4", "myface"])
        assert len(det._config.models) == 2
        assert det._config.models[0].name == "yolov4"
        assert det._config.models[1].name == "myface"

    def test_init_with_model_config_objects(self):
        from pyzm.ml.detector import Detector

        mc = ModelConfig(
            name="custom-model",
            type=ModelType.OBJECT,
            framework=ModelFramework.OPENCV,
            weights="/path/to/weights",
        )
        det = Detector(models=[mc])
        assert len(det._config.models) == 1
        assert det._config.models[0] is mc

    def test_init_with_mixed_strings_and_configs(self):
        from pyzm.ml.detector import Detector

        mc = ModelConfig(name="custom", type=ModelType.FACE)
        det = Detector(models=["yolov4", mc])
        assert len(det._config.models) == 2
        assert det._config.models[0].name == "yolov4"
        assert det._config.models[1].name == "custom"

    def test_init_with_detector_config(self):
        from pyzm.ml.detector import Detector

        mc = ModelConfig(name="yolov7", framework=ModelFramework.OPENCV)
        config = DetectorConfig(
            models=[mc],
            match_strategy=MatchStrategy.MOST,
            frame_strategy=FrameStrategy.MOST,
        )
        det = Detector(config=config)
        assert det._config is config
        assert det._config.match_strategy == MatchStrategy.MOST

    def test_init_with_no_args_empty_base(self):
        from pyzm.ml.detector import Detector

        det = Detector(base_path="/nonexistent/path")
        assert det._config.models == []

    def test_init_unknown_model_creates_bare_config(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["nonexistent_model"])
        mc = det._config.models[0]
        assert mc.name == "nonexistent_model"
        assert mc.weights is None


# ===================================================================
# TestDetectorDetect
# ===================================================================

class TestDetectorDetect:
    """Tests for Detector.detect() method."""

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_single_image_mock(self, mock_pipeline_cls):
        """Test detect() with a single numpy array (mock).

        The detect() method does ``import numpy as np`` lazily and then
        ``isinstance(input, np.ndarray)``.  We mock numpy at the
        sys.modules level so the isinstance check works with our mock
        image.
        """
        pipeline = _make_pipeline_mock([_det("person"), _det("car")])
        mock_pipeline_cls.return_value = pipeline

        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"])

        # Create a proper mock numpy module with an ndarray class
        import types
        mock_np_module = types.ModuleType("numpy")
        mock_image = MagicMock()

        # Make isinstance(mock_image, mock_np_module.ndarray) return True
        class FakeNdarray:
            pass

        mock_np_module.ndarray = FakeNdarray  # type: ignore[attr-defined]
        mock_image.__class__ = FakeNdarray
        mock_image.shape = (100, 100, 3)

        with patch.dict("sys.modules", {"numpy": mock_np_module}):
            result = det.detect(mock_image)

        assert isinstance(result, DetectionResult)
        assert result.frame_id == "single"

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_multiple_frames_most_strategy(self, mock_pipeline_cls):
        """Test detect() with multiple frames and MOST frame strategy."""
        # Frame 1: 1 detection, Frame 2: 3 detections
        result1 = DetectionResult(detections=[_det("person")])
        result2 = DetectionResult(detections=[_det("person"), _det("car"), _det("dog")])

        pipeline = MagicMock()
        pipeline.run.side_effect = [result1, result2]
        mock_pipeline_cls.return_value = pipeline

        from pyzm.ml.detector import Detector

        config = DetectorConfig(
            models=[ModelConfig(name="test")],
            frame_strategy=FrameStrategy.MOST,
        )
        det = Detector(config=config)

        # Create mock frames
        mock_img1 = MagicMock()
        mock_img2 = MagicMock()
        frames = [(1, mock_img1), (2, mock_img2)]

        result = det.detect(frames)

        # Should pick frame 2 (3 detections > 1)
        assert len(result.detections) == 3
        assert result.frame_id == 2

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_string_path(self, mock_pipeline_cls):
        """Test detect() with a file path."""
        pipeline = _make_pipeline_mock([_det("person")])
        mock_pipeline_cls.return_value = pipeline

        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"])

        # Mock cv2.imread
        mock_cv2 = MagicMock()
        mock_image = MagicMock()
        mock_cv2.imread.return_value = mock_image

        with patch.dict("sys.modules", {"cv2": mock_cv2}):
            result = det.detect("/path/to/image.jpg")

        assert result.frame_id == "single"

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_string_path_not_found(self, mock_pipeline_cls):
        """Test detect() raises FileNotFoundError for bad path."""
        mock_pipeline_cls.return_value = MagicMock()

        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"])

        mock_cv2 = MagicMock()
        mock_cv2.imread.return_value = None  # cv2 returns None for bad files

        with patch.dict("sys.modules", {"cv2": mock_cv2}):
            with pytest.raises(FileNotFoundError):
                det.detect("/nonexistent/image.jpg")

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_multiple_frames_first_strategy(self, mock_pipeline_cls):
        """Test FIRST frame strategy: returns first matched frame."""
        result1 = DetectionResult(detections=[_det("person")])
        result2 = DetectionResult(detections=[_det("person"), _det("car")])

        pipeline = MagicMock()
        pipeline.run.side_effect = [result1, result2]
        mock_pipeline_cls.return_value = pipeline

        from pyzm.ml.detector import Detector

        config = DetectorConfig(
            models=[ModelConfig(name="test")],
            frame_strategy=FrameStrategy.FIRST,
        )
        det = Detector(config=config)

        frames = [(1, MagicMock()), (2, MagicMock())]
        result = det.detect(frames)

        # Should return first matched frame
        assert result.frame_id == 1
        assert len(result.detections) == 1


# ===================================================================
# TestModelDiscovery
# ===================================================================

class TestModelDiscovery:
    """Tests for base_path auto-discovery and name resolution."""

    def _make_darknet_dir(self, base, name, weights_name=None, cfg_name=None, labels_name="coco.names"):
        """Create a directory with Darknet-style model files."""
        d = base / name
        d.mkdir()
        (d / (weights_name or f"{name}.weights")).touch()
        if cfg_name is not False:
            (d / (cfg_name or f"{name}.cfg")).touch()
        (d / labels_name).touch()
        return d

    def _make_onnx_dir(self, base, dirname, *model_names):
        """Create a directory with ONNX model files."""
        d = base / dirname
        d.mkdir()
        for n in model_names:
            (d / f"{n}.onnx").touch()
        return d

    def test_discover_darknet_models(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        self._make_darknet_dir(tmp_path, "yolov4")
        models = _discover_models(tmp_path)

        assert len(models) == 1
        assert models[0].name == "yolov4"
        assert models[0].weights.endswith("yolov4.weights")
        assert models[0].config.endswith("yolov4.cfg")
        assert models[0].labels.endswith("coco.names")
        assert models[0].framework == ModelFramework.OPENCV

    def test_discover_onnx_models(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        self._make_onnx_dir(tmp_path, "ultralytics", "yolo26n", "yolo26s")
        models = _discover_models(tmp_path)

        assert len(models) == 2
        names = {m.name for m in models}
        assert names == {"yolo26n", "yolo26s"}
        for m in models:
            assert m.weights.endswith(".onnx")
            assert m.config is None
            assert m.labels is None

    def test_discover_tflite_models(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        d = tmp_path / "coral"
        d.mkdir()
        (d / "ssd_mobilenet.tflite").touch()
        (d / "coco_labels.txt").touch()

        models = _discover_models(d.parent)
        coral_models = [m for m in models if m.name == "ssd_mobilenet"]
        assert len(coral_models) == 1
        assert coral_models[0].framework == ModelFramework.CORAL
        assert coral_models[0].processor == Processor.TPU
        assert coral_models[0].labels.endswith("coco_labels.txt")

    def test_discover_mixed_dirs(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        self._make_darknet_dir(tmp_path, "yolov4")
        self._make_onnx_dir(tmp_path, "ultralytics", "yolo11n", "yolo26s")

        models = _discover_models(tmp_path)
        assert len(models) == 3
        names = {m.name for m in models}
        assert "yolov4" in names
        assert "yolo11n" in names
        assert "yolo26s" in names

    def test_discover_empty_dir(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        models = _discover_models(tmp_path)
        assert models == []

    def test_discover_nonexistent_dir(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        models = _discover_models(tmp_path / "nonexistent")
        assert models == []

    def test_resolve_by_directory_name(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_name

        self._make_darknet_dir(tmp_path, "yolov4")
        mc = _resolve_model_name("yolov4", tmp_path)

        assert mc.name == "yolov4"
        assert mc.weights.endswith("yolov4.weights")
        assert mc.config.endswith("yolov4.cfg")

    def test_resolve_by_file_stem(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_name

        self._make_onnx_dir(tmp_path, "ultralytics", "yolo26s", "yolo26n")
        mc = _resolve_model_name("yolo26s", tmp_path)

        assert mc.name == "yolo26s"
        assert mc.weights.endswith("yolo26s.onnx")

    def test_resolve_falls_back_to_bare_config(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_name

        mc = _resolve_model_name("unknown_model", tmp_path)
        assert mc.name == "unknown_model"
        assert mc.weights is None  # no files found
        assert mc.processor == Processor.CPU  # default

    def test_resolve_fallback_uses_provided_processor(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_name

        mc = _resolve_model_name("unknown_model", tmp_path, Processor.GPU)
        assert mc.name == "unknown_model"
        assert mc.processor == Processor.GPU

    def test_resolve_published_name_overrides_derived_name(self, tmp_path):
        """'<published name>=<spec>' loads spec but serves it under that name.

        A remote client asks for a model by the name in its own config; this is
        how a gateway answers to that name without renaming weight files.
        """
        from pyzm.ml.detector import _resolve_model_name

        self._make_onnx_dir(tmp_path, "ultralytics", "yolo11s")
        mc = _resolve_model_name("YOLOv11 ONNX=yolo11s", tmp_path)

        assert mc.name == "YOLOv11 ONNX"          # what clients ask for
        assert mc.weights.endswith("yolo11s.onnx")  # what actually loads

    def test_resolve_published_name_tolerates_spaces(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_name

        self._make_onnx_dir(tmp_path, "ultralytics", "yolo11s")
        mc = _resolve_model_name("  My Model = yolo11s ", tmp_path)

        assert mc.name == "My Model"
        assert mc.weights.endswith("yolo11s.onnx")

    def test_resolve_without_published_name_is_unchanged(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_name

        self._make_onnx_dir(tmp_path, "ultralytics", "yolo11s")
        assert _resolve_model_name("yolo11s", tmp_path).name == "yolo11s"

    def test_detector_init_with_base_path(self, tmp_path):
        from pyzm.ml.detector import Detector

        self._make_darknet_dir(tmp_path, "yolov4")
        det = Detector(models=["yolov4"], base_path=tmp_path)

        assert len(det._config.models) == 1
        assert det._config.models[0].weights.endswith("yolov4.weights")

    def test_detector_init_auto_discover(self, tmp_path):
        from pyzm.ml.detector import Detector

        self._make_darknet_dir(tmp_path, "yolov4")
        self._make_onnx_dir(tmp_path, "ultralytics", "yolo26s")

        det = Detector(base_path=tmp_path)
        assert len(det._config.models) == 2

    def test_detector_init_auto_discover_empty(self, tmp_path):
        from pyzm.ml.detector import Detector

        det = Detector(base_path=tmp_path)
        assert det._config.models == []

    def test_processor_string_gpu(self, tmp_path):
        from pyzm.ml.detector import Detector

        self._make_darknet_dir(tmp_path, "yolov4")
        det = Detector(models=["yolov4"], base_path=tmp_path, processor="gpu")

        assert det._config.models[0].processor == Processor.GPU

    def test_processor_enum_gpu(self, tmp_path):
        from pyzm.ml.detector import Detector

        self._make_darknet_dir(tmp_path, "yolov4")
        det = Detector(models=["yolov4"], base_path=tmp_path, processor=Processor.GPU)

        assert det._config.models[0].processor == Processor.GPU

    def test_processor_applies_to_auto_discover(self, tmp_path):
        from pyzm.ml.detector import Detector

        self._make_darknet_dir(tmp_path, "yolov4")
        self._make_onnx_dir(tmp_path, "ultralytics", "yolo26s")

        det = Detector(base_path=tmp_path, processor="gpu")
        for m in det._config.models:
            assert m.processor == Processor.GPU

    def test_processor_does_not_override_tflite(self, tmp_path):
        from pyzm.ml.detector import Detector

        d = tmp_path / "coral"
        d.mkdir()
        (d / "model.tflite").touch()
        (d / "labels.txt").touch()

        det = Detector(base_path=tmp_path, processor="gpu")
        tflite_models = [m for m in det._config.models if m.name == "model"]
        assert tflite_models[0].processor == Processor.TPU

    def test_processor_not_applied_to_model_config_objects(self, tmp_path):
        from pyzm.ml.detector import Detector

        mc = ModelConfig(name="custom", type=ModelType.OBJECT, processor=Processor.CPU)
        det = Detector(models=[mc], base_path=tmp_path, processor="gpu")

        assert det._config.models[0].processor == Processor.CPU


# ===================================================================
# TestDetectorFromDict
# ===================================================================

class TestDetectorFromDict:
    """Tests for Detector.from_dict() class method."""

    def test_from_dict(self):
        from pyzm.ml.detector import Detector

        ml_options = {
            "general": {
                "model_sequence": "object",
                "same_model_sequence_strategy": "first",
                "frame_strategy": "most_models",
            },
            "object": {
                "general": {"pattern": "(person|car)"},
                "sequence": [
                    {
                        "name": "YOLOv4",
                        "object_framework": "opencv",
                        "object_processor": "cpu",
                        "object_weights": "/models/yolov4.weights",
                        "object_config": "/models/yolov4.cfg",
                        "object_labels": "/models/coco.names",
                        "object_min_confidence": "0.3",
                    }
                ],
            },
        }

        det = Detector.from_dict(ml_options)
        assert len(det._config.models) == 1
        assert det._config.models[0].name == "YOLOv4"
        assert det._config.match_strategy == MatchStrategy.FIRST
        assert det._config.frame_strategy == FrameStrategy.MOST_MODELS

    def test_from_dict_multi_model(self):
        from pyzm.ml.detector import Detector

        ml_options = {
            "general": {
                "model_sequence": "object,face",
                "same_model_sequence_strategy": "first",
            },
            "object": {
                "general": {},
                "sequence": [
                    {"name": "YOLO", "object_framework": "opencv"},
                ],
            },
            "face": {
                "general": {"pre_existing_labels": ["person"]},
                "sequence": [
                    {"name": "dlib", "face_detection_framework": "dlib"},
                ],
            },
        }

        det = Detector.from_dict(ml_options)
        assert len(det._config.models) == 2
        assert det._config.models[0].type == ModelType.OBJECT
        assert det._config.models[1].type == ModelType.FACE


# ===================================================================
# TestIsBetter
# ===================================================================

class TestIsBetter:
    """Tests for the _is_better helper function."""

    def test_most_strategy(self):
        from pyzm.ml.detector import _is_better

        r1 = DetectionResult(detections=[_det("person"), _det("car")])
        r2 = DetectionResult(detections=[_det("person")])
        assert _is_better(r1, r2, FrameStrategy.MOST) is True
        assert _is_better(r2, r1, FrameStrategy.MOST) is False

    def test_most_unique_strategy(self):
        from pyzm.ml.detector import _is_better

        r1 = DetectionResult(detections=[_det("person"), _det("car")])
        r2 = DetectionResult(detections=[_det("person"), _det("person")])
        assert _is_better(r1, r2, FrameStrategy.MOST_UNIQUE) is True

    def test_most_models_strategy(self):
        from pyzm.ml.detector import _is_better

        d1 = Detection(label="person", confidence=0.9, bbox=BBox(0, 0, 10, 10), model_name="model_a")
        d2 = Detection(label="car", confidence=0.9, bbox=BBox(0, 0, 10, 10), model_name="model_b")
        d3 = Detection(label="person", confidence=0.9, bbox=BBox(0, 0, 10, 10), model_name="model_a")

        r1 = DetectionResult(detections=[d1, d2])  # 2 models
        r2 = DetectionResult(detections=[d3])       # 1 model
        assert _is_better(r1, r2, FrameStrategy.MOST_MODELS) is True

    def test_first_strategy(self):
        from pyzm.ml.detector import _is_better

        r1 = DetectionResult(detections=[_det("person")])
        r2 = DetectionResult(detections=[])
        assert _is_better(r1, r2, FrameStrategy.FIRST) is True
        assert _is_better(r2, r1, FrameStrategy.FIRST) is False

    # -- Confidence tiebreak tests (Ref: ZoneMinder/pyzm#36) --

    def test_most_strategy_confidence_tiebreak(self):
        """When detection counts are equal, higher total confidence wins."""
        from pyzm.ml.detector import _is_better

        r_high = DetectionResult(detections=[_det("person", 0.95), _det("car", 0.90)])
        r_low = DetectionResult(detections=[_det("person", 0.60), _det("car", 0.50)])
        assert _is_better(r_high, r_low, FrameStrategy.MOST) is True
        assert _is_better(r_low, r_high, FrameStrategy.MOST) is False

    def test_most_unique_confidence_tiebreak(self):
        """When unique label counts are equal, higher total confidence wins."""
        from pyzm.ml.detector import _is_better

        r_high = DetectionResult(detections=[_det("person", 0.95), _det("car", 0.90)])
        r_low = DetectionResult(detections=[_det("person", 0.60), _det("car", 0.50)])
        assert _is_better(r_high, r_low, FrameStrategy.MOST_UNIQUE) is True
        assert _is_better(r_low, r_high, FrameStrategy.MOST_UNIQUE) is False

    def test_most_models_confidence_tiebreak(self):
        """When model count and detection count are equal, confidence breaks tie."""
        from pyzm.ml.detector import _is_better

        d1a = Detection(label="person", confidence=0.95, bbox=BBox(0, 0, 10, 10), model_name="m1")
        d1b = Detection(label="car", confidence=0.90, bbox=BBox(0, 0, 10, 10), model_name="m2")
        d2a = Detection(label="person", confidence=0.50, bbox=BBox(0, 0, 10, 10), model_name="m1")
        d2b = Detection(label="car", confidence=0.40, bbox=BBox(0, 0, 10, 10), model_name="m2")

        r_high = DetectionResult(detections=[d1a, d1b])
        r_low = DetectionResult(detections=[d2a, d2b])
        assert _is_better(r_high, r_low, FrameStrategy.MOST_MODELS) is True
        assert _is_better(r_low, r_high, FrameStrategy.MOST_MODELS) is False

    def test_most_strategy_equal_confidence_no_change(self):
        """When everything is equal, candidate does not beat current."""
        from pyzm.ml.detector import _is_better

        r1 = DetectionResult(detections=[_det("person", 0.90)])
        r2 = DetectionResult(detections=[_det("person", 0.90)])
        assert _is_better(r1, r2, FrameStrategy.MOST) is False

    # -- FIRST_NEW strategy tests (Ref: ZoneMinder/pyzm#35) --

    def test_first_new_strategy(self):
        """FIRST_NEW behaves like FIRST in _is_better (pipeline handles past-detection)."""
        from pyzm.ml.detector import _is_better

        r1 = DetectionResult(detections=[_det("person")])
        r2 = DetectionResult(detections=[])
        assert _is_better(r1, r2, FrameStrategy.FIRST_NEW) is True
        assert _is_better(r2, r1, FrameStrategy.FIRST_NEW) is False


# ===================================================================
# TestDetectorRemoteMode
# ===================================================================

class TestDetectorRemoteMode:
    """Tests for Detector gateway / remote mode."""

    def test_init_with_gateway(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"], gateway="http://gpu:5000")
        assert det._gateway == "http://gpu:5000"
        assert det._gateway_timeout == 60

    def test_init_gateway_trailing_slash_stripped(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"], gateway="http://gpu:5000/")
        assert det._gateway == "http://gpu:5000"

    def test_init_gateway_none_by_default(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"])
        assert det._gateway is None

    def test_from_dict_picks_up_ml_gateway(self):
        from pyzm.ml.detector import Detector

        ml_options = {
            "general": {
                "model_sequence": "object",
                "same_model_sequence_strategy": "first",
                "ml_gateway": "http://gpu:5000",
                "ml_user": "admin",
                "ml_password": "secret",
                "ml_timeout": "30",
            },
            "object": {
                "general": {},
                "sequence": [{"name": "yolov4", "object_framework": "opencv"}],
            },
        }
        det = Detector.from_dict(ml_options)
        assert det._gateway == "http://gpu:5000"
        assert det._gateway_username == "admin"
        assert det._gateway_password == "secret"
        assert det._gateway_timeout == 30

    def test_from_dict_no_gateway(self):
        from pyzm.ml.detector import Detector

        ml_options = {
            "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
            "object": {
                "general": {},
                "sequence": [{"name": "yolov4", "object_framework": "opencv"}],
            },
        }
        det = Detector.from_dict(ml_options)
        assert det._gateway is None


    def test_init_gateway_mode_default(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"], gateway="http://gpu:5000")
        assert det._gateway_mode == "url"

    def test_init_gateway_mode_image(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"], gateway="http://gpu:5000", gateway_mode="image")
        assert det._gateway_mode == "image"

    def test_from_dict_picks_up_ml_gateway_mode(self):
        from pyzm.ml.detector import Detector

        ml_options = {
            "general": {
                "model_sequence": "object",
                "same_model_sequence_strategy": "first",
                "ml_gateway": "http://gpu:5000",
                "ml_gateway_mode": "url",
            },
            "object": {
                "general": {},
                "sequence": [{"name": "yolov4", "object_framework": "opencv"}],
            },
        }
        det = Detector.from_dict(ml_options)
        assert det._gateway_mode == "url"

    def test_from_dict_gateway_mode_defaults_to_url(self):
        from pyzm.ml.detector import Detector

        ml_options = {
            "general": {
                "model_sequence": "object",
                "same_model_sequence_strategy": "first",
                "ml_gateway": "http://gpu:5000",
            },
            "object": {
                "general": {},
                "sequence": [{"name": "yolov4", "object_framework": "opencv"}],
            },
        }
        det = Detector.from_dict(ml_options)
        assert det._gateway_mode == "url"



# ===================================================================
# TestSessionLocking (Ref: ZoneMinder/pyzm#43)
# ===================================================================

class TestSessionLocking:
    """Tests for session-level locking in _detect_multi_frame."""

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_session_lock_acquired_and_released(self, mock_pipeline_cls):
        """Exclusive backends get locked before frames and released after."""
        from pyzm.ml.detector import Detector

        # Create mock backend that needs exclusive lock
        mock_backend = MagicMock()
        mock_backend.needs_exclusive_lock = True

        # Setup pipeline with the locked backend
        pipeline = MagicMock()
        pipeline._backends = [(MagicMock(), mock_backend)]
        result = DetectionResult(detections=[_det("person")])
        pipeline.run.return_value = result
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="coral_model")],
            frame_strategy=FrameStrategy.MOST,
        )
        det = Detector(config=config)

        frames = [(1, MagicMock()), (2, MagicMock())]
        det.detect(frames)

        mock_backend.acquire_lock.assert_called_once()
        mock_backend.release_lock.assert_called_once()

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_session_lock_released_on_exception(self, mock_pipeline_cls):
        """Lock is released even if detection raises an exception."""
        from pyzm.ml.detector import Detector

        mock_backend = MagicMock()
        mock_backend.needs_exclusive_lock = True

        pipeline = MagicMock()
        pipeline._backends = [(MagicMock(), mock_backend)]
        pipeline.run.side_effect = RuntimeError("GPU error")
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="coral_model")],
            frame_strategy=FrameStrategy.MOST,
        )
        det = Detector(config=config)

        frames = [(1, MagicMock())]
        # Should not raise — error is caught per-frame
        det.detect(frames)

        mock_backend.acquire_lock.assert_called_once()
        mock_backend.release_lock.assert_called_once()

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_non_exclusive_backend_not_locked(self, mock_pipeline_cls):
        """Backends without needs_exclusive_lock are not locked."""
        from pyzm.ml.detector import Detector

        mock_backend = MagicMock()
        mock_backend.needs_exclusive_lock = False

        pipeline = MagicMock()
        pipeline._backends = [(MagicMock(), mock_backend)]
        result = DetectionResult(detections=[_det("person")])
        pipeline.run.return_value = result
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="yolo")],
            frame_strategy=FrameStrategy.MOST,
        )
        det = Detector(config=config)

        frames = [(1, MagicMock())]
        det.detect(frames)

        mock_backend.acquire_lock.assert_not_called()
        mock_backend.release_lock.assert_not_called()

    @pytest.mark.parametrize("module, cls_name", [
        ("pyzm.ml.backends.coral", "CoralBackend"),
        ("pyzm.ml.backends.yolo", "YoloBase"),
        ("pyzm.ml.backends.face_dlib", "FaceDlibBackend"),
        ("pyzm.ml.backends.face_tpu", "FaceTpuBackend"),
    ])
    def test_lock_methods_resolve_to_portalocker(self, module, cls_name):
        """MLBackend's no-op lock methods must not shadow PortalockerMixin (#97)."""
        import importlib
        from pyzm.ml.backends.base import PortalockerMixin

        cls = getattr(importlib.import_module(module), cls_name)
        assert cls.acquire_lock is PortalockerMixin.acquire_lock
        assert cls.release_lock is PortalockerMixin.release_lock

    def test_detect_event_loads_exclusive_backend_under_lock(self):
        """detect_event takes the session lock before the backend loads (#97)."""
        import numpy as np

        from pyzm.ml.detector import Detector

        events: list[str] = []

        class FakeTpu:
            name = "fake_tpu"
            needs_exclusive_lock = True
            _model = None

            def acquire_lock(self):
                events.append("lock")

            def release_lock(self):
                events.append("unlock")

            def load(self):
                events.append("load")
                self._model = object()

            def detect(self, image):
                if self._model is None:
                    self.load()
                events.append("detect")
                return []

        det = Detector(config=DetectorConfig(models=[ModelConfig(name="coral_model")]))
        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = (
            [(1, np.zeros((10, 10, 3), dtype=np.uint8))], {"original": (10, 10)},
        )
        with patch("pyzm.ml.pipeline._create_backend", return_value=FakeTpu()):
            det.detect_event(mock_zm, 123)

        assert events == ["lock", "load", "detect", "unlock"]


# ===================================================================
# TestFirstNewMultiFrame (Ref: ZoneMinder/pyzm#35)
# ===================================================================

class TestFirstNewMultiFrame:
    """Tests for FIRST_NEW frame strategy in multi-frame detection."""

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_first_new_short_circuits_on_match(self, mock_pipeline_cls):
        """FIRST_NEW returns as soon as a frame has detections."""
        from pyzm.ml.detector import Detector

        result1 = DetectionResult(detections=[_det("person")])
        result2 = DetectionResult(detections=[_det("person"), _det("car")])

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.side_effect = [result1, result2]
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="test")],
            frame_strategy=FrameStrategy.FIRST_NEW,
        )
        det = Detector(config=config)

        frames = [(1, MagicMock()), (2, MagicMock())]
        result = det.detect(frames)

        # Should short-circuit on frame 1
        assert result.frame_id == 1
        assert len(result.detections) == 1
        # Pipeline.run should only be called once (short-circuit)
        assert pipeline.run.call_count == 1

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_first_new_skips_empty_frames(self, mock_pipeline_cls):
        """FIRST_NEW skips frames with no detections."""
        from pyzm.ml.detector import Detector

        result1 = DetectionResult(detections=[])
        result2 = DetectionResult(detections=[_det("dog")])

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.side_effect = [result1, result2]
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="test")],
            frame_strategy=FrameStrategy.FIRST_NEW,
        )
        det = Detector(config=config)

        frames = [(1, MagicMock()), (2, MagicMock())]
        result = det.detect(frames)

        assert result.frame_id == 2
        assert result.detections[0].label == "dog"


# ===================================================================
# TestExtractEventAudio
# ===================================================================

class TestExtractEventAudio:
    """Tests for Detector._extract_event_audio() static method.

    The method uses get_zm_db() from pyzm.zm.db for direct DB access
    (not zm_client.db) and zm_client.event(eid).path() for file paths.
    """

    @staticmethod
    def _make_mock_db(row=None, raise_on_execute=False):
        """Create a mock DB connection with cursor."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        if raise_on_execute:
            mock_cursor.execute.side_effect = RuntimeError("DB error")
        else:
            mock_cursor.fetchone.return_value = row
        return mock_conn

    def test_returns_none_when_no_db(self):
        """zm_client._get_db() returning None means no audio extraction."""
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = None
        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None
        assert week == -1
        assert lat == -1.0
        assert lon == -1.0

    def test_queries_through_pymysql_connection(self, fake_pymysql):
        """The event lookup runs on a PyMySQL connection (#85)."""
        from pyzm.ml.detector import Detector

        conn = fake_pymysql.connect.return_value
        conn.cursor_obj.fetchone.return_value = None
        mock_zm = MagicMock()
        mock_zm._get_db.return_value = conn

        Detector._extract_event_audio(mock_zm, 123)

        assert conn.cursor_classes == [fake_pymysql.cursors.DictCursor]
        assert conn.cursor_obj.execute.call_args.args[1] == (123,)

    def test_returns_none_when_db_query_fails(self):
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(raise_on_execute=True)

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None

    def test_returns_none_when_no_default_video(self):
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(
            row={"DefaultVideo": None, "StartDateTime": None, "Latitude": None, "Longitude": None},
        )

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None

    def test_returns_none_when_get_db_raises(self):
        """_get_db() raising an exception is handled gracefully."""
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.side_effect = ImportError("no mysql")

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None

    @patch("os.path.isfile", return_value=False)
    def test_returns_none_when_video_file_missing(self, mock_isfile):
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-06-15 10:00:00",
            "Latitude": None,
            "Longitude": None,
        })
        mock_zm.event.return_value.path.return_value = "/events/123"

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None

    @patch("subprocess.run")
    @patch("os.path.isfile", return_value=True)
    def test_returns_none_when_no_audio_stream(self, mock_isfile, mock_run):
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-06-15 10:00:00",
            "Latitude": None,
            "Longitude": None,
        })
        mock_zm.event.return_value.path.return_value = "/events/123"

        # ffprobe returns no audio
        mock_run.return_value = MagicMock(stdout="", stderr="")

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None

    @patch("os.close")
    @patch("tempfile.mkstemp", return_value=(5, "/tmp/zm_birdnet_test.wav"))
    @patch("subprocess.run")
    @patch("os.path.isfile", return_value=True)
    def test_successful_extraction(self, mock_isfile, mock_run, mock_mkstemp, mock_close):
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-06-15 10:00:00",
            "Latitude": 43.65,
            "Longitude": -79.38,
        })
        mock_zm.event.return_value.path.return_value = "/events/123"

        # ffprobe finds audio
        probe_result = MagicMock(stdout="audio\n", stderr="")
        # ffmpeg succeeds
        ffmpeg_result = MagicMock()
        mock_run.side_effect = [probe_result, ffmpeg_result]

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)

        assert wav == "/tmp/zm_birdnet_test.wav"
        assert lat == 43.65
        assert lon == -79.38
        # June 15 = day 166, week = (166 // 7) + 1 = 24
        assert week == 24

    @patch("os.close")
    @patch("tempfile.mkstemp", return_value=(5, "/tmp/zm_birdnet_test.wav"))
    @patch("subprocess.run")
    @patch("os.path.isfile", return_value=True)
    def test_week_computed_correctly_for_january(self, mock_isfile, mock_run, mock_mkstemp, mock_close):
        """January 1 should give week 1."""
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-01-01 12:00:00",
            "Latitude": None,
            "Longitude": None,
        })
        mock_zm.event.return_value.path.return_value = "/events/1"

        probe_result = MagicMock(stdout="audio\n")
        ffmpeg_result = MagicMock()
        mock_run.side_effect = [probe_result, ffmpeg_result]

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 1)
        assert week == 1

    @patch("os.close")
    @patch("tempfile.mkstemp", return_value=(5, "/tmp/zm_birdnet_test.wav"))
    @patch("subprocess.run")
    @patch("os.path.isfile", return_value=True)
    def test_week_clamped_to_48(self, mock_isfile, mock_run, mock_mkstemp, mock_close):
        """Late December should clamp to week 48."""
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-12-31 12:00:00",
            "Latitude": None,
            "Longitude": None,
        })
        mock_zm.event.return_value.path.return_value = "/events/1"

        probe_result = MagicMock(stdout="audio\n")
        ffmpeg_result = MagicMock()
        mock_run.side_effect = [probe_result, ffmpeg_result]

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 1)
        assert week <= 48

    @patch("os.unlink")
    @patch("os.close")
    @patch("tempfile.mkstemp", return_value=(5, "/tmp/zm_birdnet_test.wav"))
    @patch("subprocess.run")
    @patch("os.path.isfile", return_value=True)
    def test_cleans_up_wav_on_ffmpeg_failure(self, mock_isfile, mock_run, mock_mkstemp, mock_close, mock_unlink):
        """Temp WAV file is cleaned up when ffmpeg fails."""
        from pyzm.ml.detector import Detector
        import subprocess

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-06-15 10:00:00",
            "Latitude": None,
            "Longitude": None,
        })
        mock_zm.event.return_value.path.return_value = "/events/123"

        # ffprobe finds audio
        probe_result = MagicMock(stdout="audio\n")
        # ffmpeg fails
        mock_run.side_effect = [
            probe_result,
            subprocess.CalledProcessError(1, "ffmpeg"),
        ]

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert wav is None
        mock_unlink.assert_called_once_with("/tmp/zm_birdnet_test.wav")

    @patch("os.close")
    @patch("tempfile.mkstemp", return_value=(5, "/tmp/zm_birdnet_test.wav"))
    @patch("subprocess.run")
    @patch("os.path.isfile", return_value=True)
    def test_monitor_latlon_defaults_to_negative(self, mock_isfile, mock_run, mock_mkstemp, mock_close):
        """Missing Latitude/Longitude default to -1.0."""
        from pyzm.ml.detector import Detector

        mock_zm = MagicMock()
        mock_zm._get_db.return_value = self._make_mock_db(row={
            "DefaultVideo": "video.mp4",
            "StartDateTime": "2025-06-15 10:00:00",
            "Latitude": None,
            "Longitude": None,
        })
        mock_zm.event.return_value.path.return_value = "/events/123"

        probe_result = MagicMock(stdout="audio\n")
        ffmpeg_result = MagicMock()
        mock_run.side_effect = [probe_result, ffmpeg_result]

        wav, week, lat, lon = Detector._extract_event_audio(mock_zm, 123)
        assert lat == -1.0
        assert lon == -1.0


# ===================================================================
# TestDetectEventAudioIntegration
# ===================================================================

class TestDetectEventAudioIntegration:
    """Tests for audio extraction wiring in detect_event()."""

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_event_sets_audio_context_when_audio_model_present(self, mock_pipeline_cls):
        """detect_event calls set_audio_context when audio models are in config."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult(detections=[_det("person")])
        mock_pipeline_cls.return_value = pipeline

        # Config with audio model
        config = DetectorConfig(
            models=[
                ModelConfig(name="YOLO", type=ModelType.OBJECT),
                ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET),
            ],
        )
        det = Detector(config=config)

        # Mock zm_client
        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = ([(1, MagicMock())], {"original": (480, 640)})

        with patch.object(Detector, "_extract_event_audio", return_value=("/tmp/audio.wav", 24, 43.0, -79.0)) as mock_extract:
            result = det.detect_event(mock_zm, 123)

        mock_extract.assert_called_once_with(mock_zm, 123)
        pipeline.set_audio_context.assert_called_once_with("/tmp/audio.wav", 24, 43.0, -79.0)

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_event_skips_audio_when_no_audio_model(self, mock_pipeline_cls):
        """detect_event does not extract audio when no audio model in config."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult(detections=[_det("person")])
        mock_pipeline_cls.return_value = pipeline

        # Config without audio model
        config = DetectorConfig(
            models=[ModelConfig(name="YOLO", type=ModelType.OBJECT)],
        )
        det = Detector(config=config)

        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = ([(1, MagicMock())], {"original": (480, 640)})

        with patch.object(Detector, "_extract_event_audio") as mock_extract:
            det.detect_event(mock_zm, 123)

        mock_extract.assert_not_called()
        pipeline.set_audio_context.assert_not_called()

    @patch("os.unlink")
    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_event_cleans_up_wav_after_detection(self, mock_pipeline_cls, mock_unlink):
        """Temp WAV file is deleted after detection completes."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult(detections=[_det("person")])
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[
                ModelConfig(name="YOLO", type=ModelType.OBJECT),
                ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET),
            ],
        )
        det = Detector(config=config)

        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = ([(1, MagicMock())], {"original": (480, 640)})

        with patch.object(Detector, "_extract_event_audio", return_value=("/tmp/audio.wav", 24, 43.0, -79.0)):
            det.detect_event(mock_zm, 123)

        mock_unlink.assert_called_once_with("/tmp/audio.wav")

    @patch("os.unlink")
    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_event_cleans_up_wav_even_on_error(self, mock_pipeline_cls, mock_unlink):
        """Temp WAV file is deleted even when detection raises."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.side_effect = RuntimeError("boom")
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[
                ModelConfig(name="YOLO", type=ModelType.OBJECT),
                ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET),
            ],
        )
        det = Detector(config=config)

        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = ([(1, MagicMock())], {"original": (480, 640)})

        with patch.object(Detector, "_extract_event_audio", return_value=("/tmp/audio.wav", 24, 43.0, -79.0)):
            # The error in pipeline.run is caught per-frame in _detect_multi_frame,
            # so detect_event should not raise.
            det.detect_event(mock_zm, 123)

        mock_unlink.assert_called_once_with("/tmp/audio.wav")

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_event_no_cleanup_when_no_wav(self, mock_pipeline_cls):
        """No cleanup attempted when audio extraction returns None."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult()
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[
                ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET),
            ],
        )
        det = Detector(config=config)

        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = ([(1, MagicMock())], {"original": (480, 640)})

        with patch.object(Detector, "_extract_event_audio", return_value=(None, -1, -1.0, -1.0)):
            with patch("os.unlink") as mock_unlink:
                det.detect_event(mock_zm, 123)

        mock_unlink.assert_not_called()

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_event_disabled_audio_model_not_triggering_extraction(self, mock_pipeline_cls):
        """Disabled audio models do not trigger audio extraction."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult()
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[
                ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET, enabled=False),
            ],
        )
        det = Detector(config=config)

        mock_zm = MagicMock()
        mock_zm.event.return_value.extract_frames.return_value = ([(1, MagicMock())], {"original": (480, 640)})

        with patch.object(Detector, "_extract_event_audio") as mock_extract:
            det.detect_event(mock_zm, 123)

        mock_extract.assert_not_called()


class TestDetectAudio:
    """Tests for Detector.detect_audio() convenience method."""

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_audio_sets_context_and_runs(self, mock_pipeline_cls):
        """detect_audio sets audio context on pipeline and runs with dummy image."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult(
            detections=[Detection(
                label="Robin", confidence=0.85,
                bbox=BBox(0, 0, 1, 1),
                model_name="BirdNET", detection_type="audio",
            )]
        )
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET)],
        )
        det = Detector(config=config)

        result = det.detect_audio("/tmp/birds.wav", event_week=20, lat=43.0, lon=-79.0)

        pipeline.set_audio_context.assert_called_once_with("/tmp/birds.wav", 20, 43.0, -79.0)
        pipeline.run.assert_called_once()
        assert result.frame_id == "audio"
        assert result.labels == ["Robin"]

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_audio_defaults(self, mock_pipeline_cls):
        """detect_audio passes defaults when optional args omitted."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult()
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET)],
        )
        det = Detector(config=config)

        det.detect_audio("/tmp/birds.wav")

        pipeline.set_audio_context.assert_called_once_with("/tmp/birds.wav", -1, -1.0, -1.0)

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_detect_audio_empty_when_no_species(self, mock_pipeline_cls):
        """detect_audio returns empty result when no species detected."""
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.return_value = DetectionResult()
        mock_pipeline_cls.return_value = pipeline

        config = DetectorConfig(
            models=[ModelConfig(name="BirdNET", type=ModelType.AUDIO, framework=ModelFramework.BIRDNET)],
        )
        det = Detector(config=config)

        result = det.detect_audio("/tmp/silence.wav")

        assert result.matched is False
        assert result.labels == []
        assert result.frame_id == "audio"


# ===================================================================
# TestApplyFilters
# ===================================================================

class TestApplyFilters:
    """Tests for Detector._apply_filters()."""

    def test_pattern_filter_applied(self):
        from pyzm.ml.detector import Detector
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern="^person$")
        det._pipeline = None
        dets = [
            Detection(label="person", confidence=0.9, bbox=BBox(0, 0, 100, 100), model_name="test"),
            Detection(label="car", confidence=0.8, bbox=BBox(0, 0, 100, 100), model_name="test"),
        ]
        filtered, errors = det._apply_filters(dets, zones=None, image_shape=(480, 640))
        assert [d.label for d in filtered] == ["person"]

    def test_zone_filter_applied(self):
        from pyzm.ml.detector import Detector
        from pyzm.models.zm import Zone
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern=".*")
        det._pipeline = None
        zones = [Zone(name="z", points=[(0, 0), (50, 0), (50, 50), (0, 50)], pattern="person")]
        dets = [
            Detection(label="person", confidence=0.9, bbox=BBox(10, 10, 40, 40), model_name="test"),
            Detection(label="car", confidence=0.8, bbox=BBox(10, 10, 40, 40), model_name="test"),
        ]
        filtered, errors = det._apply_filters(dets, zones=zones, image_shape=(480, 640))
        labels = [d.label for d in filtered]
        assert "car" not in labels

    def test_size_filter_applied(self):
        from pyzm.ml.detector import Detector
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern=".*", max_detection_size="1%")
        det._pipeline = None
        # Detection covering most of the image
        dets = [Detection(label="person", confidence=0.9, bbox=BBox(0, 0, 600, 400), model_name="test")]
        filtered, errors = det._apply_filters(dets, zones=None, image_shape=(480, 640))
        assert len(filtered) == 0

    def test_no_filters_passes_all(self):
        from pyzm.ml.detector import Detector
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern=".*")
        det._pipeline = None
        dets = [
            Detection(label="person", confidence=0.9, bbox=BBox(0, 0, 100, 100), model_name="test"),
            Detection(label="car", confidence=0.8, bbox=BBox(0, 0, 100, 100), model_name="test"),
        ]
        filtered, errors = det._apply_filters(dets, zones=None, image_shape=(480, 640))
        assert len(filtered) == 2

    def test_zone_rescaled_with_original_shape(self):
        """Zone polygons should be rescaled when original_shape differs from image_shape."""
        from pyzm.ml.detector import Detector
        from pyzm.models.zm import Zone
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern=".*")
        det._pipeline = None
        # Zone covers a small region in 800x480 (original) coordinates
        # After 0.5x resize to 400x240, detection bbox at (10,10)-(90,90) in resized space
        # Zone must be rescaled to (50,100)-(200,200) in resized space to contain bbox
        zones = [Zone(name="z", points=[(0, 0), (200, 0), (200, 200), (0, 200)])]
        dets = [
            Detection(label="person", confidence=0.9, bbox=BBox(10, 10, 90, 90), model_name="test"),
        ]
        # With original_shape: zones get rescaled from 800x480 to 400x240
        filtered, errors = det._apply_filters(
            dets, zones=zones, image_shape=(240, 400), original_shape=(480, 800),
        )
        assert len(filtered) == 1
        assert filtered[0].label == "person"

    def test_zone_not_rescaled_without_original_shape(self):
        """Without original_shape, zone polygons pass through unchanged."""
        from pyzm.ml.detector import Detector
        from pyzm.models.zm import Zone
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern=".*")
        det._pipeline = None
        zones = [Zone(name="z", points=[(0, 0), (50, 0), (50, 50), (0, 50)])]
        dets = [
            Detection(label="person", confidence=0.9, bbox=BBox(10, 10, 40, 40), model_name="test"),
        ]
        filtered, errors = det._apply_filters(dets, zones=zones, image_shape=(480, 640))
        assert len(filtered) == 1

    def test_zone_mismatch_without_rescaling(self):
        """Without original_shape, large original-coord zones won't match small-image detections."""
        from pyzm.ml.detector import Detector
        from pyzm.models.zm import Zone
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(pattern=".*")
        det._pipeline = None
        # Zone is in original coords (600-800 range), but image is only 400 wide
        # Detection at (10,10)-(90,90) in resized space won't intersect
        zones = [Zone(name="z", points=[(600, 300), (800, 300), (800, 480), (600, 480)])]
        dets = [
            Detection(label="person", confidence=0.9, bbox=BBox(10, 10, 90, 90), model_name="test"),
        ]
        # Without original_shape: zone coords stay in 800x480 space, won't intersect detection
        filtered, errors = det._apply_filters(dets, zones=zones, image_shape=(240, 400))
        assert len(filtered) == 0

        # With original_shape: zone rescaled to (300,150)-(400,240), still won't intersect (10,10)-(90,90)
        filtered2, _ = det._apply_filters(
            dets, zones=zones, image_shape=(240, 400), original_shape=(480, 800),
        )
        assert len(filtered2) == 0




# ===================================================================
# Remote inference (dumb gateway): routing + wire behavior
# ===================================================================

class TestRemoteInference:
    """Client-side remote inference: build gateway client, route remote-capable
    backends to it, cloud/audio backends stay local, and infer() hits /infer."""

    def test_gateway_client_built(self):
        from pyzm.ml.detector import Detector
        from pyzm.ml.remote import GatewayClient

        det = Detector(models=["yolov4"], gateway="http://gpu:5000")
        assert isinstance(det._gw_client, GatewayClient)
        assert det._gw_client.url == "http://gpu:5000"

    def test_no_gateway_no_client(self):
        from pyzm.ml.detector import Detector

        det = Detector(models=["yolov4"])
        assert det._gw_client is None

    def test_remote_capable_routed_cloud_stays_local(self):
        """object (compute) -> RemoteInferenceBackend; alpr cloud -> stays local."""
        from pyzm.models.config import DetectorConfig
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.ml.remote import GatewayClient, RemoteInferenceBackend

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object,alpr", "same_model_sequence_strategy": "first"},
            "object": {"general": {}, "sequence": [{"name": "yolov4", "object_framework": "opencv"}]},
            "alpr": {"general": {}, "sequence": [{"name": "prcloud", "alpr_service": "plate_recognizer"}]},
        })
        pipe = ModelPipeline(cfg, gateway_client=GatewayClient("http://gpu:5000"))
        pipe.prepare()
        by_type = {mc.type.value: b for mc, b in pipe._backends}
        assert isinstance(by_type["object"], RemoteInferenceBackend)
        assert not isinstance(by_type["alpr"], RemoteInferenceBackend)

    def test_local_pipeline_never_remote(self):
        from pyzm.models.config import DetectorConfig
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.ml.remote import RemoteInferenceBackend

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
            "object": {"general": {}, "sequence": [{"name": "yolov4", "object_framework": "opencv"}]},
        })
        pipe = ModelPipeline(cfg, gateway_client=None)
        pipe.prepare()
        assert not any(isinstance(b, RemoteInferenceBackend) for _, b in pipe._backends)

    @patch("requests.post")
    def test_infer_posts_to_infer_endpoint(self, mock_post):
        import numpy as np
        from pyzm.ml.remote import GatewayClient

        resp = MagicMock()
        resp.json.return_value = {
            "detections": [
                {"label": "person", "confidence": 0.9, "box": [1, 2, 3, 4],
                 "type": "object", "model_name": "m"}
            ],
            "error": None,
        }
        resp.raise_for_status = MagicMock()
        mock_post.return_value = resp

        gw = GatewayClient("http://gpu:5000")
        dets = gw.infer(np.zeros((10, 10, 3), dtype=np.uint8), "object", "m")

        assert mock_post.call_args[0][0] == "http://gpu:5000/infer"
        assert mock_post.call_args[1]["data"] == {"type": "object", "name": "m"}
        assert len(dets) == 1
        assert dets[0].label == "person"
        assert dets[0].bbox.as_list() == [1, 2, 3, 4]

    @patch("requests.post")
    def test_infer_raises_on_gateway_error(self, mock_post):
        import numpy as np
        from pyzm.ml.remote import GatewayClient

        resp = MagicMock()
        resp.json.return_value = {"detections": [], "error": "no model"}
        resp.raise_for_status = MagicMock()
        mock_post.return_value = resp

        gw = GatewayClient("http://gpu:5000")
        with pytest.raises(RuntimeError):
            gw.infer(np.zeros((10, 10, 3), dtype=np.uint8), "face", "")

    def test_gateway_unreachable_propagates_for_fallback(self):
        """A transport failure must raise GatewayUnreachable (so the caller can
        fall back to local), not be swallowed as 'no detections'."""
        import numpy as np
        from pyzm.models.config import DetectorConfig
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.ml.remote import GatewayClient, GatewayUnreachable

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
            "object": {"general": {}, "sequence": [{"name": "yolov4", "object_framework": "opencv"}]},
        })
        # 127.0.0.1:1 -> connection refused
        pipe = ModelPipeline(cfg, gateway_client=GatewayClient("http://127.0.0.1:1", timeout=2))
        pipe.load()
        with pytest.raises(GatewayUnreachable):
            pipe.run(np.zeros((10, 10, 3), dtype=np.uint8))

    @patch("requests.post")
    def test_infer_url_mode_sends_ref_not_image(self, mock_post):
        import numpy as np
        from pyzm.ml.remote import GatewayClient

        resp = MagicMock()
        resp.json.return_value = {"detections": [], "error": None}
        resp.raise_for_status = MagicMock()
        mock_post.return_value = resp

        gw = GatewayClient("http://gpu:5000")
        gw.current_frame = {"url": "http://zm/img?eid=1&fid=snapshot", "zm_auth": "t", "verify_ssl": True}
        gw.infer(np.zeros((2, 2, 3), dtype=np.uint8), "object", "m")

        kwargs = mock_post.call_args.kwargs
        assert kwargs["files"] is None                       # no pixels uploaded
        assert kwargs["data"]["url"] == "http://zm/img?eid=1&fid=snapshot"
        assert kwargs["data"]["zm_auth"] == "t"

    def test_detect_event_url_mode_no_local_download(self):
        from pyzm.ml.detector import Detector
        from pyzm.ml.remote import GatewayClient
        from pyzm.models.config import DetectorConfig, StreamConfig

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
            "object": {"general": {}, "sequence": [{"name": "o", "object_framework": "opencv"}]},
        })
        det = Detector(config=cfg, gateway="http://gpu:5000", gateway_mode="url")

        zm = MagicMock()
        zm.api.portal_url = "http://zm"
        zm.api.auth.get_auth_string.return_value = "token=x"
        zm.api.config.verify_ssl = True
        ev = MagicMock(); ev.monitor_id = 5
        zm.event.return_value = ev
        mon = MagicMock(); mon.height = 100; mon.width = 200
        zm.monitor.return_value = mon

        seen = []
        def fake_infer(self, image, t, n, min_confidence=None):
            seen.append((t, self.current_frame["url"]))
            return []
        with patch.object(GatewayClient, "infer", fake_infer):
            det.detect_event(zm, 42, stream_config=StreamConfig(frame_set=["snapshot", "alarm"]))

        ev.extract_frames.assert_not_called()                # never downloaded frames
        assert seen[0][0] == "object"
        assert "eid=42" in seen[0][1] and "fid=snapshot" in seen[0][1]
        assert "fid=alarm" in seen[1][1]

    def test_url_mode_declines_when_resize_configured(self):
        """A configured resize forces image mode, so local and remote agree.

        In URL mode the gateway fetches frames straight from ZM at full size --
        it never sees stream_sequence.resize. Staying in URL mode would infer on
        full-resolution pixels remotely and resized pixels locally.
        """
        from pyzm.ml.detector import Detector
        from pyzm.ml.remote import GatewayClient
        from pyzm.models.config import DetectorConfig, StreamConfig

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
            "object": {"general": {}, "sequence": [{"name": "o", "object_framework": "opencv"}]},
        })
        det = Detector(config=cfg, gateway="http://gpu:5000", gateway_mode="url")

        zm = MagicMock()
        zm.api.portal_url = "http://zm"
        ev = MagicMock(); ev.monitor_id = 5
        ev.extract_frames.return_value = ([], {})
        zm.event.return_value = ev

        with patch.object(GatewayClient, "infer", lambda *a, **k: []):
            det.detect_event(zm, 42, stream_config=StreamConfig(resize=800))

        # Frames were downloaded locally (image mode) instead of URL mode.
        ev.extract_frames.assert_called_once()

    def test_gateway_missing_model_warns_and_skips(self, caplog):
        """Gateway lacking a model -> one WARNING, that model skipped, others run."""
        import logging
        import numpy as np
        from pyzm.models.config import DetectorConfig
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.ml.remote import GatewayClient, GatewayModelError
        from pyzm.models.detection import BBox, Detection

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object,face", "same_model_sequence_strategy": "union",
                        "pattern": ".*"},
            "object": {"general": {"pattern": ".*"}, "sequence": [{"name": "o", "object_framework": "opencv"}]},
            "face": {"general": {"pattern": ".*"}, "sequence": [{"name": "f", "face_detection_framework": "dlib"}]},
        })

        def infer(self, image, t, n, min_confidence=None):
            if t == "face":
                raise GatewayModelError("no model loaded for type=face name='f'")
            return [Detection("person", 0.9, BBox(1, 1, 5, 5), "o", "object")]

        with patch.object(GatewayClient, "infer", infer):
            pipe = ModelPipeline(cfg, gateway_client=GatewayClient("http://gpu:5000"))
            pipe.load()
            with caplog.at_level(logging.WARNING, logger="pyzm.ml"):
                res = pipe.run(np.zeros((10, 10, 3), dtype=np.uint8))

        assert res.labels == ["person"]                       # object survived
        assert any("Gateway cannot run" in r.message for r in caplog.records)  # clear warning
        assert not any(r.levelname == "ERROR" for r in caplog.records)         # not a traceback

    @staticmethod
    def _url_mode_detector_and_zm():
        from pyzm.ml.detector import Detector
        from pyzm.models.config import DetectorConfig

        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
            "object": {"general": {}, "sequence": [{"name": "o", "object_framework": "opencv"}]},
        })
        det = Detector(config=cfg, gateway="http://gpu:5000", gateway_mode="url")
        zm = MagicMock()
        zm.api.portal_url = "http://zm"
        zm.api.auth.get_auth_string.return_value = "token=x"
        zm.api.config.verify_ssl = True
        zm.event.return_value = MagicMock(monitor_id=5)
        zm.monitor.return_value = MagicMock(height=100, width=200)
        return det, zm

    @staticmethod
    def _gateway_post(missing: dict[str, int], requested: list[str]):
        """Fake /infer: a frame in *missing* answers 404 that many times first.

        The gateway reports a ZM 404 as an ``error`` field, as pyzm.serve does.
        """
        def post(url, data=None, files=None, headers=None, timeout=None):
            fid = data["url"].rsplit("fid=", 1)[1]
            requested.append(fid)
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            if missing.get(fid, 0) > 0:
                missing[fid] -= 1
                resp.json.return_value = {
                    "detections": [],
                    "error": "fetch failed: 404 Client Error: Not Found for url: "
                             f"http://zm/index.php?view=image&eid=42&fid={fid}&token=***",
                }
            else:
                resp.json.return_value = {"detections": [], "error": None}
            return resp
        return post

    def test_url_mode_retries_frame_not_yet_written(self):
        """A live event's frame that 404s is retried up to max_attempts."""
        from pyzm.models.config import StreamConfig

        det, zm = self._url_mode_detector_and_zm()
        requested: list[str] = []
        post = self._gateway_post({"50": 2}, requested)
        sc = StreamConfig(frame_set=["50", "75"], max_attempts=3, sleep_between_attempts=0)
        with patch("requests.post", side_effect=post):
            det.detect_event(zm, 42, stream_config=sc)

        assert requested == ["50", "50", "50", "75"]

    def test_url_mode_stops_after_contig_missing_frames(self):
        """contig_frames_before_error consecutive missing frames end the event."""
        from pyzm.models.config import StreamConfig

        det, zm = self._url_mode_detector_and_zm()
        requested: list[str] = []
        fids = ["50", "75", "100", "125", "150"]
        post = self._gateway_post({f: 99 for f in fids}, requested)
        sc = StreamConfig(frame_set=fids, max_attempts=1, contig_frames_before_error=2)
        with patch("requests.post", side_effect=post):
            det.detect_event(zm, 42, stream_config=sc)

        assert requested == ["50", "75"]

    def test_url_mode_retry_survives_later_model_error(self):
        """A later model's non-fetch error must not hide an earlier 404."""
        from pyzm.ml.detector import Detector
        from pyzm.models.config import DetectorConfig, StreamConfig

        det, zm = self._url_mode_detector_and_zm()
        det = Detector(
            config=DetectorConfig.from_dict({
                "general": {"model_sequence": "object", "same_model_sequence_strategy": "first"},
                "object": {"general": {}, "sequence": [
                    {"name": "o1", "object_framework": "opencv"},
                    {"name": "o2", "object_framework": "opencv"},
                ]},
            }),
            gateway="http://gpu:5000", gateway_mode="url",
        )
        requested: list[str] = []
        fetch_post = self._gateway_post({"50": 1}, requested)

        def post(url, data=None, files=None, headers=None, timeout=None):
            if data["name"] == "o2":  # gateway has no model named o2
                resp = MagicMock()
                resp.json.return_value = {
                    "detections": [], "error": "no model loaded for type=object name='o2'",
                }
                return resp
            return fetch_post(url, data=data)

        sc = StreamConfig(frame_set=["50"], max_attempts=2, sleep_between_attempts=0)
        with patch("requests.post", side_effect=post):
            det.detect_event(zm, 42, stream_config=sc)

        assert requested == ["50", "50"]


# ===================================================================
# TestMultiFrameErrorHandling -- which per-frame errors are swallowed
# ===================================================================

def _one_object_cfg(frame_strategy: str = "most") -> DetectorConfig:
    return DetectorConfig.from_dict({
        "general": {"model_sequence": "object", "same_model_sequence_strategy": "first",
                    "pattern": ".*", "frame_strategy": frame_strategy},
        "object": {"general": {"pattern": ".*"},
                   "sequence": [{"name": "o", "object_framework": "opencv"}]},
    })


class TestMultiFrameErrorHandling:
    """_detect_multi_frame logs and skips a frame whose pipeline.run fails, so
    one bad frame does not cost the whole event."""

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_failed_frame_is_logged_and_skipped(self, mock_pipeline_cls, caplog):
        import logging
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.side_effect = [
            RuntimeError("bad frame"),
            DetectionResult(detections=[_det("person")]),
        ]
        mock_pipeline_cls.return_value = pipeline

        det = Detector(config=DetectorConfig(
            models=[ModelConfig(name="test")], frame_strategy=FrameStrategy.MOST,
        ))
        with caplog.at_level(logging.ERROR, logger="pyzm.ml"):
            result = det.detect([(1, MagicMock()), (2, MagicMock())])

        assert pipeline.run.call_count == 2          # frame 2 still ran
        assert result.frame_id == 2
        assert result.labels == ["person"]
        assert any("Error detecting frame 1" in r.getMessage() for r in caplog.records)

    @patch("pyzm.ml.detector.ModelPipeline")
    def test_all_frames_failing_returns_empty_result(self, mock_pipeline_cls):
        from pyzm.ml.detector import Detector

        pipeline = MagicMock()
        pipeline._backends = []
        pipeline.run.side_effect = RuntimeError("bad frame")
        mock_pipeline_cls.return_value = pipeline

        det = Detector(config=DetectorConfig(
            models=[ModelConfig(name="test")], frame_strategy=FrameStrategy.MOST,
        ))
        result = det.detect([(1, MagicMock()), (2, MagicMock())])

        assert pipeline.run.call_count == 2
        assert result.detections == []
        assert not result.matched

    def test_local_detect_event_skips_failed_frame(self):
        """Local-only detect_event (no gateway): a frame whose pipeline run
        raises is skipped and the next frame's result is returned."""
        import numpy as np
        from pyzm.ml.detector import Detector
        from pyzm.ml.pipeline import ModelPipeline

        frames = [("1", np.zeros((10, 10, 3), np.uint8)),
                  ("2", np.zeros((10, 10, 3), np.uint8))]
        zm = MagicMock()
        zm.event.return_value.extract_frames.return_value = (frames, {"original": None})

        calls = []

        def flaky_run(self, image, zones=None, original_shape=None):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("bad frame")
            return DetectionResult(detections=[_det("car")])

        det = Detector(config=_one_object_cfg())
        with patch.object(ModelPipeline, "load", lambda self: None), \
             patch.object(ModelPipeline, "run", flaky_run):
            result = det.detect_event(zm, 7)

        assert len(calls) == 2
        assert result.frame_id == "2"
        assert result.labels == ["car"]

    def test_image_mode_gateway_model_error_skips_model_not_event(self):
        """Image gateway mode: a gateway that is reachable but cannot run the
        model (GatewayModelError) is a per-model skip, never an exception."""
        import numpy as np
        from pyzm.ml.detector import Detector
        from pyzm.ml.remote import GatewayClient, GatewayModelError

        frames = [("1", np.zeros((10, 10, 3), np.uint8)),
                  ("2", np.zeros((10, 10, 3), np.uint8))]
        zm = MagicMock()
        zm.event.return_value.extract_frames.return_value = (frames, {"original": None})

        seen = []

        def infer(self, image, t, n, min_confidence=None):
            seen.append(t)
            raise GatewayModelError("no model loaded for type=object name='o'")

        det = Detector(config=_one_object_cfg(), gateway="http://gpu:5000",
                       gateway_mode="image")
        with patch.object(GatewayClient, "infer", infer):
            result = det.detect_event(zm, 7)

        assert seen == ["object", "object"]           # both frames hit the gateway
        assert result.detections == []
        assert not result.matched

    @pytest.mark.parametrize("mode, stream_kwargs, monitor_dims", [
        ("image", {}, (10, 10)),               # image mode always downloads
        ("url", {"resize": 800}, (10, 10)),    # URL mode declines: resize set
        ("url", {}, None),                     # URL mode: monitor dims unknown
    ], ids=["image-mode", "url-mode-resize", "url-mode-no-monitor-dims"])
    def test_gateway_unreachable_on_downloaded_frames_propagates(
        self, mode, stream_kwargs, monitor_dims,
    ):
        """Gateway down while running on locally downloaded frames must raise
        GatewayUnreachable out of detect_event so the caller's event-level
        fallback (ES ml_fallback_local) can retry locally. Swallowing it per
        frame returned an empty result and the fallback never ran."""
        import numpy as np
        import requests
        from pyzm.ml.detector import Detector
        from pyzm.ml.remote import GatewayUnreachable
        from pyzm.models.config import StreamConfig

        frames = [("1", np.zeros((10, 10, 3), np.uint8)),
                  ("2", np.zeros((10, 10, 3), np.uint8))]
        zm = MagicMock()
        zm.api.portal_url = "http://zm"
        ev = zm.event.return_value
        ev.monitor_id = 5
        ev.extract_frames.return_value = (frames, {"original": None})
        if monitor_dims:
            zm.monitor.return_value.height, zm.monitor.return_value.width = monitor_dims
        else:
            zm.monitor.side_effect = RuntimeError("monitor lookup failed")

        det = Detector(config=_one_object_cfg(), gateway="http://gpu:5000",
                       gateway_mode=mode)
        with patch("requests.post", side_effect=requests.ConnectionError("refused")) as post:
            with pytest.raises(GatewayUnreachable):
                det.detect_event(zm, 7, stream_config=StreamConfig(**stream_kwargs))

        ev.extract_frames.assert_called_once()        # frames were downloaded
        assert post.call_count == 1                   # gave up on first frame

    def test_gateway_unreachable_propagates_from_detect_frame_list(self):
        """detect() on a frame list goes through the same multi-frame loop and
        must surface gateway failure like detect() on a single image does."""
        import numpy as np
        import requests
        from pyzm.ml.detector import Detector
        from pyzm.ml.remote import GatewayUnreachable

        frames = [("1", np.zeros((10, 10, 3), np.uint8)),
                  ("2", np.zeros((10, 10, 3), np.uint8))]
        det = Detector(config=_one_object_cfg(), gateway="http://gpu:5000",
                       gateway_mode="image")
        with patch("requests.post", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(GatewayUnreachable):
                det.detect(frames)


# ===================================================================
# TestApplyFiltersZoneStrategy  (Ref: ZoneMinder/pyzmNg#68)
# ===================================================================

@pytest.mark.integration
class TestApplyFiltersZoneStrategy:
    """Detector._apply_filters honours config.zone_match_strategy.

    The issue's sliver case: the car's box is 70.7% inside ``street``
    (which rejects it) and clips 10.4% of patternless ``drivewayfar``.
    """

    @staticmethod
    def _zones():
        from pyzm.models.zm import Zone
        return [
            Zone(name="street",
                 points=[(1489, 84), (1919, 86), (1919, 296), (1483, 107)],
                 pattern="(NeverMatchThis)"),
            Zone(name="drivewayfar",
                 points=[(1446, 86), (1483, 92), (1912, 294), (1912, 345),
                         (1424, 246), (1394, 244)]),
        ]

    def _filter(self, strategy):
        from pyzm.ml.detector import Detector
        det = Detector.__new__(Detector)
        det._config = DetectorConfig(zone_match_strategy=strategy)
        det._pipeline = None
        dets = [Detection(label="car", confidence=0.9,
                          bbox=BBox(1554, 59, 1718, 167), model_name="test")]
        return det._apply_filters(dets, zones=self._zones(), image_shape=(1080, 1920))

    def test_default_any_matching_keeps(self):
        filtered, errors = self._filter(ZoneMatchStrategy.ANY_MATCHING)
        assert [d.label for d in filtered] == ["car"]
        assert errors == []

    def test_largest_overlap_drops(self):
        filtered, errors = self._filter(ZoneMatchStrategy.LARGEST_OVERLAP)
        assert filtered == []
        assert len(errors) == 1

    def test_first_intersecting_drops(self):
        filtered, errors = self._filter(ZoneMatchStrategy.FIRST_INTERSECTING)
        assert filtered == []
        assert len(errors) == 1
