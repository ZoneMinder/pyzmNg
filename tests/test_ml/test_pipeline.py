"""Tests for pyzm.ml.pipeline -- ModelPipeline orchestration."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from pyzm.models.config import (
    DetectorConfig,
    MatchStrategy,
    ModelConfig,
    ModelFramework,
    ModelType,
    TypeOverrides,
    ZoneMatchStrategy,
)
from pyzm.models.detection import BBox, Detection, DetectionResult


# ===================================================================
# Helpers
# ===================================================================

def _det(label: str, x1: int = 10, y1: int = 10, x2: int = 50, y2: int = 50, conf: float = 0.9, model: str = "test") -> Detection:
    return Detection(label=label, confidence=conf, bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2), model_name=model)


def _make_model_config(name: str = "test", mtype: ModelType = ModelType.OBJECT, enabled: bool = True, pre_existing: list[str] | None = None) -> ModelConfig:
    return ModelConfig(
        name=name,
        enabled=enabled,
        type=mtype,
        framework=ModelFramework.OPENCV,
        min_confidence=0.3,
        pattern=".*",
        pre_existing_labels=pre_existing or [],
    )


def _make_mock_backend(name: str, detections: list[Detection]):
    backend = MagicMock()
    backend.name = name
    backend.detect.return_value = detections
    backend.load.return_value = None
    backend.is_loaded = True
    return backend


# ===================================================================
# TestModelPipeline
# ===================================================================

class TestModelPipeline:
    """Tests for ModelPipeline with mocked backends."""

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_single_model_returns_detections(self, mock_zone_filter, mock_create):
        """Single model returns detections."""
        dets = [_det("person"), _det("car")]

        mc = _make_model_config("yolov4")
        mock_backend = _make_mock_backend("yolov4", dets)
        mock_create.return_value = mock_backend

        # Zone filter passes everything through
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc], match_strategy=MatchStrategy.FIRST)

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        # Create a mock image
        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)
        assert isinstance(result, DetectionResult)
        assert len(result.detections) == 2
        assert result.detections[0].label == "person"

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_first_strategy_stops_at_first_match(self, mock_zone_filter, mock_create):
        """FIRST strategy: stops after first backend returns detections."""
        mc1 = _make_model_config("model1")
        mc2 = _make_model_config("model2")

        backend1 = _make_mock_backend("model1", [_det("person", model="model1")])
        backend2 = _make_mock_backend("model2", [_det("car", model="model2"), _det("truck", model="model2")])

        mock_create.side_effect = [backend1, backend2]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc1, mc2],
            match_strategy=MatchStrategy.FIRST,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        # Should return model1's results (FIRST match)
        assert len(result.detections) == 1
        assert result.detections[0].label == "person"
        # model2 should NOT have been called
        backend2.detect.assert_not_called()

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_most_strategy_picks_most_detections(self, mock_zone_filter, mock_create):
        """MOST strategy: picks the variant with the most detections."""
        mc1 = _make_model_config("model1")
        mc2 = _make_model_config("model2")

        backend1 = _make_mock_backend("model1", [_det("person", model="model1")])
        backend2 = _make_mock_backend("model2", [_det("car", model="model2"), _det("truck", model="model2")])

        mock_create.side_effect = [backend1, backend2]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc1, mc2],
            match_strategy=MatchStrategy.MOST,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        # Should return model2's results (2 > 1)
        assert len(result.detections) == 2

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_union_strategy_combines_results(self, mock_zone_filter, mock_create):
        """UNION strategy: combines all results."""
        mc1 = _make_model_config("model1")
        mc2 = _make_model_config("model2")

        backend1 = _make_mock_backend("model1", [_det("person", model="model1")])
        backend2 = _make_mock_backend("model2", [_det("car", model="model2")])

        mock_create.side_effect = [backend1, backend2]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc1, mc2],
            match_strategy=MatchStrategy.UNION,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        # Should combine: 1 from model1 + 1 from model2
        assert len(result.detections) == 2
        labels = {d.label for d in result.detections}
        assert labels == {"person", "car"}

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_pre_existing_labels_gate(self, mock_zone_filter, mock_create):
        """Face model should be skipped if 'person' not detected by object model."""
        mc_obj = _make_model_config("yolov4", mtype=ModelType.OBJECT)
        mc_face = _make_model_config("dlib", mtype=ModelType.FACE, pre_existing=["person"])

        # Object model returns car only (no person)
        backend_obj = _make_mock_backend("yolov4", [_det("car", model="yolov4")])
        backend_face = _make_mock_backend("dlib", [_det("John", model="dlib")])

        mock_create.side_effect = [backend_obj, backend_face]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc_obj, mc_face],
            match_strategy=MatchStrategy.FIRST,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        # Face model should not have been called since 'person' was not detected
        backend_face.detect.assert_not_called()
        assert len(result.detections) == 1
        assert result.detections[0].label == "car"

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_pre_existing_labels_satisfied(self, mock_zone_filter, mock_create):
        """Face model should run when 'person' IS detected by object model."""
        mc_obj = _make_model_config("yolov4", mtype=ModelType.OBJECT)
        mc_face = _make_model_config("dlib", mtype=ModelType.FACE, pre_existing=["person"])

        # Object model returns person
        backend_obj = _make_mock_backend("yolov4", [_det("person", model="yolov4")])
        backend_face = _make_mock_backend("dlib", [_det("John", model="dlib")])

        mock_create.side_effect = [backend_obj, backend_face]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc_obj, mc_face],
            match_strategy=MatchStrategy.FIRST,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        # Both backends should have been called
        backend_face.detect.assert_called_once()
        labels = {d.label for d in result.detections}
        assert "person" in labels or "John" in labels

    @patch("pyzm.ml.pipeline._create_backend")
    def test_disabled_model_is_skipped(self, mock_create):
        """Disabled models should not be loaded or run."""
        mc_enabled = _make_model_config("yolov4", enabled=True)
        mc_disabled = _make_model_config("slow_model", enabled=False)

        backend = _make_mock_backend("yolov4", [_det("person")])
        mock_create.return_value = backend

        config = DetectorConfig(
            models=[mc_enabled, mc_disabled],
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)
        pipeline.load()

        # Only one backend should have been created
        assert mock_create.call_count == 1

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_backend_exception_handled_gracefully(self, mock_zone_filter, mock_create):
        """Backend exceptions should be caught and logged, not propagated."""
        mc1 = _make_model_config("bad_model")
        mc2 = _make_model_config("good_model")

        bad_backend = _make_mock_backend("bad_model", [])
        bad_backend.detect.side_effect = RuntimeError("GPU out of memory")

        good_backend = _make_mock_backend("good_model", [_det("person")])

        mock_create.side_effect = [bad_backend, good_backend]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc1, mc2],
            match_strategy=MatchStrategy.UNION,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        # Should NOT raise
        result = pipeline.run(mock_image)
        # Should still get results from the good model
        assert len(result.detections) == 1

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_most_unique_strategy(self, mock_zone_filter, mock_create):
        """MOST_UNIQUE strategy: picks variant with most unique labels."""
        mc1 = _make_model_config("model1")
        mc2 = _make_model_config("model2")

        # model1: 3 persons (1 unique label)
        backend1 = _make_mock_backend("model1", [_det("person"), _det("person"), _det("person")])
        # model2: person + car (2 unique labels)
        backend2 = _make_mock_backend("model2", [_det("person"), _det("car")])

        mock_create.side_effect = [backend1, backend2]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc1, mc2],
            match_strategy=MatchStrategy.MOST_UNIQUE,
        )

        from pyzm.ml.pipeline import ModelPipeline
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)
        # model2 has more unique labels (2 > 1)
        assert len(result.detections) == 2


class TestZoneRescaling:
    """Tests for zone polygon rescaling when images are resized."""

    @patch("pyzm.ml.pipeline._create_backend")
    def test_zones_rescaled_when_image_smaller_than_original(self, mock_create):
        """Zone polygons should be rescaled from original to resized coords."""
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.models.zm import Zone

        mc = _make_model_config("test")
        backend = _make_mock_backend("test", [_det("person", x1=10, y1=10, x2=100, y2=100)])
        mock_create.return_value = backend

        config = DetectorConfig(models=[mc])
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (240, 400, 3)  # resized: 400x240

        # Zone defined in original coords (800x480)
        zone = Zone(name="front_door", points=[(0, 0), (800, 0), (800, 480), (0, 480)])

        result = pipeline.run(mock_image, zones=[zone], original_shape=(480, 800))

        # The image_dimensions should reflect original and resized
        assert result.image_dimensions["original"] == (480, 800)
        assert result.image_dimensions["resized"] == (240, 400)

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_zone_points_rescaled_correctly(self, mock_zone_filter, mock_create):
        """Verify the actual zone point coordinates after rescaling."""
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.models.zm import Zone

        mc = _make_model_config("test")
        backend = _make_mock_backend("test", [_det("person")])
        mock_create.return_value = backend
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc])
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (240, 400, 3)  # resized from 480x800

        zone = Zone(
            name="test_zone",
            points=[(100, 200), (400, 200), (400, 400), (100, 400)],
            pattern="person",
        )

        pipeline.run(mock_image, zones=[zone], original_shape=(480, 800))

        # Verify filter_by_zone was called with rescaled zone points
        call_args = mock_zone_filter.call_args
        zone_dicts = call_args[0][1]
        assert len(zone_dicts) == 1
        pts = zone_dicts[0]["points"]
        # xfactor = 400/800 = 0.5, yfactor = 240/480 = 0.5
        assert pts == [(50, 100), (200, 100), (200, 200), (50, 200)]
        assert zone_dicts[0]["name"] == "test_zone"
        assert zone_dicts[0]["pattern"] == "person"

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_no_rescaling_when_no_original_shape(self, mock_zone_filter, mock_create):
        """Without original_shape, zone points should pass through unchanged."""
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.models.zm import Zone

        mc = _make_model_config("test")
        backend = _make_mock_backend("test", [_det("person")])
        mock_create.return_value = backend
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc])
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (480, 800, 3)

        zone = Zone(name="z", points=[(100, 200), (400, 200), (400, 400), (100, 400)])

        pipeline.run(mock_image, zones=[zone])

        zone_dicts = mock_zone_filter.call_args[0][1]
        assert zone_dicts[0]["points"] == [(100, 200), (400, 200), (400, 400), (100, 400)]

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_no_rescaling_when_shapes_match(self, mock_zone_filter, mock_create):
        """If original_shape equals image shape, no rescaling should occur."""
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.models.zm import Zone

        mc = _make_model_config("test")
        backend = _make_mock_backend("test", [_det("person")])
        mock_create.return_value = backend
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc])
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (480, 800, 3)

        zone = Zone(name="z", points=[(100, 200), (400, 200)])

        pipeline.run(mock_image, zones=[zone], original_shape=(480, 800))

        zone_dicts = mock_zone_filter.call_args[0][1]
        assert zone_dicts[0]["points"] == [(100, 200), (400, 200)]
        # image_dimensions should reflect no resize
        assert mock_zone_filter.call_args is not None


class TestPerTypeConfig:
    """Tests for per-type config overrides in the pipeline."""

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_per_type_match_strategy(self, mock_zone_filter, mock_create):
        """Object type uses MOST, face type uses UNION via type_overrides."""
        from pyzm.ml.pipeline import ModelPipeline

        mc_obj1 = _make_model_config("obj1", mtype=ModelType.OBJECT)
        mc_obj2 = _make_model_config("obj2", mtype=ModelType.OBJECT)
        mc_face1 = _make_model_config("face1", mtype=ModelType.FACE)
        mc_face2 = _make_model_config("face2", mtype=ModelType.FACE)

        # obj1: 1 detection, obj2: 2 detections → MOST picks obj2
        backend_obj1 = _make_mock_backend("obj1", [_det("person", model="obj1")])
        backend_obj2 = _make_mock_backend("obj2", [_det("car", model="obj2"), _det("truck", model="obj2")])
        # face1: 1 detection, face2: 1 detection → UNION combines both
        backend_face1 = _make_mock_backend("face1", [_det("Alice", model="face1")])
        backend_face2 = _make_mock_backend("face2", [_det("Bob", model="face2")])

        mock_create.side_effect = [backend_obj1, backend_obj2, backend_face1, backend_face2]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc_obj1, mc_obj2, mc_face1, mc_face2],
            match_strategy=MatchStrategy.FIRST,  # global default
            type_overrides={
                ModelType.OBJECT: TypeOverrides(match_strategy=MatchStrategy.MOST),
                ModelType.FACE: TypeOverrides(match_strategy=MatchStrategy.UNION),
            },
        )

        pipeline = ModelPipeline(config)
        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)
        labels = [d.label for d in result.detections]

        # MOST for object: obj2 wins (2 > 1) → car, truck
        assert "car" in labels
        assert "truck" in labels
        assert "person" not in labels
        # UNION for face: both → Alice, Bob
        assert "Alice" in labels
        assert "Bob" in labels

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    @patch("pyzm.ml.filters.load_past_detections")
    @patch("pyzm.ml.filters.save_past_detections")
    def test_per_type_match_past_detections(
        self, mock_save, mock_load, mock_zone_filter, mock_create,
    ):
        """match_past_detections enabled for object but disabled for face."""
        from pyzm.ml.pipeline import ModelPipeline

        mc_obj = _make_model_config("yolo", mtype=ModelType.OBJECT)
        mc_face = _make_model_config("dlib", mtype=ModelType.FACE)

        # Object backend returns "person" at same location as saved
        backend_obj = _make_mock_backend("yolo", [
            Detection(label="person", confidence=0.9,
                      bbox=BBox(x1=10, y1=10, x2=50, y2=50),
                      model_name="yolo", detection_type="object"),
        ])
        # Face backend returns "Alice"
        backend_face = _make_mock_backend("dlib", [
            Detection(label="Alice", confidence=0.8,
                      bbox=BBox(x1=10, y1=10, x2=50, y2=50),
                      model_name="dlib", detection_type="face"),
        ])

        mock_create.side_effect = [backend_obj, backend_face]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        # Saved past detection: "person" at exact same bbox
        mock_load.return_value = ([[10, 10, 50, 50]], ["person"])

        config = DetectorConfig(
            models=[mc_obj, mc_face],
            match_strategy=MatchStrategy.FIRST,
            match_past_detections=False,  # global default: off
            image_path="/tmp",
            type_overrides={
                ModelType.OBJECT: TypeOverrides(match_past_detections=True),
                # face: no override → uses global (False)
            },
        )

        pipeline = ModelPipeline(config)
        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)
        labels = [d.label for d in result.detections]

        # "person" should be filtered out (object type has past-detection enabled, matches saved)
        assert "person" not in labels
        # "Alice" should be kept (face type has past-detection disabled)
        assert "Alice" in labels


# ===================================================================
# TestAudioContext
# ===================================================================

class TestAudioContext:
    """Tests for audio context and audio model dispatch in the pipeline."""

    def test_set_audio_context(self):
        """set_audio_context stores audio metadata on the pipeline."""
        from pyzm.ml.pipeline import ModelPipeline

        config = DetectorConfig()
        pipeline = ModelPipeline(config)

        assert pipeline._audio_path is None
        assert pipeline._audio_week == -1

        pipeline.set_audio_context("/tmp/audio.wav", event_week=20, monitor_lat=43.0, monitor_lon=-79.0)

        assert pipeline._audio_path == "/tmp/audio.wav"
        assert pipeline._audio_week == 20
        assert pipeline._monitor_lat == 43.0
        assert pipeline._monitor_lon == -79.0

    def test_audio_context_defaults(self):
        """Pipeline starts with no audio context."""
        from pyzm.ml.pipeline import ModelPipeline

        config = DetectorConfig()
        pipeline = ModelPipeline(config)

        assert pipeline._audio_path is None
        assert pipeline._audio_week == -1
        assert pipeline._monitor_lat == -1.0
        assert pipeline._monitor_lon == -1.0

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_audio_backend_calls_detect_audio(self, mock_zone_filter, mock_create):
        """Audio model type dispatches to detect_audio instead of detect."""
        from pyzm.ml.pipeline import ModelPipeline

        audio_dets = [Detection(
            label="American Robin", confidence=0.9,
            bbox=BBox(x1=0, y1=0, x2=1, y2=1),
            model_name="BirdNET", detection_type="audio",
        )]

        mc = ModelConfig(
            name="BirdNET", type=ModelType.AUDIO,
            framework=ModelFramework.BIRDNET,
        )
        mock_backend = _make_mock_backend("BirdNET", [])
        mock_backend.detect_audio = MagicMock(return_value=audio_dets)
        mock_create.return_value = mock_backend
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc], match_strategy=MatchStrategy.FIRST)
        pipeline = ModelPipeline(config)
        pipeline.set_audio_context("/tmp/audio.wav", event_week=20, monitor_lat=43.0, monitor_lon=-79.0)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        # detect(image) should NOT have been called
        mock_backend.detect.assert_not_called()
        # detect_audio should have been called with audio context
        mock_backend.detect_audio.assert_called_once_with(
            "/tmp/audio.wav", 20, 43.0, -79.0,
        )
        assert len(result.detections) == 1
        assert result.detections[0].label == "American Robin"
        assert result.detections[0].detection_type == "audio"

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_audio_backend_skipped_when_no_audio_path(self, mock_zone_filter, mock_create):
        """Audio model is skipped when no audio context is set."""
        from pyzm.ml.pipeline import ModelPipeline

        mc = ModelConfig(
            name="BirdNET", type=ModelType.AUDIO,
            framework=ModelFramework.BIRDNET,
        )
        mock_backend = _make_mock_backend("BirdNET", [])
        mock_backend.detect_audio = MagicMock()
        mock_create.return_value = mock_backend
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc], match_strategy=MatchStrategy.FIRST)
        pipeline = ModelPipeline(config)
        # No set_audio_context call — audio_path stays None

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        mock_backend.detect.assert_not_called()
        mock_backend.detect_audio.assert_not_called()
        assert result.detections == []

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_mixed_object_and_audio_models(self, mock_zone_filter, mock_create):
        """Object and audio models run together, both contribute detections."""
        from pyzm.ml.pipeline import ModelPipeline

        obj_dets = [_det("person", model="yolo")]
        audio_dets = [Detection(
            label="American Robin", confidence=0.85,
            bbox=BBox(x1=0, y1=0, x2=1, y2=1),
            model_name="BirdNET", detection_type="audio",
        )]

        mc_obj = _make_model_config("yolo", mtype=ModelType.OBJECT)
        mc_audio = ModelConfig(
            name="BirdNET", type=ModelType.AUDIO,
            framework=ModelFramework.BIRDNET,
        )

        backend_obj = _make_mock_backend("yolo", obj_dets)
        backend_audio = _make_mock_backend("BirdNET", [])
        backend_audio.detect_audio = MagicMock(return_value=audio_dets)

        mock_create.side_effect = [backend_obj, backend_audio]
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(
            models=[mc_obj, mc_audio],
            match_strategy=MatchStrategy.FIRST,
        )
        pipeline = ModelPipeline(config)
        pipeline.set_audio_context("/tmp/audio.wav", event_week=20)

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        result = pipeline.run(mock_image)

        labels = {d.label for d in result.detections}
        assert "person" in labels
        assert "American Robin" in labels
        backend_obj.detect.assert_called_once()
        backend_audio.detect_audio.assert_called_once()

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_audio_backend_exception_handled_gracefully(self, mock_zone_filter, mock_create):
        """Exception in detect_audio is caught and logged, not propagated."""
        from pyzm.ml.pipeline import ModelPipeline

        mc = ModelConfig(
            name="BirdNET", type=ModelType.AUDIO,
            framework=ModelFramework.BIRDNET,
        )
        mock_backend = _make_mock_backend("BirdNET", [])
        mock_backend.detect_audio = MagicMock(side_effect=RuntimeError("BirdNET crashed"))
        mock_create.return_value = mock_backend
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])

        config = DetectorConfig(models=[mc], match_strategy=MatchStrategy.FIRST)
        pipeline = ModelPipeline(config)
        pipeline.set_audio_context("/tmp/audio.wav")

        mock_image = MagicMock()
        mock_image.shape = (100, 100, 3)

        # Should NOT raise
        result = pipeline.run(mock_image)
        assert result.detections == []


# ===================================================================
# TestZoneMatchStrategyWiring  (Ref: ZoneMinder/pyzmNg#68)
# ===================================================================

@pytest.mark.integration
class TestZoneMatchStrategyWiring:
    """The configured zone_match_strategy reaches the real zone filter.

    Real filter_by_zone here (needs shapely) -- only the backend is mocked.
    Scenario is the issue's sliver case: a car whose box sits mostly in a
    zone that rejects it and clips a patternless zone that would rescue it.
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

    def _run(self, mock_create, strategy):
        from pyzm.ml.pipeline import ModelPipeline

        mc = _make_model_config("yolo")
        mock_create.return_value = _make_mock_backend(
            "yolo", [_det("car", 1554, 59, 1718, 167)],
        )
        config = DetectorConfig(
            models=[mc], match_strategy=MatchStrategy.FIRST,
            zone_match_strategy=strategy,
        )
        pipeline = ModelPipeline(config)

        mock_image = MagicMock()
        mock_image.shape = (1080, 1920, 3)
        return pipeline.run(mock_image, zones=self._zones())

    @patch("pyzm.ml.pipeline._create_backend")
    def test_default_any_matching_keeps(self, mock_create):
        result = self._run(mock_create, ZoneMatchStrategy.ANY_MATCHING)
        assert [d.label for d in result.detections] == ["car"]
        assert result.error_boxes == []

    @patch("pyzm.ml.pipeline._create_backend")
    def test_largest_overlap_drops(self, mock_create):
        result = self._run(mock_create, ZoneMatchStrategy.LARGEST_OVERLAP)
        assert result.detections == []
        assert len(result.error_boxes) == 1

    @patch("pyzm.ml.pipeline._create_backend")
    def test_first_intersecting_drops(self, mock_create):
        result = self._run(mock_create, ZoneMatchStrategy.FIRST_INTERSECTING)
        assert result.detections == []
        assert len(result.error_boxes) == 1


@pytest.mark.integration
class TestZoneHoleWiring:
    """A ZoneMinder Inactive zone reaches the real zone filter as a hole.

    Real filter_by_zone here (needs shapely) -- only the backend is mocked.
    """

    @patch("pyzm.ml.pipeline._create_backend")
    def test_detection_inside_inactive_zone_is_dropped(self, mock_create):
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.models.zm import Zone

        mock_create.return_value = _make_mock_backend(
            "yolo", [_det("person", 420, 150, 580, 450), _det("person", 100, 600, 200, 900)],
        )
        pipeline = ModelPipeline(DetectorConfig(models=[_make_model_config("yolo")]))
        mock_image = MagicMock()
        mock_image.shape = (1000, 1000, 3)
        zones = [
            Zone(name="All", points=[(0, 0), (1000, 0), (1000, 1000), (0, 1000)], type="Active"),
            Zone(name="Tree", points=[(400, 100), (600, 100), (600, 500), (400, 500)], type="Inactive"),
        ]

        result = pipeline.run(mock_image, zones=zones)

        assert [d.bbox.as_list() for d in result.detections] == [[100, 600, 200, 900]]
        assert [b.as_list() for b in result.error_boxes] == [[420, 150, 580, 450]]


# ===================================================================
# TestLoadFailure
# ===================================================================

class TestLoadFailure:
    """A model that fails to load is skipped with an ERROR; the rest still run."""

    REASON = "Can't read ONNX file: /models/missing.onnx"

    def _loaded_pipeline(self, mock_create, backends):
        from pyzm.ml.pipeline import ModelPipeline
        mock_create.side_effect = backends
        pipeline = ModelPipeline(DetectorConfig(
            models=[_make_model_config(b.name) for b in backends],
            match_strategy=MatchStrategy.UNION,
        ))
        pipeline.load()
        return pipeline

    @staticmethod
    def _errors(caplog):
        return [r for r in caplog.records if r.levelno == logging.ERROR]

    @patch("pyzm.ml.pipeline._create_backend")
    @patch("pyzm.ml.pipeline.filter_by_zone")
    def test_failed_load_is_skipped_and_other_models_run(self, mock_zone_filter, mock_create, caplog):
        mock_zone_filter.side_effect = lambda dets, zones, shape, strategy=None: (dets, [])
        bad = _make_mock_backend("bad_model", [_det("dog")])
        bad.load.side_effect = RuntimeError(self.REASON)
        good = _make_mock_backend("good_model", [_det("person")])

        with caplog.at_level(logging.DEBUG, logger="pyzm.ml"):
            pipeline = self._loaded_pipeline(mock_create, [bad, good])
            image = MagicMock()
            image.shape = (100, 100, 3)
            result = pipeline.run(image)

        assert [b for _, b in pipeline._backends] == [good]
        bad.detect.assert_not_called()
        assert [d.label for d in result.detections] == ["person"]
        errors = self._errors(caplog)
        assert len(errors) == 1  # once per load, not per frame
        assert "bad_model" in errors[0].getMessage()

    @patch("pyzm.ml.pipeline._create_backend")
    def test_every_model_failing_to_load_gives_empty_result(self, mock_create):
        bad = _make_mock_backend("bad_model", [_det("dog")])
        bad.load.side_effect = RuntimeError(self.REASON)
        pipeline = self._loaded_pipeline(mock_create, [bad])
        image = MagicMock()
        image.shape = (100, 100, 3)

        result = pipeline.run(image)

        assert pipeline._backends == []
        assert result.detections == []

    @patch("pyzm.ml.pipeline._create_backend")
    def test_backend_creation_failure_in_prepare_keeps_the_others(self, mock_create, caplog):
        good = _make_mock_backend("good_model", [_det("person")])
        from pyzm.ml.pipeline import ModelPipeline
        mock_create.side_effect = [ValueError(self.REASON), good]
        pipeline = ModelPipeline(DetectorConfig(models=[
            _make_model_config("bad_model"), _make_model_config("good_model"),
        ]))
        with caplog.at_level(logging.DEBUG, logger="pyzm.ml"):
            pipeline.prepare()

        assert [b for _, b in pipeline._backends] == [good]
        errors = self._errors(caplog)
        assert len(errors) == 1
        assert "bad_model" in errors[0].getMessage()

    @patch("pyzm.ml.pipeline._create_backend")
    def test_load_error_line_names_the_reason(self, mock_create, caplog):
        """The reason is on the ERROR line itself, not only in the traceback,
        so a one-line log view (ZM web log, grep) shows why the model failed."""
        bad = _make_mock_backend("bad_model", [])
        bad.load.side_effect = RuntimeError(self.REASON)
        with caplog.at_level(logging.ERROR, logger="pyzm.ml"):
            self._loaded_pipeline(mock_create, [bad])

        message = self._errors(caplog)[0].getMessage()
        assert "bad_model" in message and self.REASON in message

    @patch("pyzm.ml.pipeline._create_backend")
    def test_prepare_error_line_names_the_reason(self, mock_create, caplog):
        from pyzm.ml.pipeline import ModelPipeline
        mock_create.side_effect = [ValueError(self.REASON)]
        pipeline = ModelPipeline(DetectorConfig(models=[_make_model_config("bad_model")]))
        with caplog.at_level(logging.ERROR, logger="pyzm.ml"):
            pipeline.prepare()

        message = self._errors(caplog)[0].getMessage()
        assert "bad_model" in message and self.REASON in message


# ===================================================================
# TestGatewayCannotRunWarning
# ===================================================================

class TestGatewayCannotRunWarning:
    """GatewayModelError -> one WARNING naming the model and the gateway's error."""

    FRAME_URL = "http://zm.local/zm/index.php?view=image&eid=5&fid=snapshot"

    def _warnings(self, mock_create, error, caplog):
        from pyzm.ml.pipeline import ModelPipeline
        from pyzm.ml.remote import GatewayModelError
        backend = _make_mock_backend("YOLOv11 ONNX", [])
        backend.detect.side_effect = GatewayModelError(error)
        mock_create.return_value = backend
        pipeline = ModelPipeline(DetectorConfig(models=[_make_model_config("YOLOv11 ONNX")]))
        image = MagicMock()
        image.shape = (100, 100, 3)
        with caplog.at_level(logging.DEBUG, logger="pyzm.ml"):
            result = pipeline.run(image)
        assert result.detections == []
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    @patch("pyzm.ml.pipeline._create_backend")
    def test_warning_names_model_and_frame_url(self, mock_create, caplog):
        error = f"fetch failed: 404 Client Error: Not Found for url: {self.FRAME_URL}"
        warnings = self._warnings(mock_create, error, caplog)
        assert len(warnings) == 1
        assert warnings[0].startswith(
            "Gateway could not fetch the frame for YOLOv11 ONNX: fetch failed: 404")
        assert "Load that model" not in warnings[0]  # a 404 is not a missing model
        assert self.FRAME_URL in warnings[0]

    @patch("pyzm.ml.pipeline._create_backend")
    def test_missing_model_warning_says_load_it(self, mock_create, caplog):
        error = "no model loaded for type=object name='YOLOv11 ONNX'"
        warnings = self._warnings(mock_create, error, caplog)
        assert warnings == [
            f"Gateway cannot run YOLOv11 ONNX: {error}. Load that model on the "
            "gateway (pyzm.serve --config), or run it locally."
        ]

    @pytest.mark.parametrize("secret_query, secrets", [
        ("token=TOK123", ["TOK123"]),
        ("auth=HASH123", ["HASH123"]),
        ("user=admin&pass=PW123", ["admin", "PW123"]),
        ("username=admin&password=PW123", ["admin", "PW123"]),
    ])
    @patch("pyzm.ml.pipeline._create_backend")
    def test_warning_masks_credentials_in_frame_url(self, mock_create, caplog, secret_query, secrets):
        error = (f"fetch failed: 401 Client Error: Unauthorized for url: "
                 f"{self.FRAME_URL}&{secret_query}")
        warning = self._warnings(mock_create, error, caplog)[0]
        for secret in secrets:
            assert secret not in warning
        assert self.FRAME_URL in warning
        for key in [kv.split("=")[0] for kv in secret_query.split("&")]:
            assert f"{key}=***" in warning


# ===================================================================
# max_size (#99): downscale before inference, boxes back in original space
# ===================================================================

class TestMaxSizeResize:

    def _run(self, mock_create, max_size, image_wh, det):
        import numpy as np
        from pyzm.ml.pipeline import ModelPipeline

        seen = {}

        def detect(img):
            seen["shape"] = img.shape
            return [det]

        backend = _make_mock_backend("dlib", [])
        backend.detect.side_effect = detect
        mock_create.return_value = backend
        mc = ModelConfig(
            name="dlib", type=ModelType.FACE, framework=ModelFramework.FACE_DLIB,
            pattern=".*", max_size=max_size,
        )
        pipeline = ModelPipeline(DetectorConfig(models=[mc]))
        w, h = image_wh
        result = pipeline.run(np.zeros((h, w, 3), dtype=np.uint8))
        return seen["shape"], result.detections

    @patch("pyzm.ml.pipeline._create_backend")
    def test_downscales_and_rescales_boxes(self, mock_create):
        shape, dets = self._run(
            mock_create, 400, (800, 600), _det("erik", 100, 100, 200, 150),
        )
        assert shape[:2] == (300, 400)
        b = dets[0].bbox
        assert (b.x1, b.y1, b.x2, b.y2) == (200, 200, 400, 300)

    @patch("pyzm.ml.pipeline._create_backend")
    def test_es_example_face_entry_keeps_faces(self, mock_create):
        # ES's example dlib entry carries max_size: 800. A 47x47 face must survive.
        import numpy as np
        from pyzm.ml.pipeline import ModelPipeline

        mock_create.return_value = _make_mock_backend("dlib", [_det("erik", 145, 77, 192, 124)])
        cfg = DetectorConfig.from_dict({
            "general": {"model_sequence": "face"},
            "face": {"general": {}, "sequence": [{
                "name": "DLIB face recognition", "face_detection_framework": "dlib",
                "known_images_path": "/tmp/known", "max_size": 800,
            }]},
        })
        result = ModelPipeline(cfg).run(np.zeros((480, 640, 3), dtype=np.uint8))
        assert [d.label for d in result.detections] == ["erik"]

    def test_remote_backend_is_not_scaled_client_side(self):
        """URL mode: the gateway infers on the full ZM frame and owns max_size.

        Scaling client-side would multiply full-frame boxes a second time.
        """
        import numpy as np
        from pyzm.ml.pipeline import _detect_scaled
        from pyzm.ml.remote import RemoteInferenceBackend

        client = MagicMock()
        client.current_frame = {"url": "http://zm/frame"}
        client.infer.return_value = [_det("erik", 1500, 100, 1900, 500)]
        mc = ModelConfig(name="dlib", type=ModelType.FACE, framework=ModelFramework.FACE_DLIB, max_size=800)
        backend = RemoteInferenceBackend(mc, client)

        dets = _detect_scaled(backend, np.zeros((1080, 1920, 3), dtype=np.uint8), mc.max_size)
        b = dets[0].bbox
        assert (b.x1, b.y1, b.x2, b.y2) == (1500, 100, 1900, 500)
        assert client.infer.call_args[0][0].shape[:2] == (1080, 1920)
