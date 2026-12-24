"""Tests for the SpeciesNet backend: a detector finds animals, a classifier names them.

The classifier is a real, tiny ONNX file that OpenCV runs: it answers with the
colour channel that is strongest in the cut-out.
"""

from __future__ import annotations

import copy
import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

from pyzm.ml.backends.speciesnet import (
    DEFAULT_SPECIES,
    SpeciesNetBackend,
    map_classes,
    parse_species,
)
from pyzm.models.config import DetectorConfig, ModelConfig, ModelFramework, Processor
from pyzm.models.detection import BBox, Detection

RACCOON = "id1;mammalia;carnivora;procyonidae;procyon;lotor;northern raccoon"
CURASSOW = "id2;aves;galliformes;cracidae;mitu;salvini;salvin's curassow"
HUMAN = "id3;mammalia;primates;hominidae;homo;sapiens;human"
GRAY = "id4;mammalia;rodentia;sciuridae;sciurus;carolinensis;eastern gray squirrel"
FOX_SQ = "id5;mammalia;rodentia;sciuridae;sciurus;niger;eastern fox squirrel"
MARMOT = "id6;mammalia;rodentia;sciuridae;marmota;monax;woodchuck"
BLANK = "id7;;;;;;blank"

# BGR, as OpenCV has them
RED, GREEN, BLUE, BLACK = (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 0, 0)


def _classifier_file(path, names, gain=10.0):
    """Write a classifier with three classes: red, green and blue."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["images"], ["mean"]),
            helper.make_node("Flatten", ["mean"], ["flat"]),
            helper.make_node("Mul", ["flat", "gain"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["scores"], axis=-1),
        ],
        "colours",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 480, 480])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor("gain", TensorProto.FLOAT, [1, 1], [gain])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    if names is not None:
        helper.set_model_props(model, {"names": repr(dict(enumerate(names)))})
    onnx.save(model, str(path))


def _backend(tmp_path, found, names=(RACCOON, CURASSOW, HUMAN), species=None, gain=10.0, **config):
    """A backend with a real classifier and a detector that reports *found*."""
    _classifier_file(tmp_path / "speciesnet.onnx", names, gain)
    if species is not None:
        (tmp_path / "species.txt").write_text(species)
    config.setdefault("name", "SpeciesNet")
    backend = SpeciesNetBackend(
        ModelConfig(
            framework=ModelFramework.SPECIESNET, weights=str(tmp_path / "speciesnet.onnx"),
            disable_locks=True, **config,
        )
    )
    detector = MagicMock(is_loaded=True, processor="cpu", classes=["animal", "person", "vehicle"])
    detector._config = backend._detector._config
    detector.detect.return_value = [
        Detection(label=label, confidence=conf, bbox=BBox(*box)) for label, conf, box in found
    ]
    backend._detector = detector
    return backend


def _picture(colour, box=(10, 20, 60, 80)):
    image = np.full((100, 200, 3), 128, np.uint8)
    image[box[1]:box[3], box[0]:box[2]] = colour
    return image


class TestSpeciesList:
    def test_first_matching_line_wins(self):
        species = parse_species("groundhog: marmota\nsquirrel: sciuridae\n")
        assert map_classes([MARMOT, GRAY, FOX_SQ, RACCOON], species) == [0, 1, 1, -1]

    def test_comments_blank_lines_and_bare_labels(self):
        assert parse_species("# mine\n\nblank  # no names\nRaccoon: Procyon\n") == [
            ("blank", {"blank"}), ("Raccoon", {"procyon"}),
        ]

    def test_only_whole_names_match(self):
        # "fox" must not take the fox squirrel, nor "cat" anything with a cat in it
        assert map_classes([FOX_SQ], parse_species("fox")) == [-1]

    def test_guineafowl_is_no_turkey(self):
        species = parse_species(DEFAULT_SPECIES)
        labels = [species[i][0] for i in map_classes([
            "id;aves;galliformes;phasianidae;meleagris;gallopavo;wild turkey",
            "id;aves;galliformes;numididae;numida;meleagris;helmeted guineafowl",
        ], species)]
        assert labels == ["turkey", "bird"]

    @pytest.mark.parametrize("text", ["", "# nothing\n", ": procyon\n"])
    def test_unusable_list_is_an_error(self, text):
        with pytest.raises(ValueError, match="species list"):
            parse_species(text)

    def test_default_list_keeps_look_alikes_apart(self):
        species = parse_species(DEFAULT_SPECIES)
        labels = [s[0] for s in species]

        def label(text):
            i = map_classes([text], species)[0]
            return labels[i] if i >= 0 else None

        assert label(MARMOT) == "groundhog"
        assert label(GRAY) == "squirrel"
        assert label("x;mammalia;carnivora;canidae;canis;latrans;coyote") == "coyote"
        assert label("x;mammalia;carnivora;canidae;canis;familiaris;domestic dog") == "dog"
        assert label("x;mammalia;carnivora;canidae;;;canine family") is None
        assert label("x;mammalia;carnivora;canidae;vulpes;vulpes;red fox") == "fox"
        assert label("x;mammalia;carnivora;canidae;urocyon;cinereoargenteus;gray fox") == "fox"
        assert label("x;mammalia;carnivora;felidae;felis;catus;domestic cat") == "cat"
        assert label("x;mammalia;diprotodontia;macropodidae;macropus;giganteus;eastern grey kangaroo") == "kangaroo"
        assert label("x;mammalia;rodentia;heteromyidae;dipodomys;ordii;ord's kangaroo rat") is None
        assert label("x;aves;galliformes;phasianidae;meleagris;gallopavo;wild turkey") == "turkey"
        assert label(BLANK) is None
        assert label(HUMAN) is None


class TestDetect:
    def test_names_the_animal_and_keeps_its_box(self, tmp_path):
        backend = _backend(tmp_path, [("animal", 0.8, (10, 20, 60, 80))])
        (d,) = backend.detect(_picture(RED))
        assert (d.label, d.bbox.as_list(), d.model_name) == ("raccoon", [10, 20, 60, 80], "SpeciesNet")
        assert d.confidence > 0.9

    def test_each_animal_gets_its_own_name(self, tmp_path):
        image = _picture(RED)
        image[20:80, 100:150] = GREEN
        backend = _backend(tmp_path, [("animal", 0.8, (10, 20, 60, 80)), ("animal", 0.7, (100, 20, 150, 80))],
                           species="raccoon: procyon\ncurassow: mitu\n")
        assert [d.label for d in backend.detect(image)] == ["raccoon", "curassow"]

    def test_unsure_is_animal_with_the_detectors_confidence(self, tmp_path):
        backend = _backend(tmp_path, [("animal", 0.8, (10, 20, 60, 80))])
        (d,) = backend.detect(_picture(BLACK))
        assert (d.label, d.confidence) == ("animal", 0.8)

    def test_species_not_on_the_list_is_animal(self, tmp_path):
        backend = _backend(tmp_path, [("animal", 0.8, (10, 20, 60, 80))], species="raccoon: procyon\n")
        (d,) = backend.detect(_picture(GREEN))
        assert (d.label, d.confidence) == ("animal", 0.8)

    def test_scores_of_one_label_add_up(self, tmp_path):
        """Torn between two squirrels it is still sure that it is a squirrel."""
        backend = _backend(tmp_path, [("animal", 0.8, (10, 20, 60, 80))], names=(GRAY, FOX_SQ, HUMAN))
        yellow = (0, 255, 255)
        (d,) = backend.detect(_picture(yellow))
        assert d.label == "squirrel"
        assert 0.9 < d.confidence <= 1.0

    def test_a_human_is_not_an_animal(self, tmp_path):
        backend = _backend(tmp_path, [("animal", 0.5, (10, 20, 60, 80))])
        assert backend.detect(_picture(BLUE)) == []

    def test_the_detectors_own_people_and_cars_are_left_out(self, tmp_path):
        backend = _backend(tmp_path, [("person", 0.9, (10, 20, 60, 80)), ("vehicle", 0.9, (10, 20, 60, 80))])
        assert backend.detect(_picture(RED)) == []

    def test_box_is_cut_to_the_picture(self, tmp_path):
        backend = _backend(tmp_path, [("animal", 0.8, (-5, -5, 250, 120)), ("animal", 0.8, (205, 10, 230, 40))])
        assert [d.bbox.as_list() for d in backend.detect(_picture(RED))] == [[0, 0, 200, 100]]

    def test_species_min_confidence(self, tmp_path):
        found = [("animal", 0.8, (10, 20, 60, 80))]
        # e^1 / (e^1 + 2) = 0.58
        assert _backend(tmp_path, found, gain=1.0).detect(_picture(RED))[0].label == "animal"
        lower = _backend(tmp_path, found, gain=1.0, options={"species_min_confidence": 0.5})
        assert lower.detect(_picture(RED))[0].label == "raccoon"

    def test_a_copy_with_another_threshold_leaves_the_original_alone(self, tmp_path):
        """pyzm.serve copies the backend to apply the client's min_confidence."""
        backend = _backend(tmp_path, [("animal", 0.8, (10, 20, 60, 80))], min_confidence=0.3)
        original = backend._detector
        copied = copy.copy(backend)
        copied._config = backend._config.model_copy(update={"min_confidence": 0.6})
        assert copied.detect(_picture(RED))[0].label == "raccoon"
        assert backend._detector is original
        assert original._config.min_confidence == 0.3


class TestLoading:
    def test_files_next_to_the_classifier_are_the_default(self, tmp_path):
        (tmp_path / "species.txt").write_text("raccoon: procyon\n")
        backend = SpeciesNetBackend(ModelConfig(name="S", weights=str(tmp_path / "speciesnet.onnx"), model_width=640))
        assert backend._detector._config.weights == str(tmp_path / "megadetector.onnx")
        assert backend._detector.model_width == 640
        assert backend._classifier._config.labels == str(tmp_path / "species.txt")
        assert backend._classifier.model_width == 480

    def test_configured_files_win(self, tmp_path):
        backend = SpeciesNetBackend(
            ModelConfig(name="S", weights="/m/speciesnet.onnx", config="/m/larch.onnx", labels="/m/mine.txt")
        )
        assert backend._detector._config.weights == "/m/larch.onnx"
        assert backend._classifier._config.labels == "/m/mine.txt"

    def test_a_detector_without_animals_is_refused(self, tmp_path):
        backend = _backend(tmp_path, [])
        backend._detector.classes = ["person", "car"]
        with pytest.raises(ValueError, match="not a MegaDetector model"):
            backend.load()

    def test_a_classifier_without_names_is_refused(self, tmp_path):
        backend = _backend(tmp_path, [], names=None)
        with pytest.raises(ValueError, match="no class names"):
            backend.load()

    def test_a_failing_classifier_does_not_reload_the_detector(self, tmp_path):
        backend = _backend(tmp_path, [], names=None)
        for _ in range(2):
            with pytest.raises(ValueError, match="no class names"):
                backend.load()
        backend._detector.load.assert_not_called()

    def test_a_label_that_matches_nothing_is_reported(self, tmp_path, caplog):
        backend = _backend(tmp_path, [], species="raccoon: procyon\nunicorn\n")
        with caplog.at_level(logging.WARNING, logger="pyzm.ml"):
            backend.load()
        assert [r.getMessage() for r in caplog.records if "no class for" in r.getMessage()] == [
            "SpeciesNet classifier: SpeciesNet has no class for 'unicorn' in the species list"
        ]

    @pytest.mark.parametrize(
        "detector,classifier,expected", [("gpu", "gpu", "gpu"), ("cpu", "gpu", "cpu"), ("gpu", "cpu", "cpu")]
    )
    def test_processor_is_cpu_if_either_model_is(self, tmp_path, detector, classifier, expected):
        backend = _backend(tmp_path, [], processor=Processor.GPU)
        backend._detector.processor = detector
        backend._classifier.processor = classifier
        assert backend.processor == expected


class TestWiring:
    def _model_dir(self, base):
        d = base / "speciesnet"
        d.mkdir()
        for name in ("megadetector.onnx", "speciesnet.onnx"):
            (d / name).touch()
        return d

    def test_server_loads_the_directory_by_name(self, tmp_path):
        from pyzm.ml.detector import Detector

        d = self._model_dir(tmp_path)
        (mc,) = Detector(models=["Wildlife=speciesnet"], base_path=tmp_path, processor="gpu")._config.models
        assert (mc.name, mc.framework, mc.processor) == ("Wildlife", ModelFramework.SPECIESNET, Processor.GPU)
        assert mc.weights == str(d / "speciesnet.onnx")

    def test_other_models_in_the_directory_stay(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        (self._model_dir(tmp_path) / "larch.onnx").touch()
        assert [m.name for m in _discover_models(tmp_path)] == ["speciesnet", "larch"]

    def test_the_directory_name_means_speciesnet(self, tmp_path):
        from pyzm.ml.detector import _resolve_model_spec

        d = self._model_dir(tmp_path)
        (d / "larch.onnx").touch()
        assert _resolve_model_spec("speciesnet", tmp_path).weights == str(d / "speciesnet.onnx")

    def test_discovery_lists_it_once(self, tmp_path):
        from pyzm.ml.detector import _discover_models

        self._model_dir(tmp_path)
        (tmp_path / "ultralytics").mkdir()
        for name in ("yolo26m.onnx", "yolo26s.onnx"):
            (tmp_path / "ultralytics" / name).touch()
        assert [m.name for m in _discover_models(tmp_path)] == ["speciesnet", "yolo26m", "yolo26s"]

    def _config(self):
        return DetectorConfig.from_dict({
            "general": {"model_sequence": "object"},
            "object": {
                "general": {"pattern": ".*"},
                "sequence": [{
                    "name": "SpeciesNet", "enabled": "yes", "object_framework": "speciesnet",
                    "object_weights": "/m/speciesnet.onnx", "species_min_confidence": 0.7,
                }],
            },
        })

    def test_ml_sequence(self):
        from pyzm.ml.pipeline import _create_backend

        backend = _create_backend(self._config().models[0])
        assert backend._classifier._config.min_confidence == 0.7

    def test_it_can_run_on_the_gateway(self):
        from pyzm.ml.pipeline import ModelPipeline

        client = MagicMock()
        client.infer.return_value = []
        backend = ModelPipeline(self._config(), gateway_client=client)._make_backend(self._config().models[0])
        assert backend.detect(np.zeros((4, 4, 3), np.uint8)) == []
        client.infer.assert_called_once()
