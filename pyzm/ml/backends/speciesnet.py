"""SpeciesNet backend: finds animals in a picture and names the species.

Two ONNX models, both run by OpenCV:

1. MegaDetector, a YOLO model, finds the animals.
2. Google's SpeciesNet classifier names each one from its cut-out.

It returns ordinary detections, such as ``raccoon`` with a box.  An animal the
classifier is not sure about, or that is not on the species list, is ``animal``.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from pyzm.ml.backends.base import MLBackend
from pyzm.ml.backends.yolo import YoloBase, _cv2_version
from pyzm.ml.backends.yolo_onnx import YoloOnnx
from pyzm.models.config import ModelConfig
from pyzm.models.detection import BBox, Detection

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger("pyzm.ml")

#: File names in a model directory; ``pyzm.ml.detector`` finds the pair by them.
CLASSIFIER_FILE = "speciesnet.onnx"
DETECTOR_FILE = "megadetector.onnx"
SPECIES_FILE = "species.txt"

ANIMAL = "animal"
#: Certain enough of the name to use it instead of ``animal``.
SPECIES_MIN_CONFIDENCE = 0.6

# What the classifier calls something that is no animal.  MegaDetector took it
# for one, and the object model next to this one names people and cars.  "blank"
# is not here: the classifier also says that about animals it cannot make out.
_NOT_ANIMAL = {"human": "human", "vehicle": "vehicle"}

#: Used when there is no species file: animals of North America, and kangaroos
#: (with wallabies), which YOLO does not know either.  The classifier
#: knows 2498 labels from all over the world, so without a list it answers with
#: animals that do not live here.
DEFAULT_SPECIES = """\
deer: cervidae
raccoon: procyon
opossum: didelphidae
coyote: coyote
wolf: grey wolf
dog: domestic dog
fox: vulpes, urocyon
bobcat: lynx
cougar: puma
cat: domestic cat
bear: ursidae
skunk: mephitidae
badger: taxidea
otter: lontra
weasel: mustelidae
groundhog: marmota
chipmunk: tamias, neotamias
squirrel: sciuridae
beaver: castor
porcupine: erethizontidae
muskrat: ondatra
mouse: muridae, cricetidae
rabbit: leporidae
armadillo: dasypodidae
hog: suidae
horse: equidae
cow: bos
sheep: ovis
goat: capra
kangaroo: macropodidae
turkey: meleagris species, wild turkey, ocellated turkey
bird: aves
"""


def parse_species(text: str) -> list[tuple[str, set[str]]]:
    """Parse a species list: one ``label: name, name`` per line, ``#`` comments.

    A name is one whole part of SpeciesNet's class text, which reads
    ``class;order;family;genus;species;common name``.  A line without names
    looks for its label.
    """
    species = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        label, _, names = line.partition(":")
        label = label.strip()
        wanted = {n.strip().lower() for n in names.split(",") if n.strip()}
        if not label:
            raise ValueError(f"species list: no label in {line!r}")
        species.append((label, wanted or {label.lower()}))
    if not species:
        raise ValueError("species list is empty")
    return species


def map_classes(classes: list[str], species: list[tuple[str, set[str]]]) -> list[int]:
    """Return for each SpeciesNet class the index of its *species* line, or -1.

    The first line that matches wins, so ``groundhog: marmota`` goes before
    ``squirrel: sciuridae``, the family groundhogs belong to.
    """
    mapping = []
    for text in classes:
        # The labels Google publishes start with an ID.
        parts = {p.strip().lower() for p in text.split(";")} - {""}
        mapping.append(next((i for i, (_, names) in enumerate(species) if names & parts), -1))
    return mapping


class _SpeciesClassifier(YoloBase):
    """The classifier, as a model that finds at most one object: the whole cut-out.

    That way it shares the locking, the GPU setup and the CPU fallback of the
    YOLO models.
    """

    _DEFAULT_DIM = 480

    def _load_model(self) -> None:
        import cv2
        import numpy as np

        names = self._read_class_names()
        if self._config.labels:
            species = parse_species(Path(self._config.labels).read_text(encoding="utf-8"))
        else:
            species = parse_species(DEFAULT_SPECIES)
        species += [(label, {name}) for label, name in _NOT_ANIMAL.items()]
        mapping = map_classes(names, species)
        for i, (label, _) in enumerate(species):
            if i not in mapping and label not in _NOT_ANIMAL:
                logger.warning("%s: SpeciesNet has no class for %r in the species list", self.name, label)

        self.classes = [label for label, _ in species]
        self._mapping = np.array(mapping)
        self.net = cv2.dnn.readNetFromONNX(self._config.weights)
        self._setup_gpu(_cv2_version())

    def _read_class_names(self) -> list[str]:
        import ast

        import onnx

        model = onnx.load(self._config.weights)
        meta = {prop.key: prop.value for prop in model.metadata_props}
        if "names" not in meta:
            raise ValueError(
                f"{self.name}: {self._config.weights} has no class names in its metadata; "
                "make it with scripts/export_speciesnet.py"
            )
        names = ast.literal_eval(meta["names"])
        return [names[i] for i in range(len(names))]

    def _create_blob(self, image: "np.ndarray"):
        import cv2

        # Stretched, not letterboxed: that is how the classifier was trained.
        size = (self.model_width, self.model_height)
        return cv2.dnn.blobFromImage(
            cv2.resize(image, size, interpolation=cv2.INTER_LINEAR), 1 / 255, size, (0, 0, 0), True, crop=False
        )

    def _forward_and_parse(self, blob, Width, Height, conf_threshold):
        import numpy as np

        self.net.setInput(blob)
        scores = np.asarray(self.net.forward()).ravel()
        if len(scores) != len(self._mapping):
            raise ValueError(
                f"{self.name}: the model returned {len(scores)} scores for {len(self._mapping)} class names"
            )
        top = int(scores.argmax())
        listed = self._mapping >= 0
        # "eastern gray squirrel" and "fox squirrel" both count for "squirrel".
        sums = np.bincount(self._mapping[listed], weights=scores[listed], minlength=len(self.classes))
        best = int(sums.argmax())
        logger.debug(
            "%s: best is %s %.2f, SpeciesNet's own top class is #%d %.2f",
            self.name, self.classes[best], sums[best], top, scores[top],
        )
        if sums[best] < conf_threshold:
            return [], [], []
        return [best], [min(float(sums[best]), 1.0)], [[0, 0, Width, Height]]


class SpeciesNetBackend(MLBackend):
    """Finds animals with MegaDetector, names them with SpeciesNet.

    ``weights`` is the classifier, ``config`` the detector and ``labels`` the
    species list.  The last two default to ``megadetector.onnx`` and
    ``species.txt`` next to the classifier; without a list
    :data:`DEFAULT_SPECIES` applies.

    ``min_confidence`` is how sure the detector must be that there is an animal.
    ``options["species_min_confidence"]`` is how sure the classifier must be of
    its name.
    """

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        weights = Path(config.weights or "")
        name = config.name or "SpeciesNet"
        species = config.labels
        if not species and (weights.parent / SPECIES_FILE).is_file():
            species = str(weights.parent / SPECIES_FILE)
        self._detector = YoloOnnx(
            config.model_copy(
                update={
                    "name": f"{name} detector",
                    "weights": config.config or str(weights.parent / DETECTOR_FILE),
                    "config": None,
                    "labels": None,
                }
            )
        )
        self._classifier = _SpeciesClassifier(
            config.model_copy(
                update={
                    "name": f"{name} classifier",
                    "config": None,
                    "labels": species,
                    # The size in the config is the detector's.
                    "model_width": None,
                    "model_height": None,
                    "min_confidence": float(
                        config.options.get("species_min_confidence", SPECIES_MIN_CONFIDENCE)
                    ),
                }
            )
        )

    @property
    def name(self) -> str:
        return self._config.name or "SpeciesNet"

    @property
    def is_loaded(self) -> bool:
        return self._detector.is_loaded and self._classifier.is_loaded

    @property
    def processor(self) -> str:
        """Where inference runs right now: ``cpu`` as soon as one of the two does."""
        both = (self._detector.processor, self._classifier.processor)
        return "cpu" if "cpu" in both else both[0]

    def load(self) -> None:
        # Only what is missing: when the classifier failed, the next frame gets here again.
        # A detector counts as loaded before its classes are read, so ask for those.
        if not self._detector.classes:
            self._detector.load()
        if ANIMAL not in (self._detector.classes or []):
            raise ValueError(
                f"{self.name}: {self._detector._config.weights} has no class {ANIMAL!r}, "
                "so it is not a MegaDetector model"
            )
        if not self._classifier.is_loaded:
            self._classifier.load()

    def detect(self, image: "np.ndarray") -> list[Detection]:
        if not self.is_loaded:
            self.load()

        # pyzm.serve gives a shallow copy of this backend the client's threshold.
        detector = self._detector
        if detector._config.min_confidence != self._config.min_confidence:
            detector = copy.copy(detector)
            detector._config = detector._config.model_copy(
                update={"min_confidence": self._config.min_confidence}
            )

        height, width = image.shape[:2]
        detections = []
        for found in detector.detect(image):
            if found.label != ANIMAL:
                continue
            box = BBox(
                x1=max(0, found.bbox.x1), y1=max(0, found.bbox.y1),
                x2=min(width, found.bbox.x2), y2=min(height, found.bbox.y2),
            )
            if box.x2 <= box.x1 or box.y2 <= box.y1:
                continue
            label, confidence = ANIMAL, found.confidence
            named = self._classifier.detect(image[box.y1:box.y2, box.x1:box.x2])
            if named:
                label, confidence = named[0].label, named[0].confidence
            if label in _NOT_ANIMAL:
                logger.debug("%s: dropping an animal box, it is a %s (%.2f)", self.name, label, confidence)
                continue
            detections.append(
                Detection(
                    label=label, confidence=confidence, bbox=box,
                    model_name=self.name, detection_type="object",
                )
            )
        return detections
