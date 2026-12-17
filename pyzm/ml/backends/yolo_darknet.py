"""Darknet/OpenCV DNN YOLO backend — merged from pyzm.ml.yolo_darknet.

Refs #23
"""

from __future__ import annotations

import logging
import time as _time
from pathlib import Path
from typing import TYPE_CHECKING

from pyzm.ml.backends.yolo import YoloBase, _cv2_version

if TYPE_CHECKING:
    import numpy as np

    from pyzm.models.config import ModelConfig

logger = logging.getLogger("pyzm.ml")


def _cfg_input_size(cfg_path: str | None) -> tuple[int | None, int | None]:
    """Return the ``width`` and ``height`` from the ``[net]`` section of a Darknet .cfg.

    Either value is None when the file can't be read or doesn't set it.
    """
    if not cfg_path:
        return None, None
    try:
        lines = Path(cfg_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        logger.debug("Could not read %s for its input size", cfg_path, exc_info=True)
        return None, None
    size: dict[str, int] = {}
    in_net = False
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if line.startswith("["):
            if in_net:
                break
            in_net = line.lower() == "[net]"
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip().lower(), value.strip()
        if in_net and sep and key in ("width", "height") and value.isdigit():
            size[key] = int(value)
    return size.get("width"), size.get("height")


class YoloDarknet(YoloBase):
    """Darknet/OpenCV DNN backend for legacy YOLO (.weights/.cfg models)."""

    _DEFAULT_DIM = 416

    def __init__(self, config: "ModelConfig") -> None:
        super().__init__(config)
        self._is_get_unconnected_api_list = False
        # A network runs best at the size it was trained for, which its .cfg
        # declares. This matters most for small objects: a model trained at a
        # larger size to detect them loses that when frames are shrunk to the
        # default. Use the .cfg size unless the config sets one; models the
        # gateway discovers on disk never do. Refs #112
        cfg_w, cfg_h = _cfg_input_size(config.config)
        self.model_width = config.model_width or cfg_w or self._DEFAULT_DIM
        self.model_height = config.model_height or cfg_h or self._DEFAULT_DIM

    def _load_model(self) -> None:
        import cv2

        logger.debug('|--------- Loading "%s" model from disk -------------|', self.name)
        cv2_ver = _cv2_version()

        # OpenCV 5 removed the Darknet importer. readNet() would raise a
        # cv2.error that names neither the model nor a working version, so
        # fail here with something the user can act on. ONNX models are
        # unaffected — readNetFromONNX still exists. Refs #70
        if cv2_ver >= (5, 0, 0):
            raise RuntimeError(
                f"{self.name}: OpenCV {cv2.__version__} removed the Darknet "
                f"importer, so '{self._config.weights}' can no longer be loaded. "
                f"Use a 4.x OpenCV (pip install \"opencv-contrib-python<5\"), or "
                f"convert this model to ONNX and run it as YOLOv11 or YOLOv26."
            )

        _t0 = _time.perf_counter()
        self.net = cv2.dnn.readNet(self._config.weights, self._config.config)
        diff_time = f"{(_time.perf_counter() - _t0) * 1000:.2f} ms"

        if cv2_ver >= (4, 5, 4):
            logger.debug(
                "%s: OpenCV >= 4.5.4, fixing getUnconnectedOutLayers() API",
                self.name,
            )
            self._is_get_unconnected_api_list = True

        logger.debug(
            "perf: processor:%s %s initialization (loading %s from disk) took: %s",
            self.processor,
            self.name,
            self._config.weights,
            diff_time,
        )
        self._setup_gpu(cv2_ver)
        self.populate_class_labels()

    def _get_output_layers(self):
        layer_names = self.net.getLayerNames()
        if self._is_get_unconnected_api_list:
            return [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        return [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]

    def _forward_and_parse(self, blob, Width, Height, conf_threshold):
        import numpy as np

        ln = self._get_output_layers()
        self.net.setInput(blob)
        outs = self.net.forward(ln)

        class_ids = []
        confidences = []
        boxes = []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                center_x = int(detection[0] * Width)
                center_y = int(detection[1] * Height)
                w = int(detection[2] * Width)
                h = int(detection[3] * Height)
                x = center_x - w / 2
                y = center_y - h / 2
                class_ids.append(class_id)
                confidences.append(float(confidence))
                boxes.append([x, y, w, h])

        return class_ids, confidences, boxes
