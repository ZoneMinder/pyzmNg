"""ModelPipeline orchestrates the model sequence for a single frame.

It groups models by type (object, face, alpr), runs them in sequence with
the configured match strategy and fallback, applies pre_existing_labels
checks, and runs zone/size/pattern filters.
"""

from __future__ import annotations

import dataclasses
import logging
from collections import defaultdict
from typing import TYPE_CHECKING

from pyzm.ml.backends.base import MLBackend
from pyzm.ml.filters import (
    filter_by_pattern,
    filter_by_size,
    filter_by_zone,
)
from pyzm.models.config import (
    DetectorConfig,
    MatchStrategy,
    ModelConfig,
    ModelFramework,
    ModelType,
    TypeOverrides,
)
from pyzm.models.detection import BBox, Detection, DetectionResult

if TYPE_CHECKING:
    import numpy as np
    from pyzm.models.zm import Zone

logger = logging.getLogger("pyzm.ml")


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------

# Frameworks that cannot do anything without a weights file on disk. A config
# reaching a backend without one is a configuration mistake, not a load failure,
# and the backend's own error ("cannot determine an origin framework") does not
# say so.
_WEIGHTS_REQUIRED_FRAMEWORKS = frozenset({
    ModelFramework.OPENCV,
    ModelFramework.CORAL,
    ModelFramework.FACE_TPU,
    ModelFramework.SPECIESNET,
})


def _detect_scaled(backend: MLBackend, image: "np.ndarray", max_size: int | None) -> list[Detection]:
    """Run *backend* on *image* downscaled to *max_size* wide, boxes in original coordinates."""
    from pyzm.ml.remote import RemoteInferenceBackend

    h, w = image.shape[:2]
    # A gateway model is scaled by the gateway's /infer with its own max_size;
    # in URL mode it never sees this image, so scaling here would double-scale.
    if not max_size or w <= max_size or isinstance(backend, RemoteInferenceBackend):
        return backend.detect(image)
    import cv2

    new_h = round(h * max_size / w)
    logger.debug("%s: max_size %d, resizing %dx%d to %dx%d", backend.name, max_size, w, h, max_size, new_h)
    raw = backend.detect(cv2.resize(image, (max_size, new_h), interpolation=cv2.INTER_AREA))
    fx, fy = w / max_size, h / new_h
    return [
        dataclasses.replace(d, bbox=BBox(
            x1=round(d.bbox.x1 * fx), y1=round(d.bbox.y1 * fy),
            x2=round(d.bbox.x2 * fx), y2=round(d.bbox.y2 * fy),
        ))
        for d in raw
    ]


def _create_backend(model_config: ModelConfig) -> MLBackend:
    """Create the right backend based on the model framework."""
    fw = model_config.framework

    if fw in _WEIGHTS_REQUIRED_FRAMEWORKS and not model_config.weights:
        raise ValueError(
            f"Model {model_config.name or fw.value!r} resolves to framework "
            f"'{fw.value}' with no weights file. If you named it in a plain "
            f"'models' list, that name matched nothing on disk and fell back to "
            f"the defaults (type=object, framework=opencv). Models with no "
            f"weights file of their own -- dlib face recognition, cloud ALPR, "
            f"Rekognition -- must be declared under 'detector_config' with an "
            f"explicit type and framework instead."
        )

    if fw in (ModelFramework.OPENCV, ModelFramework.HOG, ModelFramework.VIRELAI):
        from pyzm.ml.backends.yolo import create_yolo_backend
        return create_yolo_backend(model_config)

    if fw == ModelFramework.CORAL:
        from pyzm.ml.backends.coral import CoralBackend
        return CoralBackend(model_config)

    if fw == ModelFramework.FACE_DLIB:
        from pyzm.ml.backends.face_dlib import FaceDlibBackend
        return FaceDlibBackend(model_config)

    if fw == ModelFramework.FACE_TPU:
        from pyzm.ml.backends.face_tpu import FaceTpuBackend
        return FaceTpuBackend(model_config)

    if fw in (ModelFramework.PLATE_RECOGNIZER, ModelFramework.OPENALPR):
        from pyzm.ml.backends.alpr import AlprBackend
        return AlprBackend(model_config)

    if fw == ModelFramework.REKOGNITION:
        from pyzm.ml.backends.rekognition import RekognitionBackend
        return RekognitionBackend(model_config)

    if fw == ModelFramework.BIRDNET:
        from pyzm.ml.backends.birdnet import BirdnetBackend
        return BirdnetBackend(model_config)

    if fw == ModelFramework.SPECIESNET:
        from pyzm.ml.backends.speciesnet import SpeciesNetBackend
        return SpeciesNetBackend(model_config)

    raise ValueError(f"Unknown model framework: {fw}")


# Frameworks whose inference is compute-heavy and can be offloaded to a remote
# gateway. Cloud/API backends (plate_recognizer, openalpr, aws_rekognition) and
# audio (birdnet) stay client-side: they are network calls or need local data,
# so remoting them adds no benefit and would leak API keys to the gateway.
REMOTE_CAPABLE_FRAMEWORKS = frozenset({
    ModelFramework.OPENCV,
    ModelFramework.HOG,
    ModelFramework.VIRELAI,
    ModelFramework.CORAL,
    ModelFramework.FACE_DLIB,
    ModelFramework.FACE_TPU,
    ModelFramework.SPECIESNET,
})


# ---------------------------------------------------------------------------
# ModelPipeline
# ---------------------------------------------------------------------------

class ModelPipeline:
    """Runs the full detection pipeline for a single image frame.

    The pipeline:

    1. Groups enabled models by :class:`ModelType` (object, face, alpr).
    2. For each type (in config order), runs the model variants in sequence
       applying the configured :class:`MatchStrategy`.
    3. Applies ``pre_existing_labels`` gates between types.
    4. Runs zone, size, and pattern filters on the combined results.
    """

    def __init__(self, detector_config: DetectorConfig, gateway_client=None) -> None:
        self._config = detector_config
        self._gateway_client = gateway_client
        self._backends: list[tuple[ModelConfig, MLBackend]] = []
        self._loaded = False

        # Audio context (set before run() when audio models are in the sequence)
        self._audio_path: str | None = None
        self._audio_week: int = -1
        self._monitor_lat: float = -1.0
        self._monitor_lon: float = -1.0

    def set_audio_context(
        self,
        audio_path: str | None,
        event_week: int = -1,
        monitor_lat: float = -1.0,
        monitor_lon: float = -1.0,
    ) -> None:
        """Set audio file context for BirdNET / audio backends."""
        self._audio_path = audio_path
        self._audio_week = event_week
        self._monitor_lat = monitor_lat
        self._monitor_lon = monitor_lon

    # -- public API -----------------------------------------------------------

    def _make_backend(self, mc: ModelConfig) -> MLBackend:
        """Create a backend for *mc*, routing remote-capable models to the gateway."""
        if self._gateway_client is not None and mc.framework in REMOTE_CAPABLE_FRAMEWORKS:
            from pyzm.ml.remote import RemoteInferenceBackend
            return RemoteInferenceBackend(mc, self._gateway_client)
        return _create_backend(mc)

    def load(self) -> None:
        """Pre-load all enabled backends."""
        if self._loaded:
            return
        for mc in self._config.models:
            if not mc.enabled:
                logger.debug("Skipping disabled model: %s", mc.name or mc.framework)
                continue
            try:
                backend = self._make_backend(mc)
                backend.load()
                self._backends.append((mc, backend))
            except Exception as exc:
                logger.exception("Error loading model %s: %s", mc.name or mc.framework, exc)
        self._loaded = True

    def prepare(self) -> None:
        """Create backend objects without loading weights (lazy mode).

        Each backend will load its own weights on first ``detect()`` call
        thanks to the ``if self._model is None: self.load()`` guard in
        every backend's ``detect()`` method.
        """
        if self._loaded:
            return
        for mc in self._config.models:
            if not mc.enabled:
                continue
            try:
                backend = self._make_backend(mc)
                # Don't call backend.load() — weights load on first detect()
                self._backends.append((mc, backend))
            except Exception as exc:
                logger.exception("Error creating backend for %s: %s", mc.name or mc.framework, exc)
        self._loaded = True

    def run(
        self,
        image: "np.ndarray",
        zones: list["Zone"] | None = None,
        original_shape: tuple[int, int] | None = None,
    ) -> DetectionResult:
        """Run the full pipeline on *image* and return a :class:`DetectionResult`.

        Parameters
        ----------
        image:
            BGR numpy array (OpenCV format).
        zones:
            Optional list of :class:`~pyzm.models.zm.Zone` objects.  If
            ``None``, a full-image zone is used.
        original_shape:
            ``(height, width)`` of the image *before* resizing.  When the
            image was resized for detection, zone polygons (which are in
            original coordinates) need to be rescaled to match.  ``None``
            means no rescaling is needed.
        """
        if not self._loaded:
            self.load()

        import numpy as np  # lazy

        h, w = image.shape[:2]

        # Prepare zone dicts, rescaling polygon points if the image was resized
        zone_dicts: list[dict] = []
        if zones:
            for z in zones:
                points = z.points
                if original_shape and (original_shape[0] != h or original_shape[1] != w):
                    orig_h, orig_w = original_shape
                    xfactor = w / orig_w
                    yfactor = h / orig_h
                    points = [(int(x * xfactor), int(y * yfactor)) for x, y in points]
                zone_dicts.append({
                    "name": z.name, "points": points,
                    "pattern": z.pattern, "ignore_pattern": z.ignore_pattern,
                    "type": z.type,
                })

        # Group backends by model type, preserving order
        type_groups: dict[ModelType, list[tuple[ModelConfig, MLBackend]]] = defaultdict(list)
        for mc, backend in self._backends:
            type_groups[mc.type].append((mc, backend))

        all_detections: list[Detection] = []
        all_error_boxes: list[BBox] = []

        # Track which types have been seen (for ordering by config)
        seen_types: list[ModelType] = []
        for mc in self._config.models:
            if mc.type not in seen_types and mc.enabled:
                seen_types.append(mc.type)

        for mtype in seen_types:
            variants = type_groups.get(mtype, [])
            if not variants:
                continue

            # Pre-existing labels check: if any variant in this type has
            # pre_existing_labels, verify that at least one was already detected.
            type_pre_existing = []
            for mc, _ in variants:
                if mc.pre_existing_labels:
                    type_pre_existing = mc.pre_existing_labels
                    break

            if type_pre_existing:
                existing_labels = [d.label for d in all_detections]
                if not any(lbl in existing_labels for lbl in type_pre_existing):
                    logger.debug(
                        "Skipping %s: pre_existing_labels %s not found in %s",
                        mtype.value, type_pre_existing, existing_labels,
                    )
                    continue

            best_for_type = self._run_model_variants(
                variants, image, zone_dicts, (h, w), mtype,
            )
            all_detections.extend(best_for_type)

        # Apply global pattern filter
        all_detections = filter_by_pattern(all_detections, self._config.pattern)

        # Apply global max_detection_size filter
        all_detections = filter_by_size(all_detections, self._config.max_detection_size, (h, w))

        # Apply zone filtering (returns kept and error_boxes)
        all_detections, all_error_boxes = filter_by_zone(
            all_detections, zone_dicts, (h, w),
            strategy=self._config.zone_match_strategy,
        )

        # Apply past-detection deduplication (per-type with global fallback)
        all_detections = self._filter_past_per_type(all_detections)

        return DetectionResult(
            detections=all_detections,
            image=image,
            image_dimensions={
                "original": original_shape or (h, w),
                "resized": (h, w) if original_shape else None,
            },
            error_boxes=all_error_boxes,
        )

    # -- private helpers ------------------------------------------------------

    def _resolve_type_overrides(self, mtype: ModelType) -> TypeOverrides:
        """Return per-type overrides for *mtype*, falling back to globals."""
        return self._config.type_overrides.get(mtype, TypeOverrides())

    def _filter_past_per_type(self, all_detections: list[Detection]) -> list[Detection]:
        """Apply past-detection filtering — delegates to standalone function."""
        from pyzm.ml.filters import filter_past_per_type
        return filter_past_per_type(all_detections, self._config)

    def _run_model_variants(
        self,
        variants: list[tuple[ModelConfig, MLBackend]],
        image: "np.ndarray",
        zone_dicts: list[dict],
        image_shape: tuple[int, int],
        mtype: ModelType | None = None,
    ) -> list[Detection]:
        """Run model variants for a single type using match_strategy."""
        tov = self._resolve_type_overrides(mtype) if mtype else TypeOverrides()
        strategy = tov.match_strategy if tov.match_strategy is not None else self._config.match_strategy
        best: list[Detection] = []

        for mc, backend in variants:
            # Per-variant pre_existing_labels check
            if mc.pre_existing_labels and best:
                existing = [d.label for d in best]
                if not any(lbl in existing for lbl in mc.pre_existing_labels):
                    logger.debug(
                        "Skipping variant %s: pre_existing_labels not met",
                        backend.name,
                    )
                    continue

            try:
                if mc.type == ModelType.AUDIO:
                    if not self._audio_path:
                        logger.debug("Skipping %s: no audio available", backend.name)
                        continue
                    raw = backend.detect_audio(
                        self._audio_path, self._audio_week,
                        self._monitor_lat, self._monitor_lon,
                    )
                else:
                    raw = _detect_scaled(backend, image, mc.max_size)
                if raw:
                    det_summary = ", ".join(
                        f"{d.label}:{d.confidence:.0%}" for d in raw
                    )
                    logger.debug("%s: %d detections [%s]", backend.name, len(raw), det_summary)
                else:
                    logger.debug("%s: no detections", backend.name)
            except Exception as exc:
                # A gateway transport failure must bubble up so the caller can
                # fall back to local detection (ml_fallback_local).
                from pyzm.ml.remote import (
                    GatewayModelError, GatewayUnreachable, is_frame_fetch_failure,
                )
                from pyzm.zm.auth import redact_secrets
                if isinstance(exc, GatewayUnreachable):
                    raise
                if isinstance(exc, GatewayModelError) and is_frame_fetch_failure(exc):
                    # URL mode: the model is fine, ZM did not serve the frame
                    # (usually a live event not written that far yet).
                    logger.warning(
                        "Gateway could not fetch the frame for %s: %s",
                        backend.name, redact_secrets(exc),
                    )
                    continue
                if isinstance(exc, GatewayModelError):
                    # The gateway ran but can't serve this model (usually it has
                    # no model of that type loaded). One clear line, then skip.
                    logger.warning(
                        "Gateway cannot run %s: %s. Load that model on the "
                        "gateway (pyzm.serve --config), or run it locally.",
                        backend.name, redact_secrets(exc),
                    )
                    continue
                logger.exception("Error running %s", backend.name)
                continue

            # Apply per-model pattern
            raw = filter_by_pattern(raw, mc.pattern)

            # Apply per-model max_detection_size
            raw = filter_by_size(raw, mc.max_detection_size, image_shape)

            if not raw:
                continue

            if strategy == MatchStrategy.FIRST:
                return raw

            if strategy == MatchStrategy.MOST:
                if len(raw) > len(best):
                    best = raw

            elif strategy == MatchStrategy.MOST_UNIQUE:
                if len({d.label for d in raw}) > len({d.label for d in best}):
                    best = raw

            elif strategy == MatchStrategy.UNION:
                best.extend(raw)

        return best
