"""Zone filtering: keep detections whose box intersects a zone.

:mod:`pyzm.ml.filters` re-exports :func:`filter_by_zone`.
Shapely is imported at function level so it remains optional.
"""

from __future__ import annotations

import logging
import re

from pyzm.models.config import ZoneMatchStrategy
from pyzm.models.detection import BBox, Detection
from pyzm.models.zm import HOLE_ZONE_TYPES

logger = logging.getLogger("pyzm.ml")


def _zone_points(zone: dict) -> list:
    """Polygon points of *zone*, accepting either the ``points`` or ``value`` key."""
    return zone.get("points") or zone.get("value", [])


def _zone_shapes(zones: list[dict], image_shape: tuple[int, int], Polygon) -> list[tuple[dict, object]]:
    """Pair each zone that can keep detections with its shape.

    Zones whose ``type`` is in :data:`HOLE_ZONE_TYPES` keep nothing.  Their
    area is cut out of every other zone, and when they are the only zones,
    out of the full image.
    """
    holes = [Polygon(_zone_points(z)) for z in zones if z.get("type") in HOLE_ZONE_TYPES]
    keepers = [z for z in zones if z.get("type") not in HOLE_ZONE_TYPES]
    if not holes:
        return [(z, Polygon(_zone_points(z))) for z in keepers]

    from shapely.ops import unary_union

    def valid(poly):
        # difference() raises on self-intersecting polygons; buffer(0) repairs them
        return poly if poly.is_valid else poly.buffer(0)

    if not keepers:
        h, w = image_shape
        keepers = [{"name": "full_image", "points": [(0, 0), (w, 0), (w, h), (0, h)]}]
    cut = unary_union([valid(p) for p in holes])
    return [(z, valid(Polygon(_zone_points(z))).difference(cut)) for z in keepers]


def _zone_verdict(det: Detection, zone: dict) -> bool:
    """Apply *zone*'s patterns to *det*.  ``True`` keeps the detection.

    Used by the strategies where a single zone decides the outcome:
    ``ignore_pattern`` suppresses, then ``pattern`` (default ``.*``) keeps.
    """
    zone_name = zone.get("name", "unnamed")
    zone_ignore = zone.get("ignore_pattern")
    if zone_ignore and re.match(zone_ignore, det.label):
        logger.debug(
            "filter_by_zone: %s matches ignore_pattern %s of deciding zone %s, suppressing",
            det.label, zone_ignore, zone_name,
        )
        return False

    pattern = zone.get("pattern") or ".*"
    if re.match(pattern, det.label):
        logger.debug(
            "filter_by_zone: %s matches pattern %s of deciding zone %s",
            det.label, pattern, zone_name,
        )
        return True

    logger.debug(
        "filter_by_zone: %s does NOT match pattern %s of deciding zone %s, rejecting",
        det.label, pattern, zone_name,
    )
    return False


def _keep_any_matching(det: Detection, bbox_poly, shapes: list[tuple[dict, object]]) -> bool:
    """Keep as soon as any intersecting zone's pattern matches."""
    for zone, zone_poly in shapes:
        zone_name = zone.get("name", "unnamed")
        if not bbox_poly.intersects(zone_poly):
            logger.debug(
                "filter_by_zone: %s does NOT intersect zone %s",
                det.label, zone_name,
            )
            continue

        # Check ignore_pattern first -- suppress matching labels in this zone
        zone_ignore = zone.get("ignore_pattern")
        if zone_ignore and re.match(zone_ignore, det.label):
            logger.debug(
                "filter_by_zone: %s intersects zone %s and matches ignore_pattern %s, suppressing",
                det.label, zone_name, zone_ignore,
            )
            continue  # try other zones

        # Zone intersects -- now check the pattern
        pattern = zone.get("pattern") or ".*"
        if re.match(pattern, det.label):
            logger.debug(
                "filter_by_zone: %s intersects zone %s and matches pattern %s",
                det.label, zone_name, pattern,
            )
            return True  # matched on first zone is enough

        logger.debug(
            "filter_by_zone: %s intersects zone %s but does NOT match pattern %s",
            det.label, zone_name, pattern,
        )
    return False


def _keep_first_intersecting(det: Detection, bbox_poly, shapes: list[tuple[dict, object]]) -> bool:
    """The first zone the box intersects decides, whether or not it matches."""
    for zone, zone_poly in shapes:
        if not bbox_poly.intersects(zone_poly):
            logger.debug(
                "filter_by_zone: %s does NOT intersect zone %s",
                det.label, zone.get("name", "unnamed"),
            )
            continue
        return _zone_verdict(det, zone)
    return False


def _keep_largest_overlap(det: Detection, bbox_poly, shapes: list[tuple[dict, object]]) -> bool:
    """The zone covering most of the bounding box decides.  Ties go to the
    earlier zone."""
    best_zone: dict | None = None
    best_area = -1.0

    for zone, zone_poly in shapes:
        if not bbox_poly.intersects(zone_poly):
            logger.debug(
                "filter_by_zone: %s does NOT intersect zone %s",
                det.label, zone.get("name", "unnamed"),
            )
            continue
        area = bbox_poly.intersection(zone_poly).area
        if area > best_area:
            best_zone, best_area = zone, area

    if best_zone is None:
        return False

    box_area = bbox_poly.area
    logger.debug(
        "filter_by_zone: zone %s covers most of %s (%.1f%% of the box), it decides",
        best_zone.get("name", "unnamed"), det.label,
        (best_area / box_area * 100) if box_area else 0.0,
    )
    return _zone_verdict(det, best_zone)


_ZONE_STRATEGIES = {
    ZoneMatchStrategy.ANY_MATCHING: _keep_any_matching,
    ZoneMatchStrategy.FIRST_INTERSECTING: _keep_first_intersecting,
    ZoneMatchStrategy.LARGEST_OVERLAP: _keep_largest_overlap,
}


def filter_by_zone(
    detections: list[Detection],
    zones: list[dict],
    image_shape: tuple[int, int],
    strategy: ZoneMatchStrategy | str = ZoneMatchStrategy.ANY_MATCHING,
) -> tuple[list[Detection], list[BBox]]:
    """Keep only detections whose bounding box intersects at least one zone.

    Parameters
    ----------
    detections:
        Raw detections from a backend.
    zones:
        Each zone is a dict-like with ``name`` (str), ``points``
        (list of (x, y) tuples), and optionally ``pattern`` (str | None),
        ``ignore_pattern`` (str | None) and ``type`` (the ZoneMinder zone
        type).  A zone whose type is ``Inactive`` or ``Privacy`` keeps
        nothing; its area is cut out of the other zones (or of the full
        image, if there are no others).  These can be
        :class:`pyzm.models.zm.Zone` objects turned into dicts via
        :meth:`as_dict`, or simple dicts.
    image_shape:
        ``(height, width)`` of the analysed image.
    strategy:
        How to resolve a box that intersects several zones
        (:class:`~pyzm.models.config.ZoneMatchStrategy`):

        ``any_matching`` (default)
            Keep as soon as any intersecting zone's ``pattern`` matches.  A
            zone that rejects the detection does not stop a later zone from
            keeping it.
        ``first_intersecting``
            The first intersecting zone decides, keep or reject.  This is the
            pyzm 0.3.x / ES 6 behaviour.  Order-dependent.
        ``largest_overlap``
            The zone covering the largest share of the bounding box decides.
            Order-independent; ties go to the earlier zone.

        Under the latter two, a rejection -- by ``ignore_pattern`` or by a
        ``pattern`` mismatch -- is final, so an exclusion zone cannot be
        overridden by a zone the box merely clips.

    Returns
    -------
    kept:
        Detections kept by the deciding zone(s).
    error_boxes:
        Bounding boxes of detections that were filtered out.
    """
    # No zones = no filtering, pass everything through.
    if not zones:
        return detections, []

    from shapely.geometry import Polygon  # optional dependency

    keep_fn = _ZONE_STRATEGIES[ZoneMatchStrategy(strategy)]
    shapes = _zone_shapes(zones, image_shape, Polygon)

    kept: list[Detection] = []
    error_boxes: list[BBox] = []

    for det in detections:
        bbox_poly = Polygon(det.bbox.as_polygon_coords())
        if keep_fn(det, bbox_poly, shapes):
            kept.append(det)
        else:
            error_boxes.append(det.bbox)

    return kept, error_boxes
