"""Versioned source-bound facts. Coverage describes searching, never correctness."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Fact(Strict):
    id: str
    category: str
    bbox: list[float] = Field(min_length=4, max_length=4)
    label: str = ""
    number: str = ""
    parent: str | None = None
    polygon: list[list[float]] = Field(default_factory=list)
    quantities: dict[str, float] = Field(default_factory=dict)
    method: Literal["printed", "vector", "detected", "geometry", "user"]
    reader: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list)
    attributes: dict[str, str | float | bool] = Field(default_factory=dict)
    relations: dict[Literal['adjacent_to','opens_to'], list[str]] = Field(default_factory=dict)


class Coverage(Strict):
    category: str
    status: Literal["searched", "partial", "unavailable"]
    reader: str
    reason: str = ""
    scope: str = "page"


class DrawingScene(Strict):
    schema_version: Literal[1] = 1
    key: str
    revision: int = Field(default=1, ge=1)
    source_sha256: str
    raster_sha256: str
    page_index: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    recipe: dict
    objects: list[Fact] = Field(default_factory=list)
    coverage: list[Coverage] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    seconds: float = Field(default=0, ge=0)
    cost_eur: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def valid(self):
        ids = {o.id for o in self.objects}
        if len(ids) != len(self.objects):
            raise ValueError("Duplicate object IDs")
        for obj in self.objects:
            x0, y0, x1, y1 = obj.bbox
            if not all(math.isfinite(v) for v in obj.bbox) or not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
                raise ValueError("Object is outside its canonical page")
            if obj.parent and obj.parent not in ids:
                raise ValueError("Unknown parent")
            if not set(obj.evidence_ids) <= ids:
                raise ValueError("Unknown evidence IDs")
            if any(not set(targets)<=ids or obj.id in targets for targets in obj.relations.values()):
                raise ValueError('Unknown or self-referential relationship')
            if any(len(p) != 2 or not 0 <= p[0] <= self.width or not 0 <= p[1] <= self.height for p in obj.polygon):
                raise ValueError("Invalid polygon coordinates")
        parents = {o.id: o.parent for o in self.objects}
        for oid in ids:
            seen = set()
            while oid is not None:
                if oid in seen:
                    raise ValueError("Cyclic membership")
                seen.add(oid)
                oid = parents[oid]
        return self

    def inventory(self):
        return {
            "scene_key": self.key, "revision": self.revision,
            "width":self.width,"height":self.height,
            "coverage": [c.model_dump() for c in self.coverage],
            "objects": [{"id": o.id, "category": o.category, "label": o.label,
                         "number": o.number, "parent": o.parent, "quantities": o.quantities,
                         "method": o.method, "bbox":o.bbox,"attributes": o.attributes,"relations":o.relations} for o in self.objects],
            "conflicts": self.conflicts,
        }


def object_id(reader, category, bbox, label=""):
    return "s_" + fingerprint([reader, category, [round(v, 3) for v in bbox], label])[:20]
