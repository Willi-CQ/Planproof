"""Same-point ablations for the local room recognition review."""

from functools import lru_cache
from pathlib import Path

from shapely.geometry import Point, Polygon

from junction_room_ml import JunctionRoomML
from room_local_pixels import NativeRoomReader
from room_recognition import RoomRecognition
from room_trace import SheetWalls


@lru_cache(maxsize=1)
def junction_model():
    return JunctionRoomML.from_workspace(Path(__file__).resolve().parents[3])


def junction_factory(image):
    layout = junction_model().infer_layout(image)
    candidates = [[(Polygon(p["polygon"],p["holes"]),p) for p in view.rooms] for view in layout]

    def read(point):
        anchor = Point(point)
        for room_candidates in candidates:
            hit = max((p for shape,p in room_candidates if shape.covers(anchor)),
                      key=lambda p:p["score"],default=None)
            if hit:
                return {"status":"proposal", "polygon":hit["polygon"], "holes":hit["holes"]}
        return {"status":"unresolved", "polygon":None}

    return read


def native_factory(image):
    reader = NativeRoomReader(image)
    return reader.inspect


def fused_factory(image):
    old = SheetWalls(image)
    reader = RoomRecognition(image,junction_model())

    def read(point):
        baseline = old.inspect([(point,"","selection")],[],"en")[0]
        previous = next((m for m in baseline["marks"] if m["kind"] in {"area","outline"}),None)
        return reader.inspect(point,baseline=previous,lang="en")

    return read
