"""One bounded visual inventory refinement; source facts are revised then queried.

No scalar returned by a vision model can become an answer. Whole-category coverage
requires every tile searched, no unresolved objects and deduplication without conflict.
"""
from __future__ import annotations

import io
from typing import Literal

from PIL import Image
from pydantic import Field

from scene_contracts import Coverage, DrawingScene, Fact, Strict, object_id


class Observation(Strict):
    bbox: list[float] = Field(min_length=4, max_length=4)
    status: Literal['supported', 'uncertain']
    reason: str = Field(min_length=1, max_length=300)


class Inspection(Strict):
    objects: list[Observation] = Field(max_length=100)
    searched_entire_tile: bool
    uncertainty: str = Field(max_length=500)


def tiles(width, height, size=1536, overlap=128):
    def positions(length):
        return list(dict.fromkeys([min(x, max(0, length-size)) for x in range(0, max(1, length-size+1), size-overlap)] + [max(0,length-size)]))
    return [[x,y,min(width,x+size),min(height,y+size)] for y in positions(height) for x in positions(width)]


def iou(a, b):
    intersection = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def refine(scene, page, category, inspect, store, max_tiles=12):
    if category not in {'door','window','toilet','sink','shower','bathtub','stairs'}:
        raise ValueError('Visual refinement requires a supported physical-symbol class')
    regions = tiles(scene.width, scene.height)
    if len(regions) > max_tiles:
        raise ValueError('Drawing requires more than the bounded visual tile budget')
    image = Image.open(io.BytesIO(page.png)).convert('RGB')
    observations, complete, notes = [], True, []
    for index, region in enumerate(regions):
        view = image.crop(region)
        payload = io.BytesIO()
        view.save(payload, format='PNG')
        answer = Inspection.model_validate(inspect(category, payload.getvalue(), index))
        complete &= answer.searched_entire_tile and all(o.status == 'supported' for o in answer.objects) and not answer.uncertainty
        if answer.uncertainty:
            notes.append(answer.uncertainty)
        for obs in answer.objects:
            x0,y0,x1,y1 = obs.bbox
            if not 0 <= x0 < x1 <= 1000 or not 0 <= y0 < y1 <= 1000:
                raise ValueError('Invalid local observation coordinates')
            w,h = view.size
            box = [region[0]+x0*w/1000, region[1]+y0*h/1000, region[0]+x1*w/1000, region[1]+y1*h/1000]
            if obs.status != 'supported':
                continue
            # Any object cut by an internal tile edge needs an intact second view.
            cut = (x0 <= 2 and region[0]>0) or (y0 <= 2 and region[1]>0) or (x1 >= 998 and region[2]<scene.width) or (y1 >= 998 and region[3]<scene.height)
            observations.append((box, obs.reason, cut))
    intact = [(b,r) for b,r,cut in observations if not cut]
    if any(not any(iou(b,other) > .3 for other,_ in intact) for b,_,cut in observations if cut):
        complete = False
        notes.append('An internal crop edge contains an unresolved symbol')
    facts = []
    for box, reason in sorted(intact, key=lambda item: -(item[0][2]-item[0][0])*(item[0][3]-item[0][1])):
        if any(iou(box,f.bbox) >= .5 for f in facts):
            continue
        if any(.05 < iou(box,f.bbox) < .5 for f in facts):
            complete = False
            notes.append('Overlapping observations need duplicate adjudication')
        facts.append(Fact(id=object_id('visual-refinement', category, box), category=category, bbox=box, method='detected', reader='visual-refinement',
                          evidence_ids=['page'], attributes={'visible_cue': reason, 'membership_unresolved': True}))
    revised = scene.model_copy(deep=True)
    revised.revision += 1
    # Replace one class atomically. A failed/partial call never overwrites a scene.
    if not complete:
        raise ValueError('Visual search incomplete: ' + '; '.join(notes or ['unresolved inventory']))
    revised.objects = [o for o in revised.objects if o.category != category] + facts
    revised.coverage = [c for c in revised.coverage if c.category != category] + [Coverage(category=category,status='searched',reader='visual-refinement',reason='Every canonical tile searched; localized objects deduplicated')]
    from scene_readers import assign_membership
    assign_membership(revised)
    revised = DrawingScene.model_validate(revised.model_dump())
    return store.save(revised, expected_revision=scene.revision)
