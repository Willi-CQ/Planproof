"""A small typed query language; quantities and source evidence execute together."""

from __future__ import annotations

import ast
import math
import re
from typing import Literal

from pydantic import Field, model_validator

from scene_contracts import Strict


class Selection(Strict):
    category: str
    ids: list[str] = Field(default_factory=list, max_length=1000)
    label: str | None = None
    number: str | None = None
    within: str | None = None
    outdoor: bool | None = None
    adjacent_to: str | None = None
    opens_to: str | None = None
    normalized_bbox: list[float] | None = Field(default=None,min_length=4,max_length=4)
    exclude_ids: list[str] = Field(default_factory=list, max_length=1000)
    exclude_within: list[str] = Field(default_factory=list, max_length=100)


class Query(Strict):
    operation: Literal["select", "count", "sum", "group", "compare"]
    selection: Selection
    quantity: Literal["m2", "m", "count"] = "count"
    group_by: Literal["category", "label", "parent"] = "category"
    other: Selection | None = None
    text_field: Literal['label','number'] = 'label'
    area_basis: Literal['generic','printed','net','gross','derived','printed_net','printed_gross','derived_net','derived_gross'] = 'generic'
    sum_mode: Literal['single_source','aggregate'] = 'single_source'

    @model_validator(mode='after')
    def quantity_semantics(self):
        if self.area_basis!='generic' and (self.operation!='sum' or self.quantity!='m2'):
            raise ValueError('Area basis requires an area sum query')
        if self.sum_mode!='single_source' and self.operation!='sum':
            raise ValueError('Aggregate mode requires a sum query')
        return self


class QueryPlan(Strict):
    queries: dict[str, Query] = Field(min_length=1, max_length=8)
    formula: str | None = Field(default=None, max_length=300)
    unit: Literal["count", "m2", "m", "ft2", "ft", "text"] = "count"
    assumptions: dict[str, float] = Field(default_factory=dict, max_length=8)
    assumption_units: dict[str, Literal["m2", "m", "count", "ratio"]] = Field(default_factory=dict, max_length=8)
    interpretation: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def names(self):
        if self.assumptions.keys() != self.assumption_units.keys():
            raise ValueError("Every assumption needs an explicit unit")
        if set(self.queries) & set(self.assumptions):
            raise ValueError("Assumptions cannot override computed quantities")
        if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", n) for n in (*self.queries, *self.assumptions)):
            raise ValueError("Invalid variable name")
        return self


class MissingEvidence(ValueError):
    pass


def selected(scene, selection):
    by_id = {o.id: o for o in scene.objects}
    if selection.within and selection.within not in by_id:
        raise MissingEvidence("The requested scope is not recorded on this drawing")
    if not set([*selection.ids,*selection.exclude_ids,*selection.exclude_within]) <= by_id.keys():
        raise MissingEvidence("Unknown object IDs")
    if any(by_id[oid].category != selection.category for oid in selection.ids):
        raise MissingEvidence('Selected object IDs do not match the requested category')
    if selection.outdoor is not None and any(o.category==selection.category and 'outdoor' not in o.attributes for o in scene.objects):
        raise MissingEvidence('Indoor/outdoor membership is incomplete')
    for relation in ('adjacent_to','opens_to'):
        target=getattr(selection,relation)
        if target and (target not in by_id or not any(c.category=='relation:'+relation and c.status=='searched' for c in scene.coverage)):
            raise MissingEvidence('Requested relationship has not been established')

    def within(obj,scope):
        parent = obj.parent
        while parent:
            if parent == scope:
                return True
            parent = by_id[parent].parent
        return False

    result = [o for o in scene.objects if o.category == selection.category
              and (not selection.ids or o.id in selection.ids)
              and (selection.label is None or o.label.casefold() == selection.label.casefold())
              and (selection.number is None or o.number.casefold() == selection.number.casefold())
              and (selection.within is None or within(o,selection.within))
              and o.id not in selection.exclude_ids
              and not any(within(o,scope) for scope in selection.exclude_within)
              and (selection.outdoor is None or o.attributes.get("outdoor") is selection.outdoor)]
    result=[o for o in result if all(getattr(selection,r) is None or getattr(selection,r) in o.relations.get(r,[]) for r in ('adjacent_to','opens_to'))]
    if any(o.attributes.get('evidence_invalidated') for o in result):
        raise MissingEvidence('Source corrections require repair of dependent facts')
    if selection.normalized_bbox:
        box=selection.normalized_bbox
        if not 0<=box[0]<box[2]<=1000 or not 0<=box[1]<box[3]<=1000:
            raise ValueError('Invalid selected source region')
        bounds=[v*(scene.width if i%2==0 else scene.height)/1000 for i,v in enumerate(box)]
        result=[o for o in result if bounds[0]<=o.bbox[0] and bounds[1]<=o.bbox[1] and bounds[2]>=o.bbox[2] and bounds[3]>=o.bbox[3]]
    if any(o.attributes.get("membership_unresolved") for o in result) and (selection.within or selection.exclude_within):
        raise MissingEvidence("Object membership is ambiguous")
    return result


def calculate(expression, values, units=None):
    """No eval, attributes, indexing, strings, powers or arbitrary function calls."""
    nodes = list(ast.walk(ast.parse(expression, mode="eval")))
    if len(nodes) > 100:
        raise ValueError("Formula is too complex")
    allowed = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
               ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
               ast.FloorDiv: lambda a, b: a // b}
    functions = {"ceil": math.ceil, "floor": math.floor, "round": round, "min": min, "max": max, "abs": abs}

    dimensions = {"m": (1, 0), "m2": (2, 0), "count": (0, 1), "ratio": (0, 0)}
    used = set()

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Name) and node.id in values:
            used.add(node.id)
            return values[node.id], dimensions[(units or {}).get(node.id, "ratio")]
        if isinstance(node, ast.Constant) and type(node.value) in (float, int) and node.value in (0, 1):
            return node.value, (0, 0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value, dim = walk(node.operand)
            return (-1 if isinstance(node.op, ast.USub) else 1) * value, dim
        if isinstance(node, ast.BinOp) and type(node.op) in allowed:
            a, ad = walk(node.left)
            b, bd = walk(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if ad != bd:
                    raise ValueError("Cannot add unlike dimensions")
                dim = ad
            elif isinstance(node.op, ast.Mult):
                dim = tuple(x + y for x, y in zip(ad, bd))
            else:
                dim = tuple(x - y for x, y in zip(ad, bd))
            return allowed[type(node.op)](a, b), dim
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions and not node.keywords and 1 <= len(node.args) <= 8:
            args = [walk(a) for a in node.args]
            if len({d for _, d in args}) != 1 or (node.func.id not in ("min", "max") and len(args) != 1):
                raise ValueError("Invalid function arguments or dimensions")
            return functions[node.func.id](*(v for v, _ in args)), args[0][1]
        raise ValueError("Unsupported formula construct")

    out, dim = walk(nodes[0])
    if not set(values) <= used:
        raise ValueError("Every declared quantity must contribute to the formula")
    if not isinstance(out, (float, int)) or not math.isfinite(out) or abs(out) > 1e12:
        raise ValueError("Invalid calculation result")
    return (out, dim) if units is not None else out


def execute(scene, plan, user_assumptions=None, user_assumption_units=None):
    plan = QueryPlan.model_validate(plan if isinstance(plan,dict) else plan.model_dump())
    if scene.conflicts:
        raise MissingEvidence("Scene contains unresolved conflicts: " + "; ".join(scene.conflicts))
    if plan.assumptions != (user_assumptions or {}) or plan.assumption_units != (user_assumption_units or {}):
        raise MissingEvidence("Assumptions must be explicitly supplied by the user")
    values, units, ids, methods, steps = {}, {}, set(), set(), []
    def complete_filters(selection):
        candidates=[o for o in scene.objects if o.category==selection.category and (not selection.ids or o.id in selection.ids)]
        for field in ('label','number'):
            if getattr(selection,field) is not None and any(not getattr(o,field) for o in candidates):
                raise MissingEvidence('The requested attribute has not been established for every candidate: '+field)
    for name, query in plan.queries.items():
        aggregate=query.operation=='sum' and query.sum_mode=='aggregate'
        # A specific recorded object can be read even when the entire class is
        # incomplete. Aggregate/zero counts still require complete search coverage.
        covers = [c for c in scene.coverage if c.category == query.selection.category and c.status == "searched" and c.scope in ("page", query.selection.within)]
        explicit = not aggregate and bool(query.selection.ids or query.selection.number or query.selection.label or query.selection.normalized_bbox) and query.operation in ("sum", "select")
        if not covers and not explicit:
            raise MissingEvidence("This class has not been completely searched: " + query.selection.category)
        if query.operation in ('count','group','compare') or aggregate:
            complete_filters(query.selection)
        objects = selected(scene, query.selection)
        if (query.selection.number or (query.selection.label and explicit) or (query.operation=='sum' and not aggregate)) and len(objects) != 1:
            raise MissingEvidence("The printed room number is absent or ambiguous")
        if (query.selection.within or query.selection.exclude_within) and any(o.category == query.selection.category and o.parent is None for o in scene.objects):
            raise MissingEvidence("Unassigned objects may belong to the requested scope")
        evidence = {o.id for o in objects}
        # Scope is part of the proof, including a zero result. A fixture's box
        # alone does not demonstrate which room/apartment was searched or omitted.
        for selection in (query.selection,query.other if query.operation=='compare' else None):
            if selection is None:
                continue
            scope_ids=([selection.within] if selection.within else [])+selection.exclude_within
            for identifier in scope_ids:
                scope=next((o for o in scene.objects if o.id==identifier),None)
                if scope is None:
                    raise MissingEvidence('The requested scope is not recorded on this drawing')
                evidence.add(scope.id)
                evidence.update(scope.evidence_ids)
        for obj in objects:
            evidence.update(obj.evidence_ids)
            methods.add(obj.method)
        if aggregate and not objects and not evidence:
            evidence.update(o.id for o in scene.objects if o.category=='page')
        if not objects and query.operation in ("sum", "select") and not aggregate:
            raise MissingEvidence("No matching quantity/object exists")
        if query.operation == "sum":
            if any(query.quantity not in o.quantities for o in objects):
                raise MissingEvidence("A selected object's measurement is missing")
            if query.quantity=='m2':
                if any(o.quantities['m2']<0 for o in objects):
                    raise MissingEvidence('A selected area is invalid')
                if query.area_basis!='generic':
                    requested=set(query.area_basis.split('_'))
                    for obj in objects:
                        recorded=obj.attributes.get('area_basis')
                        if recorded not in ('generic','net','gross','derived'):
                            raise MissingEvidence('The requested area basis is not recorded')
                        if ('net' in requested and recorded!='net') or ('gross' in requested and recorded!='gross'):
                            raise MissingEvidence('The recorded area basis does not match the request')
                        if 'printed' in requested and (obj.method!='printed' or recorded=='derived'):
                            raise MissingEvidence('The requested printed area is not a printed source quantity')
                        if 'derived' in requested and (obj.method!='geometry' or recorded not in ('derived','net','gross')):
                            raise MissingEvidence('The requested derived area has no recorded geometric derivation')
            value = sum(o.quantities[query.quantity] for o in objects)
            unit = query.quantity
        elif query.operation == "count":
            value, unit = len(objects), "count"
        elif query.operation == "select":
            if query.text_field=='number' and any(not o.number for o in objects):
                raise MissingEvidence('A selected printed number is missing')
            value, unit = "; ".join(o.number if query.text_field=='number' else o.label or o.number or o.id for o in objects), "text"
        elif query.operation == "group":
            groups = {}
            for obj in objects:
                group = str(getattr(obj, query.group_by) or "unassigned")
                groups[group] = groups.get(group, 0) + 1
            value, unit = "; ".join(f"{k}: {v}" for k, v in sorted(groups.items())), "text"
        else:
            if query.other is None or not any(c.category == query.other.category and c.status == "searched" and c.scope in ("page", query.other.within) for c in scene.coverage):
                raise MissingEvidence("The second comparison set is not covered")
            if (query.other.within or query.other.exclude_within) and any(o.category == query.other.category and o.parent is None for o in scene.objects):
                raise MissingEvidence("The second comparison scope has unassigned objects")
            complete_filters(query.other)
            other = selected(scene, query.other)
            evidence.update(o.id for o in other)
            for obj in other:
                evidence.update(obj.evidence_ids)
            methods.update(o.method for o in other)
            value, unit = len(objects) - len(other), "count"
        values[name], units[name] = value, unit
        ids.update(evidence)
        steps.append({"query": name, "operation": query.operation, "value": value, "unit": unit, "object_ids": sorted(evidence)})
    if len(values) != 1 and not plan.formula:
        raise ValueError("Multiple queries require a formula")
    unit = next(iter(units.values()))
    if plan.formula:
        if any(not isinstance(v, (int, float)) for v in values.values()):
            raise ValueError("Only numeric query results can be combined")
        value, dim = calculate(plan.formula, {**values, **plan.assumptions}, {**units, **plan.assumption_units})
        unit = {(1, 0): "m", (2, 0): "m2", (0, 1): "count", (0, 0): "count"}.get(dim)
        if unit is None:
            raise ValueError("Unsupported result dimension")
    else:
        value = next(iter(values.values()))
    factors = {("m2", "ft2"): 10.76391041671, ("m", "ft"): 3.280839895013}
    if unit != plan.unit:
        if (unit, plan.unit) not in factors:
            raise ValueError("Incompatible output unit")
        value *= factors[(unit, plan.unit)]
        unit = plan.unit
    if unit == "count" and (value != int(value) or (value < 0 and not any(q.operation == "compare" for q in plan.queries.values()))):
        raise ValueError("Counts must be whole, nonnegative quantities")
    if not ids:
        # A zero count cites the searched page scope, rather than inventing an object.
        ids.update(o.id for o in scene.objects if o.category == "page")
    if not ids:
        raise MissingEvidence("No source evidence for the answer")
    if isinstance(value, float):
        value = round(value, 6)
    return {"value": value, "unit": unit, "object_ids": sorted(ids), "steps": steps,
            "method": "estimated" if plan.assumptions else ("detected" if "detected" in methods else "computed"),
            "scene_key": scene.key, "scene_revision": scene.revision, "plan": plan.model_dump()}
