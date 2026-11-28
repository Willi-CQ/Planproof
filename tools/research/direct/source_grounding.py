"""Read proposed literal sources in the original image and retain their provenance."""
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

from PIL import Image, ImageOps

from text_anchors import checked_hits, literal_candidates
from visual_evidence import CARDINAL


def _literal(text):
    # Keep decimal, fraction and unit punctuation. Only typographic prime variants agree.
    return " ".join(unicodedata.normalize("NFC", text).casefold().translate(
        str.maketrans({"′": "'", "’": "'", "″": '"', "”": '"', "–": "-"})).split())


def _match_text(read, target):
    if re.search(r"\d", target):
        def unit_punctuation(value):
            value = re.sub(r"""\s*(['"\-/:])\s*""", r"\1", value)
            return re.sub(r"(?<=\d)\s+(?=(?:mm|cm|m²|m|ft|in)\b)", "", value)
        return unit_punctuation(_literal(read)) == unit_punctuation(target)
    return _literal(read).strip(".,;:()[]|") == target


def _box_ok(box, width, height):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(n) in (int, float) and math.isfinite(n) for n in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def _same_place(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return overlap >= .6 * smaller


def _dimension_span(image, box):
    """Trace one continuous axis-aligned span with two marked witness-line crossings."""
    try:
        import numpy as np
    except ImportError:
        return None
    pixels = np.asarray(image)
    glyph = min(box[2]-box[0], box[3]-box[1])
    if glyph < 8:
        return None

    def runs(indices, gap=1):
        if not len(indices):
            return []
        return np.split(indices, np.flatnonzero(np.diff(indices) > gap)+1)

    def marker(mask, cx, cy, width):
        # A plain right-angle intersection is insufficient. Seek ink beyond the
        # dimension line and witness in all quadrants (dot), or on one diagonal (tick).
        radius = max(2, round(glyph*.13), width//2+2)
        if cx-2*radius < 0 or cx+2*radius >= mask.shape[1]:
            return None
        def ink(dx, dy):
            return mask[cy+dy-1:cy+dy+2, cx+dx-1:cx+dx+2].mean() >= .44
        if all(ink(sx*radius, sy*radius) for sx in (-1,1) for sy in (-1,1)):
            return "dot"
        for slope in (-1, 1):
            steps = (radius, max(radius+1, round(1.5*radius)))
            if all(ink(sign*r, slope*sign*r) for sign in (-1,1) for r in steps):
                return "tick_up" if slope < 0 else "tick_down"
        return None

    candidates = []
    for vertical in (False, True):
        plane = pixels.T if vertical else pixels
        a, low, b, high = (box[1],box[0],box[3],box[2]) if vertical else box
        mid = (a+b)/2
        half_band = max(5, round(.95*glyph))
        witness = max(5, round(.65*glyph))
        top = max(0, math.floor(low)-half_band-witness-1)
        bottom = min(plane.shape[0], math.ceil(high)+half_band+witness+2)
        mask = plane[top:bottom] < 160
        low -= top
        high -= top
        rows = []
        for cy in range(max(witness+1, math.floor(low)-half_band), min(mask.shape[0]-witness-1, math.ceil(high)+half_band+1)):
            if low <= cy <= high:
                continue
            for segment in runs(np.flatnonzero(mask[cy]), max(1,min(3,round(glyph*.06)))):
                x, X = int(segment[0]), int(segment[-1])
                if (x < a-.5*glyph and X > b+.5*glyph and (X-x) >= max(3*glyph, 1.6*(b-a))
                        and len(segment)/(X-x+1) >= .95):
                    rows.append((cy, x, X))
                    break
        # Adjacent scan lines can belong to the same stroke. Keep its broadest trace.
        bands = []
        for row in rows:
            if not bands or row[0]-bands[-1][-1][0] > 1:
                bands.append([])
            bands[-1].append(row)
        for band in bands:
            cy, x, X = max(band, key=lambda v: v[2]-v[1])
            # Multiple plausible nearby spans, including a nearer unbounded line,
            # make the association ambiguous even if another line has clear endpoints.
            candidates.append(None)
            if len(band) > max(4, .2*glyph):
                continue
            crossings = runs(np.flatnonzero(mask[cy-witness:cy+witness+1, x:X+1].mean(axis=0) >= .93) + x)
            endpoints = []
            for cross in crossings:
                if len(cross) > max(4,.22*glyph):
                    continue
                cx = round((int(cross[0])+int(cross[-1]))/2)
                style = marker(mask,cx,cy,len(cross))
                if style:
                    endpoints.append((cx,style))
            if len(endpoints) != 2 or endpoints[0][1] != endpoints[1][1]:
                continue
            left, right = endpoints[0][0], endpoints[1][0]
            if (max(left-x, X-right) > 1.5*glyph or not left < a <= mid <= b < right
                    or not .3 <= (mid-left)/(right-left) <= .7):
                continue
            line = ([[cy+top,left],[cy+top,right]] if vertical else [[left,cy+top],[right,cy+top]])
            candidates[-1] = {"line":line, "marker_style":endpoints[0][1]}
    if len(candidates) != 1 or candidates[0] is None:
        return None
    span = candidates[0]
    (x,y), (X,Y) = span["line"]
    pad = math.ceil(glyph*.4)
    span["bbox"] = [max(0, min(box[0],x,X)-pad), max(0, min(box[1],y,Y)-pad),
                    min(image.width,max(box[2],x,X)+pad), min(image.height,max(box[3],y,Y)+pad)]
    return span


def _spans(lines, query):
    target = _literal(query)
    hits = []
    for words in lines:
        for start in range(len(words)):
            # Splits at an existing word or punctuation boundary preserve the literal.
            for end in range(start + 1, min(start + len(target.split()) + 4, len(words)) + 1):
                group = words[start:end]
                read = " ".join(w["text"] for w in group)
                if not _match_text(read, target):
                    continue
                boxes = [w["bbox"] for w in group]
                # Two columns can share a Tesseract line. Their words cannot form one label.
                if any(b[0]-a[2] > 1.8*max(a[3]-a[1], b[3]-b[1]) for a, b in zip(boxes, boxes[1:])):
                    continue
                box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
                if not any(_same_place(box, h["bbox"]) for h in hits):
                    hits.append({"text": read, "bbox": box})
                break
    return hits


@lru_cache(maxsize=1)
def tesseract_executable():
    exe = shutil.which("tesseract")
    if not exe and os.name == "nt":
        default = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR/tesseract.exe"
        exe = str(default) if default.is_file() else None
    return exe


class LocalTextReader:
    """One lazily scanned original raster. Share the instance across its questions."""
    def __init__(self, image_bytes_or_path, *, sheet_sha256=None):
        raw = image_bytes_or_path if isinstance(image_bytes_or_path, bytes) else Path(image_bytes_or_path).read_bytes()
        self.sheet_sha256 = sha256(raw).hexdigest()
        if sheet_sha256 is not None and sheet_sha256 != self.sheet_sha256:
            raise ValueError("Local OCR source bytes differ from the requested sheet")
        with Image.open(BytesIO(raw)) as original:
            self.image = original.convert("L")
            if "A" in original.getbands() or "transparency" in original.info:
                self.image = Image.new("L", original.size, 255)
                self.image.paste(original.convert("L"), mask=original.convert("RGBA").getchannel("A"))
        self.width, self.height = self.image.size
        self._crop_cache = {}
        self._lines = None
        self._complete_scan = False

    @staticmethod
    def available():
        return tesseract_executable() is not None

    def _ocr(self, box, psm, *, detailed):
        key = (box, psm, detailed)
        if key in self._crop_cache:
            return self._crop_cache[key]
        exe = tesseract_executable()
        if not exe:
            return None
        x, y, X, Y = box
        crop = self.image.crop(box)
        if not detailed:
            if crop.getextrema()[1]-crop.getextrema()[0] < 4:
                self._crop_cache[key] = []
                return []
            # The tiled PlanProof reader removes long walls and grid lines before sparse OCR.
            try:
                import cv2
                import numpy as np
            except ImportError:
                pass
            else:
                pixels = np.array(crop)
                ink = cv2.inRange(pixels, 0, 185)
                horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,123), np.uint8))
                vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((123,1), np.uint8))
                pixels[(horizontal | vertical) != 0] = 255
                crop = Image.fromarray(pixels)
        factor = min(3., max(1., 1000/max(crop.size))) if detailed else 1.
        scaled = (round(crop.width*factor), round(crop.height*factor))
        if scaled != crop.size:
            crop = crop.resize(scaled, Image.Resampling.LANCZOS)
        pad = 12
        buf = BytesIO()
        ImageOps.expand(crop, pad, fill=255).save(buf, "PNG")
        try:
            proc = subprocess.run([exe, "stdin", "stdout", "-l", "eng", "--psm", str(psm), "tsv"],
                                  input=buf.getvalue(), capture_output=True, timeout=18)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode:
            return None
        lines = defaultdict(list)
        for w in csv.DictReader(proc.stdout.decode("utf-8", "replace").splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
            if w.get("level") != "5" or not w["text"].strip() or float(w["conf"]) < (0 if detailed else 45):
                continue
            left, top, width, height = (int(w[k]) for k in ("left", "top", "width", "height"))
            bbox = [max(x, x+(left-pad)*(X-x)/scaled[0]), max(y, y+(top-pad)*(Y-y)/scaled[1]),
                    min(X, x+(left+width-pad)*(X-x)/scaled[0]), min(Y, y+(top+height-pad)*(Y-y)/scaled[1])]
            if _box_ok(bbox, self.width, self.height):
                lines[w["block_num"], w["par_num"], w["line_num"]].append({"text": w["text"].strip(), "bbox": bbox})
        result = list(lines.values())
        self._crop_cache[key] = result
        return result

    def read_crop(self, bbox, *, psm=6):
        """OCR words grouped by line, in original pixel coordinates."""
        if not _box_ok(bbox, self.width, self.height):
            raise ValueError("OCR crop is outside the source image")
        x, y, X, Y = bbox
        return self._ocr((math.floor(x), math.floor(y), math.ceil(X), math.ceil(Y)), psm, detailed=True) or []

    def locate(self, query):
        """Exact literal occurrences among native-resolution tiled word readings."""
        if self._lines is None:
            self._lines = []
            self._complete_scan = self.available()
            tile, overlap = 1664, 128
            def starts(size):
                last = max(0, size-tile)
                return [*range(0, last, tile-overlap), last]
            for y in starts(self.height):
                for x in starts(self.width):
                    box = (x, y, min(x+tile, self.width), min(y+tile, self.height))
                    lines = self._ocr(box, 11, detailed=False)
                    if lines is None:
                        self._complete_scan = False
                    else:
                        self._lines.extend(lines)
        return _spans(self._lines, query)

    def _read_near(self, query, box, *, tight):
        x, y, X, Y = box
        pad_x, pad_y = (2, 2) if tight else (max(12, .18*(X-x)), max(12, .55*(Y-y)))
        crop = [max(0, x-pad_x), max(0, y-pad_y), min(self.width, X+pad_x), min(self.height, Y+pad_y)]
        # Broad model frames span whole rooms. Tiled OCR covers those cheaply once per page.
        if not tight and (crop[2]-crop[0])*(crop[3]-crop[1]) > 1_500_000:
            return []
        return _spans(self.read_crop(crop, psm=7 if tight else 11), query)

    def for_response(self, response, *, archived=None):
        """Original-pixel reread of archived number hits, or local search for new literals."""
        _check_frame(response, self.sheet_sha256, self.width, self.height)
        if archived:
            _check_frame(archived, self.sheet_sha256, self.width, self.height, key="sheet_sha256")
        queries = _queries(response)
        records = {s["query"].casefold(): s for s in (archived or {}).get("searches", [])}
        old_hits = {h["id"]: h for h in (archived or {}).get("evidence", [])}
        model = {ev["id"]: ev for ev in response.get("evidence", [])}
        result = dict(sheet_sha256=self.sheet_sha256, width=self.width, height=self.height,
                      coordinates="image_pixels", evidence=[], searches=[])
        for query, refs in queries.values():
            previous = records.get(query.casefold())
            if previous and previous["status"] not in {"reader_error", "no_hit"}:
                hits = [dict(old_hits[key]) for key in previous["hit_ids"]]
                state = previous["status"]
            else:
                hits = [dict(h, read_text=h["text"], read_source="local_tesseract_tiles",
                             read_revision=_local_revision()) for h in self.locate(query)]
                for ref in refs:
                    for h in self._read_near(query, model[ref]["bbox"], tight=False):
                        if not any(_same_place(h["bbox"], prior["bbox"]) for prior in hits):
                            hits.append(dict(h, read_text=h["text"], read_source="local_tesseract_crop",
                                             read_revision=_local_revision()))
                state = ("incomplete" if not self._complete_scan else
                         "multiple_hits" if len(hits)>1 else "one_hit" if hits else "no_hit")
            if re.search(r"\d", query):
                for h in hits:
                    if h.get("read_source") == "local_tesseract_crop":
                        continue
                    reread = self._read_near(query, h["bbox"], tight=True)
                    if len(reread) == 1 and _same_place(h["bbox"], reread[0]["bbox"]):
                        h.update(read_text=reread[0]["text"], read_bbox=reread[0]["bbox"],
                                 read_source="local_tesseract_crop", read_revision=_local_revision())
            ids = []
            for h in hits:
                key = f"R{len(result['evidence'])+1}"
                if (state == "one_hit" and h.get("read_source") == "local_tesseract_crop"
                        and h.get("read_text") and any(model[ref]["role"] == "dimension" for ref in refs)):
                    span = _dimension_span(self.image, h.get("read_bbox", h["bbox"]))
                    if span:
                        h = {**h, "dimension_span":span}
                result["evidence"].append({**h, "id": key, "query": query, "model_source_ids": refs})
                ids.append(key)
            result["searches"].append(dict(query=query, model_source_ids=refs, hit_ids=ids, status=state))
        return result


@lru_cache(maxsize=1)
def _local_revision():
    exe = tesseract_executable()
    if not exe:
        return ""
    try:
        result = subprocess.run([exe, "--version"], capture_output=True, timeout=4, check=True)
        return result.stdout.decode("utf-8", "replace").splitlines()[0]
    except (IndexError, OSError, subprocess.SubprocessError):
        return "tesseract (version unavailable)"


def _check_frame(row, digest, width, height, *, key="source_sha256"):
    if (row.get(key), row.get("width"), row.get("height"), row.get("coordinates")) != (
            digest, width, height, "image_pixels"):
        raise ValueError("Text sources and model output refer to different original image frames")


def _queries(response):
    queries = {}
    for ev in response.get("evidence", []):
        if not ev.get("bbox"):
            continue
        for query in literal_candidates(ev.get("text", "")):
            queries.setdefault(query.casefold(), (query, []))[1].append(ev["id"])
    return queries


def prepare_ocr(record, *, packet_sha256, raw_report_sha256):
    """Validate an archive against reader captures, image frames and the generating model run."""
    if not (packet_sha256 and raw_report_sha256 and record.get("packet_sha256") == packet_sha256
            and record.get("applies_to_raw_sha256") == raw_report_sha256):
        raise ValueError("Text search archive belongs to a different packet or model run")
    provenance = record["provenance"]
    endpoint, revision = provenance["endpoint"], provenance["revision"]
    if not (endpoint and revision):
        raise ValueError("Missing OCR reader revision")
    rows = {}
    for row in record["rows"]:
        if (row["id"] in rows or row.get("coordinates") != "image_pixels"
                or not re.fullmatch(r"[0-9a-f]{64}", row["sheet_sha256"])
                or any(type(row[k]) is not int or row[k] <= 0 for k in ("width","height","payload_width","payload_height"))):
            raise ValueError("Invalid text search source frame")
        marks = {m["id"]: m for m in row["evidence"]}
        verified, seen_queries = {}, set()
        for search in row["searches"]:
            query = search["query"]
            key = sha256(json.dumps([endpoint, revision, row["payload_sha256"], query.casefold()]).encode()).hexdigest()
            capture = record["captures"].get(key, {})
            if (query.casefold() in seen_queries or search["capture_id"] != key or capture.get("key") != key
                    or capture.get("revision") != revision or capture.get("payload_sha256") != row["payload_sha256"]):
                raise ValueError("OCR capture identity mismatch")
            seen_queries.add(query.casefold())
            hits, status = checked_hits(capture["http_status"], capture["response"], row, query)
            if status != search["status"] or len(search["hit_ids"]) != len(hits):
                raise ValueError("OCR result differs from original capture")
            for mid, h in zip(search["hit_ids"], hits):
                m = marks.get(mid, {})
                if (mid in verified or m.get("capture_id") != key or m.get("query") != query or m.get("text") != query
                        or any(m.get(k) != h[k] for k in ("bbox", "payload_bbox", "reader_id"))
                        or m.get("model_source_ids") != search["model_source_ids"]):
                    raise ValueError("OCR coordinates or text differ from original capture")
                verified[mid] = {**m, "read_source":"archived_label_search", "read_revision":revision}
                # This API echoes the literal query. Its match may omit punctuation.
                verified[mid].pop("read_text", None)
                verified[mid].pop("read_bbox", None)
                verified[mid].pop("dimension_span", None)
        if len(verified) != len(row["evidence"]):
            raise ValueError("Unattributed OCR source in archive")
        rows[row["id"]] = {**row, "evidence":list(verified.values())}
    return rows


def _stated_count(claim, answer):
    explicit = claim.get("count")
    lead = re.compile(r"^(?:(?:there (?:are|is)|es (?:gibt|sind)|insgesamt|ich sehe|i see)\s+)?"
                      r"(\d{1,8}|[^\W\d_]+)\b", re.I)
    def number(text):
        match = lead.match(text.strip())
        if match:
            word = match[1].casefold()
            return int(word) if word.isdecimal() else CARDINAL.get(word)
        return None
    values = {n for n in (number(answer), number(claim.get("text","")), explicit) if type(n) is int}
    return values.pop() if len(values) == 1 else None


def _already_separate(sources, hits):
    """A word belongs unambiguously in one model frame, and every frame contains one word."""
    occupied = set()
    for m in sources:
        x, y, X, Y = m["bbox"]
        contained = []
        for i, h in enumerate(hits):
            a, b, A, B = h["bbox"]
            if x <= (a+A)/2 <= X and y <= (b+B)/2 <= Y:
                contained.append(i)
        if len(contained) != 1 or contained[0] in occupied:
            return False
        occupied.add(contained[0])
    return len(occupied) == len(hits)


def _asks_for_one_location(question, term):
    """Limit automatic clarification to a direct, unqualified request for one place."""
    noun = r"(?P<noun>[^\W\d_]+(?:[- ][^\W\d_]+){0,3})"
    prompt = re.sub(r"[?.!]+$", "", question.casefold().strip()).strip()
    prefixes = (
        r"(?:wo ist|wo befindet sich) (?:der|die|das|dieser|diese|dieses) ",
        r"zeig(?:e)? (?:mir )?(?:das|den|diesen|dieses) ",
        r"(?:show me|locate|find|where is|where's|can you (?:locate|point out)) (?:the|this|that) ",
    )
    for prefix in prefixes:
        match = re.fullmatch(prefix+noun, prompt)
        if match:
            name = match["noun"]
            if prefix == prefixes[-1] and name.endswith("s"):
                return False
            # A multiword qualifier can resolve repeated names (e.g. "the east studio").
            return " " not in name or _literal(name) == _literal(term)
    return False


def ground_sources(response, ocr_row, *, lang="de", question=None, context=None):
    """Project attributable text anchors. A label count establishes printed occurrences."""
    result = dict(marks=[], primary_ids=[], summary="")
    if not ocr_row:
        return result
    digest, w, h = response.get("source_sha256"), response.get("width"), response.get("height")
    _check_frame(ocr_row, digest, w, h, key="sheet_sha256")
    sources = {m["id"]: m for m in response.get("evidence", [])}
    queries = _queries(response)
    indexed = {m["id"]:m for m in ocr_row["evidence"]}
    english = lang == "en"
    if isinstance(question, dict):
        context = question.get("context") or context
        question = question.get("question")
    notes = []
    for search in ocr_row["searches"]:
        term, refs = search["query"], search["model_source_ids"]
        permitted = queries.get(term.casefold())
        if not permitted or not refs or not set(refs).issubset(permitted[1]):
            raise ValueError("OCR literal is not proposed by its linked model source")
        hits = []
        for hid in search["hit_ids"]:
            hit = indexed[hid]
            box = hit.get("read_bbox", hit["bbox"])
            if (not _box_ok(box, w, h) or hit["query"] != term or hit["model_source_ids"] != refs
                    or not hit.get("read_source") or not hit.get("read_revision")):
                raise ValueError("Invalid OCR hit or missing reader provenance")
            if not any(_same_place(box, prev["bbox"]) for prev in hits):
                hits.append({**hit, "bbox":box})
        if not hits:
            continue
        claims = [c for c in response.get("claims", []) if set(c["evidence_ids"]).intersection(refs)]
        primary_use = "context"
        explicit_answer = response.get("answer", "")
        if (len(claims) == 1 and len(response.get("claims",[])) == 1
                and response.get("model_disposition", "answered") == "answered"
                and search["status"] in ("one_hit", "multiple_hits")):
            claim = claims[0]
            cited = [sources[ref] for ref in claim["evidence_ids"] if ref in sources]
            items = [s for s in cited if s["role"] == "item"]
            answer_values = {_literal(v) for v in literal_candidates(explicit_answer) if re.search(r"\d", v)}
            if (claim["kind"] == "measure" and len(hits) == 1 and re.search(r"\d", term)
                    and any(sources[ref]["role"] in {"dimension","value"} for ref in refs)
                    and answer_values == {_literal(term)} and hits[0].get("read_text")
                    and hits[0]["read_source"] == "local_tesseract_crop"
                    and _match_text(hits[0]["read_text"], _literal(term))):
                primary_use = "printed_value"
                notes.append((f'The original crop reads “{hits[0]["read_text"]}”. Follow its dimension line to check the object.'
                              if english else f'Im Originalausschnitt steht „{hits[0]["read_text"]}“. Die zugehörige Maßlinie zeigt den Objektbezug.'))
            if (claim["kind"] == "count" and not re.search(r"\d", term) and len(items) >= 2
                    and {s["id"] for s in items} == set(refs)
                    and len(hits) == len(items) == _stated_count(claim, explicit_answer)
                    and not _already_separate(items, hits)):
                primary_use = "count_labels"
                label = (f'{len(hits)} separate “{term}” labels are visible.' if english
                         else f'{len(hits)} getrennte Beschriftungen „{term}“ sind sichtbar.')
                notes.append(label + (" Check the surrounding outlines to identify the objects."
                                      if english else " Die umgebenden Konturen zeigen, zu welchen Objekten sie gehören."))
                result["answer"] = label
            if (claim["kind"] == "location" and len(hits) > 1 and not context and isinstance(question, str)
                    and not re.search(r"\d", term) and _asks_for_one_location(question, term)
                    and any(sources[ref]["role"] == "target" and
                            _literal(re.split(r"[(:,]", sources[ref].get("text",""), maxsplit=1)[0]) == _literal(term)
                            for ref in refs)):
                primary_use = "candidate"
                result["status"] = "clarify"
                result["answer"] = (f'Which marked location do you mean? The label “{term}” occurs in {len(hits)} places.'
                                    if english else f'Welche markierte Stelle meinst du? Der Schriftzug „{term}“ steht an {len(hits)} Stellen.')
                notes.append("The crops identify the matching labels." if english else "Die Ausschnitte zeigen die gleichlautenden Beschriftungen.")
        for hit in hits:
            key = f"O{len(result['marks'])+1}"
            role = ({"context":"Label in the drawing","count_labels":"Counted label","printed_value":"Printed dimension","candidate":"Possible label"}
                    if english else {"context":"Beschriftung im Plan","count_labels":"Gezählter Schriftzug","printed_value":"Gedrucktes Maß","candidate":"Mögliche Beschriftung"})[primary_use]
            result["marks"].append(dict(id=key, text=hit.get("read_text", term), bbox=hit["bbox"], role=role,
                                        use=primary_use, origin="ocr", model_source_ids=refs,
                                        claim_ids=[c["id"] for c in claims], read_source=hit["read_source"],
                                        read_revision=hit["read_revision"], sheet_sha256=digest))
            if primary_use != "context":
                result["primary_ids"].append(key)
            if primary_use == "printed_value" and hit.get("dimension_span"):
                span = hit["dimension_span"]
                geometry = "Punkte" if span["marker_style"] == "dot" else "Schrägstriche"
                ends = "dots" if span["marker_style"] == "dot" else "diagonal ticks"
                horizontal = span["line"][0][1] == span["line"][1][1]
                direction = ("horizontal" if horizontal else "vertical") if english else ("waagerechte" if horizontal else "senkrechte")
                line_id = f"L{key[1:]}"
                result["marks"].append(dict(id=line_id, origin="dimension_line", use="dimension_line",
                    text=(f'{hit["read_text"]} · dimension span' if english else f'{hit["read_text"]} · Maßstrecke'),
                    role="Dimension line" if english else "Maßlinie", line=span["line"], bbox=span["bbox"],
                    claim_ids=[c["id"] for c in claims], model_source_ids=refs, sheet_sha256=digest,
                    read_source="dimension_line_pixels", read_revision="axis-witness-markers-v1"))
                result["primary_ids"].append(line_id)
                notes[-1] = (f'The original crop reads “{hit["read_text"]}”. Two {ends} on the witness lines mark the ends of the {direction} span.'
                             if english else f'Im Original steht „{hit["read_text"]}“. Zwei {geometry} an den Hilfslinien begrenzen die {direction} Maßstrecke.')
    if result["marks"] and not notes:
        notes.append("The OCR crops locate printed text for orientation." if english
                     else "Die OCR-Ausschnitte zeigen gefundene Beschriftungen zur Orientierung.")
    result["summary"] = " ".join(dict.fromkeys(notes))
    return result
