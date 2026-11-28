"""Promote reproducible readings and withhold conclusions unsupported by their sources."""
from fractions import Fraction
from functools import lru_cache
from io import BytesIO
import math
import re
import subprocess

from PIL import Image, ImageOps

from calculation_trace import FT, area_request, length, rectangular_operands
from source_grounding import LocalTextReader, tesseract_executable
from visual_evidence import structural_intervention


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _label(text):
    # A vertical stroke in a printed designation such as NO.1 may be read as I or |.
    text = re.sub(r"\b(no|nr)\s*\.?\s*(?:\|I|I|\|)\b", r"\g<1>1", text, flags=re.I)
    return "".join(re.findall(r"[^\W_]+", text.casefold()))


def _foot_bounds(pair):
    """Lower and upper bounds on the longer side. Never infer an exact inch fraction."""
    sides = re.split(r"[x×]", pair.lower())
    if len(sides) != 2:
        return None
    minimum, upper = [], []
    for side in sides:
        # A hyphen or double prime might be the OCR of a foot mark. Such a side
        # supplies only an upper bound. A visible foot mark is needed for a lower bound.
        match = re.fullmatch(r"""\s*(\d{1,3})\s*(['′’"-])(.*?)\s*""", side)
        if not match:
            return None
        if match[2] == '"':
            if match[3].strip():
                return None
        elif length(f"{match[1]}'" + match[3]) is None:
            return None
        feet = int(match[1])
        upper.append(feet + 1)
        minimum.append(feet if match[2] in "'′’" else 0)
    return max(minimum), max(upper)


def _read_numeric_line(image, bbox, executable, metric):
    x, y, X, Y = map(round, bbox)
    margin = max(2, round((Y-y)*.1))
    crop = image.crop((max(0, x-margin), max(0, y-margin), min(image.width, X+margin), min(image.height, Y+margin)))
    crop = ImageOps.expand(crop, border=10, fill=255)
    reads = []
    symbols = "0123456789.,cmxX " if metric else """0123456789-'"/xX """
    for scale in (1., 2., 2.5):
        buf = BytesIO()
        crop.resize((round(crop.width*scale), round(crop.height*scale)), Image.Resampling.BICUBIC).save(buf, "PNG")
        try:
            proc = subprocess.run([executable, "stdin", "stdout", "-l", "eng", "--psm", "7", "-c",
                                   f"tessedit_char_whitelist={symbols}"],
                                  input=buf.getvalue(), capture_output=True, timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if proc.returncode == 0:
            reads.append(proc.stdout.decode("utf-8", errors="replace").strip())
    return reads


def _long_side(reads):
    """Compare repeated OCR readings of the same line. Abstain on competing numeric bounds."""
    metric = []
    for text in reads:
        sides = re.split(r"\s*[x×]\s*", text.casefold())
        if len(sides) == 2 and all(re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:m|cm|mm)", s) for s in sides):
            metric.append(max(length(s) for s in sides))
    if len(metric) >= 2 and len(set(metric)) == 1 and metric[0] > 0:
        return float(metric[0]), float(metric[0]), f"{float(metric[0]):g} m"
    parsed = [p for t in reads if (p := _foot_bounds(t)) is not None]
    if len(parsed) < 2 or len({p[1] for p in parsed}) != 1:
        return None
    top = parsed[0][1]
    # The major foot digits must be visible with a foot prime in two readings.
    if sum(p[0] == top-1 and p[0] > 0 for p in parsed) < 2:
        return None
    return float((top-1)*FT), float(top*FT), f"{top-1}–{top} ft"


def _exact_sides(reads):
    pairs = []
    for reading in reads:
        sides = re.split(r"\s*[x×]\s*", reading.lower())
        if len(sides) == 2:
            values = tuple(length(s) for s in sides)
            if all(v is not None and v > 0 for v in values):
                pairs.append(values)
    return pairs[0] if len(pairs) >= 2 and len(set(pairs)) == 1 else None


def dimension_crop_reader(source, *, sheet_sha256=None):
    """Create one cached reader per original. Accepts a shared LocalTextReader, PIL image, path or bytes."""
    exe = tesseract_executable()
    if not exe or source is None:
        return None
    from_pil = isinstance(source, Image.Image)
    if from_pil:
        temp = BytesIO()
        source.save(temp, "PNG")
        source = temp.getvalue()
    ocr = source if isinstance(source, LocalTextReader) else LocalTextReader(source)
    if not from_pil and sheet_sha256 and ocr.sheet_sha256 != sheet_sha256:
        raise ValueError("Dimension reader uses a different drawing")

    @lru_cache(maxsize=128)
    def read(box, name):
        if not (len(box) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                and 0 <= box[0] < box[2] <= ocr.width and 0 <= box[1] < box[3] <= ocr.height):
            return None
        if (box[2]-box[0])*(box[3]-box[1]) > 2_000_000:
            return None
        names, dimensions = [], []
        for line in ocr.read_crop(box, psm=11) or []:
            text = " ".join(w["text"] for w in line)
            bounds = _union([w["bbox"] for w in line])
            if _label(name) == _label(text):
                names.append(bounds)
            elif re.search(r"[x×]", text, re.I) and re.search(r"\d", text):
                dimensions.append((bounds, text))
        if len(names) != 1:
            return None
        n = names[0]
        height = n[3]-n[1]
        nearby = [(b,t) for b,t in dimensions if -.15*height <= b[1]-n[3] <= height
                  and n[0] <= (b[0]+b[2])/2 <= n[2]]
        if len(nearby) != 1:
            return None
        dim_box, first_reading = nearby[0]
        metric = bool(re.search(r"\d\s*(?:mm|cm|m)(?:\b|(?=[x×]))", first_reading, re.I))
        readings = _read_numeric_line(ocr.image, dim_box, exe, metric)
        value = _long_side(readings)
        if value:
            return {"name": name, "interval": value[:2], "display": value[2], "bbox": _union([n, dim_box]),
                    "sides_m": _exact_sides(readings), "ocr_lines": readings}
        return None

    # The caller supplies named dimension proposals. Actual label and numeric glyphs
    # both have to be found in the original crop.
    def read_mark(mark):
        label = re.fullmatch(r"(.+?)\s+(?:dimensions?|maße|abmessungen)(?:\s+(?:text|label))?\s*",
                             mark.get("text", ""), re.I)
        name = label[1].strip() if label else ""
        if not name and mark.get("role") == "target":
            name = mark.get("text", "").strip()
        if name and "bbox" in mark:
            return read(tuple(mark["bbox"]), name)
        return None
    read_mark.sheet_sha256 = sheet_sha256 if from_pil else ocr.sheet_sha256
    read_mark.size = (ocr.width, ocr.height)
    return read_mark


def _result(status, answer, reason, sources=(), readings=()):
    return {"status": status, "answer": answer, "reason": reason,
            "source_ids": list(sources), "readings": list(readings)}


def _comparison_words(text):
    text = text.casefold()
    # Plans and questions often use different languages for the same room class.
    text = re.sub(r"\b(?:maschinenr(?:aum|äume|äumen)|(?:engine|machine)[ -]rooms?)\b", "engine room", text)
    text = re.sub(r"\b(?:zimmer|räume|raum|rooms)\b", "room", text)
    text = re.sub(r"\b(?:no|nr|number|nummer)\.?\s*(?=\d)", "", text)
    return " ".join(re.findall(r"[^\W_]+", text))


def _asked_for_pair(text, facts):
    """Bind a direct side-length comparison to both named targets or their numbered family."""
    question = _comparison_words(text)
    names = [_comparison_words(f["name"]) for f in facts]
    if not all(names) or names[0] == names[1]:
        return False
    families = [re.fullmatch(r"(.+) (?:[a-z]|\d+[a-z]?)", n) for n in names]
    family = families[0][1] if all(families) and families[0][1] == families[1][1] else None
    comp = r"(?:longer|shorter|länger|kürzer)"
    if family:
        noun = re.escape(family) + "s?"
        if re.fullmatch(fr"which (?:of (?:the|these) two )?{noun} (?:is (?:the )?{comp}|has the {comp} side)", question):
            return True
        if re.fullmatch(fr"welche[rs]? (?:der beiden )?{noun} (?:ist {comp}|hat die längere seite)", question):
            return True
    # When both names occur, accept only wording that compares the objects
    # themselves. Route lengths, wall lengths and travel times require other geometry.
    for name in sorted(names, key=len, reverse=True):
        question, count = re.subn(r"\b"+re.escape(name)+r"\b", "@", question)
        if count != 1:
            return False
    obj = r"(?:(?:the|der|die|das) )?@"
    pair = fr"{obj} (?:or|and|oder|und) {obj}"
    kinds = ["room", "one"]
    if family:
        kinds.append(re.escape(family))
    noun = "(?:"+"|".join(kinds)+")"
    patterns = (
        fr"(?:which(?: {noun})? is|was ist|welche[rs]? {noun} ist) {comp} {pair}",
        fr"(?:(?:which of|welche[rs]? von) )?{pair} (?:is|ist) {comp}",
        fr"(?:(?:is|ist) {obj}|{obj} (?:is|ist)) {comp} (?:than|als) {obj}",
        fr"(?:between|zwischen) {pair} (?:which(?: one)? is|welche[rs]? ist) {comp}",
    )
    return any(re.fullmatch(pattern, question) for pattern in patterns)


def _length_comparison(text, marks, crop_reader, shorter, de):
    ids = [m["id"] for m in marks]
    facts = [crop_reader(m) for m in marks] if crop_reader and len(marks) == 2 else []
    if len(facts) == 2 and all(facts) and _label(facts[0]["name"]) != _label(facts[1]["name"]):
        a, b = facts
        if not _asked_for_pair(text, facts):
            return _result("partial", "Der angefragte Vergleich bleibt offen." if de else "The requested comparison remains open.",
                           ("Die gelesenen Raummaße sind der gefragten Länge und den Vergleichsobjekten nicht eindeutig zugeordnet."
                            if de else "The printed room dimensions do not establish the requested length for those targets."), ids)
        boxes = [a["bbox"], b["bbox"]]
        separate = boxes[0][2] <= boxes[1][0] or boxes[1][2] <= boxes[0][0] or boxes[0][3] <= boxes[1][1] or boxes[1][3] <= boxes[0][1]
        long_index = 0 if a["interval"][0] > b["interval"][1] else 1 if b["interval"][0] > a["interval"][1] else None
        if separate and long_index is not None:
            winner = facts[1-long_index if shorter else long_index]
            readings = [dict(id=f"D{i}", text=f"{f['name']} · {f['display']}", bbox=f["bbox"],
                             role="dimension", origin="local_dimension_ocr", model_source_ids=[mark["id"]],
                             ocr_lines=f["ocr_lines"]) for i, (f,mark) in enumerate(zip(facts,marks),1)]
            label = ("kürzer" if shorter else "länger") if de else ("shorter" if shorter else "longer")
            verb = "ist" if de else "is"
            reason = ("Die unabhängig gelesenen langen Seiten liegen bei " if de else "The long sides read from the printed dimensions are ")
            reason += f"{a['name']} ({a['display']}) " + ("und " if de else "and ") + f"{b['name']} ({b['display']})."
            return _result("derived", f"{winner['name']} {verb} {label}.", reason, ids, readings)
    return _result("partial", "Die Rangfolge bleibt offen." if de else "The order remains unconfirmed.",
                   ("Für beide Objekte brauche ich lesbare und eindeutig zugeordnete Maße derselben Richtung."
                    if de else "Both objects need a readable dimension for the same direction, tied to their labels."), ids)


def _numeric_answer(text):
    # Do not read the superscript or written exponent of a unit as a second value.
    text = re.sub(r"(?:m|ft)\s*(?:\^?2|²)\b", "", text, flags=re.I)
    matches = re.findall(r"(?<!\w)\d[\d.,]*(?!\w)", text)
    if len(matches) != 1:
        return None
    value = matches[0].rstrip(".,")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", value):
        value = value.replace(",", "")
    try:
        return Fraction(value.replace(",", "."))
    except ValueError:
        return None


def _rectangle_reading(question, response, request, crop_reader, de):
    text = question["question"]
    if (not crop_reader or not re.search(r"\b(?:rectang(?:le|ular)|rechteck\w*)\b", text, re.I)
            or re.search(r"\b(?:not|without|minus|subtract\w*|except|kein\w*|ohne|abzüg\w*)\b", text, re.I)):
        return None
    # The user must have named the footprint whose rectangular area is requested.
    # A proposed box on a label elsewhere on the sheet is insufficient.
    target = text + " " + (question.get("context") or {}).get("selection_text", "")
    names = []
    refs = response["claims"][0]["evidence_ids"]
    for mark in response.get("evidence", []):
        if mark["id"] not in refs or mark["role"] not in {"dimension", "target"}:
            continue
        proposed = re.sub(r"\s+(?:dimensions?|maße|abmessungen)(?:\s+(?:text|label))?$", "", mark["text"], flags=re.I)
        if len(proposed) < 2 or not re.search(r"(?<!\w)"+re.escape(proposed)+r"(?!\w)", target, re.I):
            continue
        fact = crop_reader(mark)
        if fact and fact.get("sides_m"):
            names.append((mark, fact))
    if len(names) != 1:
        return None
    mark, fact = names[0]
    unit, factor, rate = request
    a, b = (v/factor for v in fact["sides_m"])
    value = a*b
    def number(v, precision=3):
        s = f"{float(v):.{precision}f}".rstrip("0").rstrip(".")
        return s.replace(".", ",") if de else s
    if rate:
        total = number(value*rate.price, precision=2)
        answer = f"{total} {rate.currency}" if de else f"{rate.currency}{total}"
    else:
        answer = f"{number(value)} {unit}²"
    basis = f"{fact['name']} · {number(a)} {unit} × {number(b)} {unit} ≈ {number(value)} {unit}²"
    if rate:
        basis += f" × {number(rate.price)} {rate.currency}/{unit}² ≈ {answer}"
    reason = ("Für das in der Frage angenommene Rechteck: " if de else "For the rectangle specified in the question: ") + basis + "."
    reading = dict(id="D1", text=f"{fact['name']} · {number(a)} × {number(b)} {unit}", bbox=fact["bbox"],
                   role="dimension", origin="local_dimension_ocr", model_source_ids=[mark["id"]], ocr_lines=fact["ocr_lines"])
    return _result("derived", answer, reason, [mark["id"]], [reading])


def _area_decision(question, response, de, crop_reader):
    text = question["question"]
    request = area_request(text)
    if not request or not request[2]:
        if re.search(r"(?:[$€]|\b(?:costs?|price|preis\w*|kostet|kosten)\b)", text, re.I):
            return _result("partial", "Der Gesamtpreis bleibt offen." if de else "The total cost remains open.",
                           ("Für diese Rechnung brauche ich einen eindeutigen Preis je Flächeneinheit."
                            if de else "This calculation needs one unambiguous price per unit of area."))
        if not request:
            return None
    rectangle = _rectangle_reading(question, response, request, crop_reader, de)
    if rectangle:
        return rectangle
    parts = rectangular_operands(text, response)
    if not parts and response["claims"][0]["kind"] == "calculate" and _numeric_answer(response.get("answer","")) is not None:
        return _result("partial", "Die Rechnung bleibt offen." if de else "The calculation remains open.",
                       ("Die benötigten Ausgangsmaße sind noch keinem eindeutigen Umriss zugeordnet."
                        if de else "The required dimensions still need to be tied to a specific outline."))
    if not parts:
        return None
    unit, operands, rate = parts
    (_, _, a), (_, _, b) = operands
    calculated = a*b*(rate.price if rate else 1)
    quoted = _numeric_answer(response.get("answer", ""))
    ids = list(dict.fromkeys(eid for eid, _, _ in operands))
    approx = bool(re.search(r"\b(?:about|roughly|approximately|ungefähr|etwa|rund)\b", text, re.I))
    # Two distinct operand references and the same pair within the target label
    # support a conditional approximation. Role names alone cannot establish this.
    claim = next(c for c in response["claims"] if c["kind"] in {"calculate","area"})
    names = [e["text"] for e in response["evidence"] if e["id"] in claim["evidence_ids"] and e["role"]=="target"]
    paired = any(all(v.casefold() in name.casefold() for _,v,_ in operands)
                 and re.search(r"\d[^\n]*[x×][^\n]*\d", name, re.I) for name in names)
    if approx and not rate and len(ids)==2 and paired and quoted is not None and abs(quoted-calculated) <= calculated/10:
        labels = " × ".join(label for _,label,_ in operands)
        area = f"{float(calculated):.1f}"
        reason = (f"Mit den vom Modell genannten Maßen {labels} ergibt das Rechteck rund {area.replace('.',',')} {unit}². "
                  "Die Zuordnung beider Seiten zum Raum ist noch zu prüfen." if de else
                  f"Using the proposed dimensions {labels}, a rectangle would cover about {area} {unit}². "
                  "The assignment of both sides to this room still needs checking.")
        return _result("estimate", response["answer"], reason, ids)
    cost = bool(rate)
    conflict = quoted is not None and abs(quoted-calculated) > (calculated/10 if approx else 0)
    if de:
        answer = "Die Kosten sind mit diesen Fundstellen noch offen." if cost else "Die Fläche ist mit diesen Fundstellen noch offen."
        reason = "Für die Rechnung fehlen zwei nachgewiesene, senkrechte Seiten desselben Umrisses."
        if conflict:
            reason += " Die Rechnung mit den vorgeschlagenen Maßen weicht vom Modellwert ab."
    else:
        answer = "These sources do not establish the cost." if cost else "These sources do not establish the area."
        reason = "The calculation needs two verified perpendicular sides of the requested outline."
        if conflict:
            reason += " The proposed dimensions also give a different result from the model answer."
    return _result("partial", answer, reason, ids)


def decide_answer(question, response, *, crop_reader=None):
    """Return a user-facing decision or None when the existing answer path applies."""
    if response.get("status") == "error":
        return None
    expected = response.get("source_sha256")
    if expected and getattr(crop_reader, "sheet_sha256", None) not in (None, expected):
        raise ValueError("Dimension evidence uses a different drawing")
    size = (response.get("width"), response.get("height"))
    if all(size) and getattr(crop_reader, "size", size) != size:
        raise ValueError("Dimension evidence uses a different coordinate frame")
    text = question["question"]
    de = question.get("lang") == "de"
    issues = response.get("evidence_issues", [])
    if "intervention_requires_engineering_review" in issues or structural_intervention(text, response.get("answer", "")):
        return _result("partial",
                       "Für den Umbau fehlt ein Tragwerksnachweis." if de else "A structural assessment is needed for the proposed alteration.",
                       ("Der Grundriss allein belegt weder die Tragfähigkeit noch eine geeignete Trägerabmessung."
                        if de else "The drawing alone does not establish load capacity or the required beam size."))
    claims = response.get("claims", [])
    if response.get("model_disposition") not in (None, "answered"):
        return None
    deictic = re.search(r"\b(?:was ist das für ein\w*|what (?:room|object|space) is (?:this|that)|(?:that|this) (?:support|column|room|object)|(?:diese|jene)[rns]? (?:stütze|säule|raum|objekt))\b", text, re.I)
    relative = re.search(r"\b(?:links oder rechts|rechts oder links|left or right|right or left)\b", text, re.I)
    if not question.get("context") and (deictic or (relative and len(response.get("evidence", [])) < 2)):
        return _result("clarify", "Welche Stelle im Plan meinst du?" if de else "Which spot on the drawing do you mean?",
                       "Bitte markiere das gemeinte Objekt im Plan." if de else "Please mark the object you want to identify.")
    compare = [c for c in claims if c.get("kind") == "compare"]
    if len(claims)==len(compare)==1 and re.search(r"\b(?:longer|shorter|länger|kürzer)\b", text, re.I):
        refs = compare[0]["evidence_ids"]
        marks = [e for e in response["evidence"] if e["id"] in refs and e["role"] == "dimension"]
        if marks:
            return _length_comparison(text, marks, crop_reader, bool(re.search(r"\b(?:shorter|kürzer)\b", text, re.I)), de)
    if len(claims) == len(compare) == 1:
        marks = [e for e in response["evidence"] if e["id"] in compare[0]["evidence_ids"]]
        if len(marks) >= 2 and all(m["role"] == "dimension" and length(m["text"]) is not None for m in marks):
            return _result("partial", "Der Vergleich ist noch offen." if de else "The comparison remains open.",
                           ("Die genannten Maßzahlen müssen den beiden Vergleichsobjekten zugeordnet werden."
                            if de else "The cited dimensions still need to be located on their respective objects."),
                           [m["id"] for m in marks])
    if len(claims) == 1 and claims[0].get("kind") in ("area", "calculate"):
        return _area_decision(question, response, de, crop_reader)
    return None
