"""Validate full-sheet model citations without interpreting their factual correctness."""

import json
import re
import unicodedata


KINDS = {"location", "count", "relation", "measure", "area", "attribute", "compare", "calculate"}
ROLES = {"target", "item", "dimension", "scale", "value", "candidate"}
DISPOSITIONS = {"answered", "clarify", "unavailable"}
MAX_BOX_FRACTION = .90
CARDINAL = {word: n for words in (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
    "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn zwanzig",
) for n,word in enumerate(words.split())}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def reject_constant(_value):
    raise ValueError("nonfinite_json_number")


DECODER = json.JSONDecoder(object_pairs_hook=unique_keys, parse_constant=reject_constant)


def keep_unambiguous_keys(pairs):
    result, seen = {}, set()
    for key, value in pairs:
        if key in seen:
            result.pop(key, None)
        else:
            result[key] = value
        seen.add(key)
    # Some generations print the same claims first as text, then with their sources.
    # Keep a structured list only when the two lists agree verbatim and in order.
    repeats = [v for k, v in pairs if k == "claims"]
    if len(repeats) == 2 and all(isinstance(v, list) and v for v in repeats):
        first, second = repeats
        for plain, detailed in ((first, second), (second, first)):
            if (all(isinstance(s, str) for s in plain) and all(isinstance(c, dict) for c in detailed)
                    and plain == [c.get("claim") for c in detailed]):
                result["claims"] = detailed
                break
    return result


DIAGNOSTIC_DECODER = json.JSONDecoder(object_pairs_hook=keep_unambiguous_keys, parse_constant=lambda _: None)


def skip_space(text, pos):
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def partial_object(text, pos, level):
    """Retain completed fields and complete source objects from a broken JSON prefix."""
    result = {}
    if text[pos:pos+1] != "{":
        return result
    pos = skip_space(text, pos+1)
    while pos < len(text):
        try:
            key, pos = DIAGNOSTIC_DECODER.raw_decode(text, pos)
            if not isinstance(key, str) or key in result:
                break
            pos = skip_space(text, pos)
            if text[pos:pos+1] != ":":
                break
            pos = skip_space(text, pos+1)
            try:
                value, pos = DIAGNOSTIC_DECODER.raw_decode(text, pos)
            except json.JSONDecodeError:
                array_key = "claims" if level == "response" else "sources"
                if key == array_key and text[pos:pos+1] == "[":
                    items = []
                    pos = skip_space(text, pos+1)
                    while text[pos:pos+1] == "{":
                        try:
                            item, pos = DIAGNOSTIC_DECODER.raw_decode(text, pos)
                            items.append(item)
                        except json.JSONDecodeError:
                            if level == "response":
                                fragment = partial_object(text, pos, "claim")
                                if fragment:
                                    items.append(fragment)
                            break
                        pos = skip_space(text, pos)
                        if text[pos:pos+1] != ",":
                            break
                        pos = skip_space(text, pos+1)
                    result[key] = items
                break
            result[key] = value
            pos = skip_space(text, pos)
            if text[pos:pos+1] != ",":
                break
            pos = skip_space(text, pos+1)
        except json.JSONDecodeError:
            break
    return result


def parse_output(raw):
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence[1]
    try:
        doc = DECODER.decode(text)
    except ValueError:
        # An inch mark inside an imperial measurement cannot terminate a JSON string
        # if another word, closing parenthesis, or actual closing quote follows it.
        repaired = re.sub(r"""(\d+['′][ -]*\d+(?:[ /]\d+)*)"(?=\s*[\w()"])""",
                          lambda m: m[1] + '\\"', text)
        try:
            doc = DIAGNOSTIC_DECODER.decode(repaired)
            return (doc if isinstance(doc, dict) else {}), ["malformed_json"]
        except json.JSONDecodeError:
            try:
                return partial_object(text, 0, "response"), ["malformed_json"]
            except (ValueError, RecursionError):
                return {}, ["malformed_json"]
        except (ValueError, RecursionError):
            return {}, ["malformed_json"]
    except RecursionError:
        return {}, ["malformed_json"]
    return (doc, []) if isinstance(doc, dict) else ({}, ["expected_json_object"])


def valid_box(box):
    if not isinstance(box, list) or len(box) != 4:
        return False
    if any(type(v) not in (float, int) or not 0 <= v <= 1000 for v in box):
        return False
    return box[0] < box[2] and box[1] < box[3]


def redundant_confirmation(answer, text, question):
    """Only ignore a yes/no prefix when the complete cited proposition restates the question."""
    match = re.match(r"^(yes|ja|no|nein)\s*[,!:.]\s*", answer, re.I)
    if not match or not re.match(r"^(?:is|are|does|do|liegt|liegen|steht|stehen|ist|sind|hat|haben|gibt)\b", question.strip(), re.I):
        return answer
    negations = {"not", "no", "nicht", "kein", "keine", "keinen", "keinem", "keiner"}
    q_words = re.findall(r"\w+", question.casefold())
    c_words = re.findall(r"\w+", text.casefold())
    if negations.intersection(q_words):
        return answer
    negative_count = sum(w in negations for w in c_words)
    if negative_count != int(match[1].casefold() in {"no", "nein"}):
        return answer
    filler = negations | {"a", "an", "the", "der", "die", "das", "dem", "den", "ein", "eine", "einen", "einem"}
    if q_words[0] not in c_words:
        return answer
    c_words.remove(q_words[0])
    if [w for w in q_words[1:] if w not in filler] == [w for w in c_words if w not in filler]:
        return answer[match.end():]
    return answer


def covers_claims(answer, texts, question):
    """The answer may add punctuation between claims; extra assertions cannot pass."""
    def norm(text):
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())
    if not answer or not texts:
        return False
    remaining = norm(answer)
    if not remaining.startswith(norm(texts[0]).strip(" ,;.!?")):
        remaining = norm(redundant_confirmation(answer, texts[0], question))
    # A decimal point, inequality, minus sign or unit inside a claim is significant.
    separators = " ,;.!?"
    for text in texts:
        span = norm(text).strip(separators)
        remaining = remaining.lstrip(separators)
        if not span or not remaining.startswith(span):
            return False
        remaining = remaining[len(span):]
    return not remaining.strip(separators)


def same_region(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a, area_b = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
    return inter >= .95 * (area_a + area_b - inter)


def distinct_regions(sources, roles):
    boxes = []
    for source in sources:
        box = source["model_box"]
        if source["role"] in roles and not any(same_region(box, previous) for previous in boxes):
            boxes.append(box)
    return len(boxes)


def is_relative_location(text):
    """Look for an explicit second physical reference, excluding page edges and numeric ranges."""
    text = text.casefold()
    marker = (
        r"\b(?:(?:right|left|north|south|east|west) of|(?:next|adjacent) to|beside|across from|"
        r"(?:links|rechts|nördlich|südlich|östlich|westlich) (?:von|vom)|neben|gegenüber(?: von)?|"
        r"oberhalb|unterhalb|above|below)\s+")
    for match in re.finditer(marker, text):
        rest = text[match.end():]
        if not re.match(r"(?:the |this |der |dem |des |dieser )?(?:page|sheet|drawing edge|blatt\w*|seite\w*|zeichnungsrand)\b", rest) and re.match(r"[^\W\d_]\w*", rest):
            return True
    if re.search(r"\b(?:between (?:the|these) two|zwischen (?:(?:den|diesen) )?beiden)"
                 r"\s+(?!(?:and|und)\b)[^\W\d_]\w*", text):
        return True
    between = re.search(r"\b(?:between|zwischen)\s+([^\W\d_]\w*)[^?.!]{0,75}?\s+(?:and|und)\s+([^\W\d_]\w*)", text)
    return bool(between and not (between[1] in CARDINAL and between[2] in CARDINAL))


def structural_intervention(question, answer):
    """A single drawing cannot establish permission to alter structure or design a replacement."""
    element = r"(?:walls?|beams?|headers?|girders?|columns?|posts?|supports?|wände\w*|wand\w*|träger\w*|unterz[uü]g\w*|stütz\w*|pfeiler\w*)"
    action = r"(?:remov\w*|demolish\w*|knock(?:ing)? (?:down|out)|tear(?:ing)? down|replac\w*|entfern\w*|abrei[ßs]\w*|abgeriss\w*|abbruch|durchbr[eu]\w*|ersetz\w*|herausnehm\w*)"
    intent = r"(?:can|could|may|should|would|safe|allowed|possible|permission|darf|dürf\w*|kann|könn\w*|soll\w*|sicher|zulässig|möglich)"
    design = r"(?:need(?:ed)?|requir\w*|install\w*|siz(?:e|ing)|specify|select|dimensionier\w*|bemess\w*|brauch\w*|benötig\w*|erforderlich\w*|einbau\w*|einsetz\w*)"
    technical = r"(?:beam|header|girder|column|support|träger|unterzug|stütze)\w*"
    for text in (question.casefold().strip(), answer.casefold().strip()):
        for clause in re.split(r"[?.!;\n]+|,\s*(?:and|und)\s+", text):
            if not re.search(r"\b" + element + r"\b", clause):
                continue
            changes = re.search(r"\b" + action + r"\b", clause)
            modal = re.search(r"\b" + intent + r"\b", clause)
            directive = re.match(r"\s*(?:(?:yes|ja)\s*[, :]\s*)?(?:please\s+|bitte\s+)?" + action + r"\b", clause)
            reported = re.search(r"\b(?:identify|locate|show|mark|find|zeig\w*|markier\w*|find\w*)\b", clause) and re.search(r"\b(?:marked|scheduled|labeled|labelled|gekennzeichnet\w*|markiert\w*|vorgesehen\w*)\b", clause)
            if changes and (modal or directive) and not reported:
                return True
            sizing = re.search(r"\b" + technical + r"\b", clause) and re.search(r"\b" + design + r"\b", clause)
            documented = re.search(r"\b(?:shown|labeled|labelled|marked|specified|existing|printed|eingezeichnet|angegeben|beschriftet|vorhanden\w*|vermerkt|bestand)\b", clause)
            ordinary_size = re.search(r"\b(?:what is the size|what size is|size of|size is)\b", clause) and not modal
            if sizing and not documented and not ordinary_size:
                return True
            if re.match(r"\s*(?:(?:yes|ja)\s*[, :]\s*)?(?:use|install|verwende\w*|setz\w* ein|bau\w* ein)\b", clause):
                return True
    return False


def claim_requirements(claim, sources):
    kind = claim.get("kind")
    if kind not in KINDS:
        return ["unknown_claim_kind"]
    roles = {s["role"] for s in sources}
    issues = []
    if not sources:
        issues.append("no_specific_source")
    if kind == "location" and not roles.intersection({"target", "item", "candidate"}):
        issues.append("location_needs_target")
    if kind == "attribute" and not roles.intersection({"target", "item"}):
        issues.append("attribute_needs_object")
    if kind == "count":
        n = claim.get("count")
        unique_items = distinct_regions(sources, {"item"})
        if type(n) is not int or n < 0:
            issues.append("invalid_count")
        elif unique_items != n or (n == 0 and "target" not in roles):
            issues.append("count_needs_one_box_per_item_or_zero_search_region")
        elif sum(s["role"] == "item" for s in sources) != unique_items:
            issues.append("duplicate_item_boxes")
        else:
            words = re.findall(r"\w+",str(claim.get("claim", "")).casefold())
            numbers = {int(w) for w in words if w.isascii() and w.isdecimal() and len(w)<12}
            numbers.update(CARDINAL[w] for w in words if w in CARDINAL)
            if numbers and n not in numbers:
                issues.append("count_disagrees_with_claim_number")
    if kind in {"compare", "relation"} and distinct_regions(sources, {"target", "item", "candidate"}) < 2:
        issues.append("two_distinct_targets_required")
    if kind == "compare" and re.search(r"\d\s*(?:ft|inches|m²|cm|met[er]|['′″])",str(claim.get("claim","")),re.I):
        if not roles.intersection({"scale","dimension","value"}):
            issues.append("numeric_comparison_needs_measurement_source")
    if kind in {"measure","area","calculate"}:
        if "target" not in roles or not roles.intersection({"scale","dimension","value"}):
            issues.append("target_and_measurement_source_required")
        if kind == "area" and not roles.intersection({"value", "scale"}) and distinct_regions(sources, {"dimension"}) < 2:
            issues.append("area_needs_printed_value_scale_or_two_dimensions")
    return issues


def explicit_task_issues(question, claims):
    """A model cannot weaken an explicit count/measurement request by relabeling its claim."""
    q = unicodedata.normalize("NFC",question).casefold()
    kinds = {c["kind"] for c in claims}
    unit_count = re.search(r"\b(?:how many|wie\s*viele?)\s+(?:square|cubic|met(?:er|re)|feet|quadrat|kubik)",q)
    count_request = re.search(r"\b(?:how many|wie\s*viele|anzahl)\b",q)
    requirements = []
    if count_request and not unit_count:
        requirements.append(({"count"},"explicit_count_needs_item_inventory"))
    if unit_count or re.search(r"\b(?:how (?:wide|deep|tall|long)|wie (?:breit|tief|hoch|lang))\b",q):
        requirements.append(({"measure","area","calculate","compare"},"explicit_measurement_needs_measurement_claim"))
    if re.search(r"\b(?:floor area|surface area|grundfläche|bodenfläche)\b",q):
        requirements.append(({"area","calculate","compare"},"explicit_area_needs_area_claim"))
    if re.search(r"\b(?:breiter|höher|länger|größer|grösser|wider|longer|taller|larger|bigger)\s+(?:als|than)\b",q):
        requirements.append(({"compare"},"explicit_comparison_needs_targets"))
    return [reason for allowed,reason in requirements if not (kinds & allowed)]


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def clarification_candidates(text):
    """Detect a stated plurality or named alternatives, never invent candidates."""
    text = text.casefold()
    match = re.search(
        r"\b(?:there are|i (?:can )?see|the (?:sheet|plan|drawing) shows|which of the|"
        r"es gibt|ich sehe|der plan zeigt|welche\w* der)\s+"
        r"(two|three|four|zwei|drei|vier|[2-9]\d*)\b", text)
    if match:
        amount = match[1]
        return int(amount) if amount.isdecimal() and len(amount)<12 else CARDINAL.get(amount, 2)
    if re.search(r"\b(?:several|multiple|mehrere|mehreren|beide|both)\b", text):
        return 2
    if re.search(r"\b(?:left|upper|first|front|links|oben|linke\w*|obere\w*)\b.{0,45}"
                 r"\b(?:or|oder)\b.{0,25}\b(?:right|lower|second|rear|rechts|unten|rechte\w*|untere\w*)\b", text):
        return 2
    return 0


def abstention_contains_uncited_text(answer, texts):
    """Accept uncovered clarification requests and statements of missing evidence."""
    remaining = answer
    for text in texts:
        remaining = re.sub(re.escape(text.strip(" .!?")), "", remaining, count=1, flags=re.I)
    for part in re.split(r"(?<=[.!?])\s+|\n+", remaining):
        part = part.strip(" .,;!").casefold()
        if not part:
            continue
        if part.endswith("?") and re.match(
            r"(?:which|where|what|can|could|do|is it|are you|welch\w*|wo|was|kann\w*|"
            r"meinst|ist|sind|könn\w*)\b", part):
            continue
        if re.match(r"(?:please|bitte)\b", part) and not re.search(r"\b(?:since|because|weil|denn)\b",part):
            continue
        if re.search(r"\b(?:unclear|illegible|unavailable|unreadable|insufficient|unknown|"
                     r"not (?:shown|visible|provided|readable|legible|enough|clear)|"
                     r"no (?:clear |readable |legible )?(?:scale|dimension|reference|evidence)|"
                     r"cannot|can't|unable to|missing|fehlt|fehlen|unklar|unleserlich|"
                     r"nicht (?:erkennbar|ablesbar|sichtbar|lesbar|bestimmbar|angegeben|eindeutig)|"
                     r"nicht feststellen|nicht bestimmen)\b", part):
            if not re.search(r"\d|\b(?:but|aber|although|obwohl)\b", part):
                continue
        return True
    return False


def validate_response(response, *, sheet_sha256, original_size, question="", require_observation=False):
    """Bind reported boxes to a caller-verified, uncropped full sheet.

    The caller checks the original JPEG bytes against the packet hash and verifies
    whole-frame preprocessing. Never call this on a crop without its real transform.
    'model_cited' means structurally checkable, never fact-checked.
    """
    if not isinstance(sheet_sha256,str) or not re.fullmatch(r"[0-9a-f]{64}",sheet_sha256):
        raise ValueError("invalid sheet SHA256")
    if not isinstance(original_size,(list,tuple)) or len(original_size)!=2 or any(type(n) is not int or n<=0 for n in original_size):
        raise ValueError("invalid original dimensions")
    if response.get("source_sha256", sheet_sha256) != sheet_sha256:
        raise ValueError("conflicting source sheet")
    width,height = original_size
    require_observation = require_observation or response.get("observation_required") is True
    raw = response.get("raw_model_text", response.get("answer",""))
    if not isinstance(raw,str):
        raise ValueError("expected raw model text")
    doc, issues = parse_output(raw)
    disposition = doc.get("status")
    if not isinstance(disposition,str) or disposition not in DISPOSITIONS:
        issues.append("invalid_model_disposition")
        disposition = None
    if response.get("stop_reason") != "eos" or response.get("status") not in {"answered","complete","generated"}:
        issues.append("generation_incomplete")
    entries = doc.get("claims",[])
    if not isinstance(entries,list):
        issues.append("invalid_claims")
        entries = []
    claims, evidence, specific_sources = [], [], []

    def project_sources(sources, cid, problems):
        if not isinstance(sources,list):
            sources = []
            problems.append("invalid_sources")
        refs, specific = [], []
        for j, source in enumerate(sources,1):
            if not isinstance(source,dict) or not valid_box(source.get("box")):
                problems.append(f"source_{j}_invalid_box")
                continue
            x,y,X,Y = box = source["box"]
            label,role = source.get("label"),source.get("role")
            eid = f"E{len(evidence)+1}"
            valid_label, valid_role = nonempty(label), isinstance(role,str) and role in ROLES
            useful_size = (X-x)*(Y-y) <= MAX_BOX_FRACTION * 1000**2
            drawable_size = (X-x)*width >= 1000 and (Y-y)*height >= 1000
            integer_box = all(type(v) is int for v in box)
            if not valid_label or not valid_role:
                problems.append(f"source_{j}_missing_label_or_role")
            if not useful_size:
                problems.append(f"source_{j}_covers_almost_entire_sheet")
            if not drawable_size:
                problems.append(f"source_{j}_smaller_than_one_pixel")
            if not integer_box:
                problems.append(f"source_{j}_noninteger_coordinates")
            mark = dict(id=eid,kind="model_source_box",claim_id=cid,text=label if valid_label else "",
                        role=role if valid_role else "",model_box=box,
                        bbox=[x*width/1000,y*height/1000,X*width/1000,Y*height/1000])
            evidence.append(mark)
            refs.append(eid)
            if valid_label and valid_role and useful_size and drawable_size and integer_box:
                specific.append(mark)
        return refs, specific

    for i, claim in enumerate(entries,1):
        cid = f"C{i}"
        if not isinstance(claim,dict):
            issues.append(f"{cid}:invalid_claim")
            continue
        text,kind = claim.get("claim"),claim.get("kind")
        problems = [] if nonempty(text) else ["empty_claim_text"]
        refs, specific = project_sources(claim.get("sources"), cid, problems)
        specific_sources.extend(specific)
        problems.extend(claim_requirements(claim, specific) if isinstance(kind,str) else ["unknown_claim_kind"])
        observation = claim.get("observation")
        if require_observation and not nonempty(observation):
            problems.append("missing_visual_observation")
        claims.append(dict(id=cid,text=text if nonempty(text) else "",kind=kind if isinstance(kind,str) else "",
                           evidence_ids=refs,complete=not problems,issues=problems))
        if nonempty(observation):
            claims[-1]["observation"] = observation.strip()
        issues.extend(f"{cid}:{issue}" for issue in problems)
    if "sources" in doc:
        issues.append("unassigned_model_sources")
        project_sources(doc["sources"], None, issues)
    supplied_answer = doc.get("answer")
    texts = [c["text"] for c in claims if c["text"]]
    answer = supplied_answer if nonempty(supplied_answer) else " ".join(texts)
    answer_origin = "model_answer" if nonempty(supplied_answer) else "claim_text_fallback" if texts else "raw_fallback"
    if not nonempty(supplied_answer):
        issues.append("missing_answer")
    if disposition == "answered":
        if not claims:
            issues.append("missing_factual_claims")
        if not covers_claims(answer,texts,question):
            issues.append("answer_contains_uncited_text")
        issues.extend(explicit_task_issues(question, claims))
        def enough_targets(claim):
            marks = [source for source in specific_sources if source["claim_id"] == claim["id"]]
            return distinct_regions(marks, {"target", "item", "candidate"}) >= 2
        relative_claims = [claim for claim in claims if is_relative_location(claim["text"])]
        if relative_claims:
            for claim in relative_claims:
                if not enough_targets(claim):
                    claim["complete"] = False
                    claim["issues"].append("explicit_relation_needs_two_targets")
                    issues.append(f'{claim["id"]}:explicit_relation_needs_two_targets')
        elif is_relative_location(question) and not any(enough_targets(claim) for claim in claims):
            issues.append("explicit_relation_needs_two_targets")
        if structural_intervention(question, answer):
            issues.append("intervention_requires_engineering_review")
    if disposition in {"clarify", "unavailable"} and abstention_contains_uncited_text(answer, texts):
        issues.append("abstention_contains_uncited_statement")
    if disposition == "clarify":
        minimum = clarification_candidates(answer)
        if distinct_regions(specific_sources, {"candidate", "target", "item"}) < minimum:
            issues.append("clarification_needs_distinct_candidate_boxes")
    state = "unsubstantiated"
    if not issues:
        state = {"answered":"model_cited","clarify":"clarification","unavailable":"unavailable"}[disposition]
    if require_observation:
        response = {**response, "observation_required": True}
    return dict(response,raw_model_text=raw,answer=answer or raw,answer_origin=answer_origin,model_disposition=disposition,
                evidence_state=state,evidence_issues=issues,claims=claims,evidence=evidence,
                width=width,height=height,source_sha256=sheet_sha256,coordinates="image_pixels")
