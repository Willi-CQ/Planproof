"""Explain recorded source-validation results without making a new factual judgment."""
import re
from itertools import combinations

from calculation_trace import area_check


MESSAGES = {
    "unassigned_model_sources": "Das Modell hat diese Stellen für die Antwort geliefert. Die Zuordnung zu einer einzelnen Aussage fehlt.",
    "missing_visual_observation": "Das Modell hat das sichtbare Merkmal zu dieser Aussage nicht beschrieben.",
    "malformed_json": "Die Modellausgabe enthält einen JSON-Formatfehler. Eindeutig lesbare Stellen sind eingezeichnet.",
    "expected_json_object": "Die Ausgabe hat kein auswertbares Antwortformular.",
    "invalid_model_disposition": "Die Angabe, ob das Modell antwortet oder nachfragt, ist ungültig.",
    "generation_incomplete": "Die Generierung endete vor dem regulären Abschluss.",
    "invalid_claims": "Die Liste der Einzelaussagen fehlt oder hat ein ungültiges Format.",
    "invalid_claim": "Diese Einzelaussage ist nicht auswertbar.",
    "empty_claim_text": "Der Wortlaut der Einzelaussage fehlt.",
    "invalid_sources": "Die Quellenliste dieser Aussage ist ungültig.",
    "unknown_claim_kind": "Die Art dieser Aussage lässt sich nicht prüfen.",
    "no_specific_source": "Für die Aussage fehlt eine ausreichend lokalisierte, beschriftete Quelle.",
    "location_needs_target": "Für die Ortsangabe fehlt ein markiertes Zielobjekt.",
    "attribute_needs_object": "Für das beschriebene Merkmal fehlt eine Markierung am betreffenden Objekt.",
    "invalid_count": "Die Anzahl fehlt als auswertbare ganze Zahl im Zählprotokoll.",
    "count_needs_one_box_per_item_or_zero_search_region": "Zur genannten Anzahl fehlen passende Einzelmarkierungen oder bei Anzahl null der abgesuchte Bereich.",
    "duplicate_item_boxes": "Mindestens zwei gezählte Objekte verwenden praktisch denselben Bildbereich.",
    "count_disagrees_with_claim_number": "Die Anzahl im Zählprotokoll widerspricht der im Antworttext genannten Zahl.",
    "two_distinct_targets_required": "Für diese Beziehung oder diesen Vergleich fehlen zwei getrennte Zielstellen.",
    "numeric_comparison_needs_measurement_source": "Für den Zahlenvergleich fehlt ein ablesbares Maß, ein Wert oder ein Maßstab.",
    "target_and_measurement_source_required": "Für die Messung sind das Ziel und eine zugehörige Maßangabe oder Skala erforderlich. Mindestens eines davon fehlt.",
    "area_needs_printed_value_scale_or_two_dimensions": "Für die Fläche fehlen ein gedruckter Flächenwert, ein Maßstab oder zwei getrennte Maße.",
    "explicit_count_needs_item_inventory": "Die Frage verlangt eine Zählung. Ein zugeordnetes Verzeichnis der Einzelobjekte fehlt.",
    "explicit_measurement_needs_measurement_claim": "Die Frage verlangt ein Maß. Eine als Messung ausgewiesene Aussage fehlt.",
    "explicit_area_needs_area_claim": "Die Frage verlangt eine Fläche. Eine zugeordnete Flächenangabe oder Berechnung fehlt.",
    "explicit_comparison_needs_targets": "Für den gefragten Vergleich fehlt eine Vergleichsaussage mit zugeordneten Zielen.",
    "missing_answer": "Der ursprüngliche Antworttext fehlt.",
    "missing_factual_claims": "Das Modell hat keine überprüfbaren Einzelaussagen aufgelistet.",
    "answer_contains_uncited_text": "Antworttext und belegte Einzelaussagen stimmen im formalen Textabgleich nicht vollständig überein.",
    "explicit_relation_needs_two_targets": "Die Lagebeziehung verlangt getrennte Bildstellen für beide Objekte.",
    "intervention_requires_engineering_review": "Die markierten Bestandsdetails liefern keinen Tragwerksnachweis für den vorgeschlagenen Eingriff.",
    "abstention_contains_uncited_statement": "Die Antwort zu fehlenden Informationen enthält eine weitere Aussage ohne vollständige Quellenzuordnung.",
    "clarification_needs_distinct_candidate_boxes": "Die Rückfrage nennt mögliche Ziele. Getrennte Markierungen für die Alternativen fehlen.",
}

SOURCE_MESSAGES = {
    "invalid_box": "Der angegebene Rahmen lässt sich auf dem Blatt nicht zeichnen.",
    "missing_label_or_role": "Die Beschreibung oder die Rolle der Quelle fehlt oder ist ungültig.",
    "covers_almost_entire_sheet": "Der Rahmen umfasst fast das ganze Blatt.",
    "smaller_than_one_pixel": "Der Ausschnitt ist im Original kleiner als ein Pixel.",
    "noninteger_coordinates": "Die Koordinaten entsprechen nicht dem vereinbarten ganzzahligen Modellformat.",
}


def describe_issue(issue):
    code = issue.rsplit(":", 1)[-1]
    match = re.fullmatch(r"source_(\d+)_(.+)", code)
    if match and match[2] in SOURCE_MESSAGES:
        return f"Quelle {match[1]} · {SOURCE_MESSAGES[match[2]]}"
    return MESSAGES.get(code, f"Prüfhinweis ({code})")


ROLE_NAMES = {"target": "Ziel", "item": "Einzelstelle", "dimension": "Maßangabe",
              "scale": "Maßstab", "value": "Planangabe", "candidate": "Mögliche Zuordnung"}

READING_CUES = {
    "location": "Vergleiche die markierte Stelle mit der Beschriftung und den umliegenden Raumgrenzen.",
    "relation": "Verfolge die beschriebene Lagebeziehung zwischen den markierten Stellen.",
    "count": "Gehe die Stellen einzeln durch und prüfe, ob jede ein eigenes Objekt zeigt.",
    "measure": "Lies den Wert am markierten Maß ab und verfolge seine Endpunkte bis zum Objekt.",
    "area": "Prüfe, ob sich die angegebenen Maße oder der gedruckte Flächenwert auf den gefragten Raum beziehen.",
    "calculate": "Prüfe die markierten Ausgangswerte und ihre Einheiten.",
    "attribute": "Suche am markierten Objekt nach dem Schriftzug oder Detail, das die Eigenschaft erkennen lässt.",
    "compare": "Vergleiche dasselbe Merkmal an beiden Objekten.",
}


def count_overlap(marks):
    """Report measurable overlap, without assuming the two objects are identical."""
    for a, b in combinations([m for m in marks if m.get("role") == "item" and "bbox" in m], 2):
        x,y,X,Y = a["bbox"]
        u,v,U,V = b["bbox"]
        overlap = max(0,min(X,U)-max(x,u)) * max(0,min(Y,V)-max(y,v))
        fraction = overlap / ((X-x)*(Y-y)+(U-u)*(V-v)-overlap)
        if fraction >= .5:
            return (f"Die Zählmarken {a['id']} und {b['id']} überlappen sich zu {fraction:.0%}. "
                    "Prüfe, ob sie zwei verschiedene Objekte zeigen.")
    return ""


def explain_answer(question, response):
    marks = {m["id"]:m for m in response.get("evidence", [])}
    claims = []
    for claim in response.get("claims", []):
        refs = claim["evidence_ids"]
        sources = [marks[key] for key in refs]
        kind = claim.get("kind")
        cue = READING_CUES.get(kind, "") if sources else ""
        basis = ""
        def citations(group):
            return ", ".join(f"„{m['text']}“ ({m['id']})" for m in group)

        measurements = [m for m in sources if m.get("role") in {"dimension","value","scale"} and m.get("text")]
        if kind == "relation" and re.search(r"\b(?:door\w*|tür\w*)\b", question, re.I):
            openings = [m for m in sources if re.search(r"\b(?:doors?|doorway|opening|shared wall|tür\w*|öffnung|gemeinsame\w* wand)\b",m["text"],re.I)]
            others = [m for m in sources if m not in openings]
            if len(others) == 2 and openings:
                basis = f"Als Bezugspunkte nennt das Modell {citations(others)}. Den Übergang markiert es als {citations(openings)}."
            elif not openings:
                basis = "Das Modell nennt die Räume. Eine eigene Markierung für die Öffnung oder die gemeinsame Wand fehlt."
            cue = "Prüfe an der gemeinsamen Wand, wo Türblatt und Schwenkbogen eingezeichnet sind."
        elif kind == "count":
            total = sum(m.get("role") == "item" for m in sources)
            if total:
                basis = f"Das Modell führt {total} Einzelmarkierung{'en' if total != 1 else ''} für die Zählung an."
            cue = count_overlap(sources) or cue
        elif measurements:
            basis = f"Für die Antwort verweist das Modell auf {citations(measurements)}."
        elif sources and all(m.get("text") for m in sources):
            basis = f"Das Modell ordnet die Aussage {citations(sources)} zu."
        claims.append({"statement":claim["text"], "observation":claim.get("observation", ""),
                       "basis":basis, "cue":cue, "refs":refs})
    issues = list(dict.fromkeys(describe_issue(i) for i in response.get("evidence_issues", [])))
    disposition = response.get("model_disposition")
    if response.get("status") == "error":
        status = "Die Verarbeitung ist fehlgeschlagen."
    elif "intervention_requires_engineering_review" in response.get("evidence_issues", []):
        status = MESSAGES["intervention_requires_engineering_review"]
    elif disposition == "unavailable":
        status = "Das Modell meldet eine fehlende Planangabe."
    elif disposition == "clarify":
        status = "Das Modell braucht eine genauere Angabe."
    elif not marks:
        status = "Zu dieser Antwort liegt keine darstellbare Bildstelle vor."
    else:
        status = ""
    return {"claims":claims, "status":status, "issues":issues, "calculation":area_check(question, response)}
