"""Show a conditional rectangular-area check using only explicitly labelled operands."""
from fractions import Fraction
import re
from typing import NamedTuple


FT = Fraction(3048, 10000)
NUMBER = r"\d+(?:[.,]\d+)?"
IMPERIAL = re.compile(r"""(\d+)['′]\s*(?:-\s*)?(?:(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)["″])?""")
FEET_INCHES = re.compile(r"(\d+)\s*(?:ft|feet|foot)\s+(?:and\s+)?(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)\s*(?:in|inches|inch)", re.I)
METRIC = re.compile(rf"({NUMBER})\s*(mm|cm|m)\b", re.I)
FEET = re.compile(rf"({NUMBER})\s*(?:ft|feet|foot)\b", re.I)
AREA_UNIT = r"square (?:foot|feet|met(?:er|re)s?)|ft²|sq\.?\s*ft\.?|m²|quadratmeter"
RATE = re.compile(rf"(?:(?P<prefix>\$|€)\s*(?P<price>{NUMBER})|(?P<amount>{NUMBER})\s*(?P<suffix>\$|€|Euro))\s*(?:per|pro|/)\s*(?P<unit>{AREA_UNIT})(?!\w)", re.I)


class AreaRate(NamedTuple):
    currency: str
    price: Fraction
    unit: str


def length(text):
    match = IMPERIAL.fullmatch(text) or FEET_INCHES.fullmatch(text)
    if match:
        try:
            inches = sum(Fraction(part) for part in (match[2] or "0").split())
        except ZeroDivisionError:
            return None
        if inches < 12:
            return (Fraction(match[1])+inches/12)*FT
        return None
    match = METRIC.fullmatch(text)
    if match:
        return Fraction(match[1].replace(",",".")) / {"mm":1000,"cm":100,"m":1}[match[2].lower()]
    match = FEET.fullmatch(text)
    return Fraction(match[1].replace(",","."))*FT if match else None


def display(number):
    return f"{float(number):.3f}".rstrip("0").rstrip(".").replace(".",",")


def area_request(question):
    rates = list(RATE.finditer(question))
    if len(rates)>1:
        return None
    rate = None
    if rates:
        match = rates[0]
        symbol = match["prefix"] or match["suffix"]
        price = Fraction((match["price"] or match["amount"]).replace(",", "."))
        rate = AreaRate("€" if symbol.casefold()=="euro" else symbol, price, match["unit"])
    requested_unit = (rate.unit if rate else question).lower()
    if re.search(r"ft²|square (?:foot|feet)|sq\.?\s*ft",requested_unit):
        unit, factor = "ft",FT
    elif re.search(r"m²|quadratmeter|square met(?:er|re)",requested_unit):
        unit, factor = "m",1
    else:
        return None
    return unit, factor, rate


def rectangular_operands(question, response):
    """Return quoted operands and an optional user-supplied rate, without endorsing the geometry."""
    area_claims = [c for c in response.get("claims",[]) if c.get("kind") in {"calculate","area"}]
    request = area_request(question)
    if len(area_claims)!=1 or not request:
        return None
    unit, factor, rate = request
    linked = area_claims[0].get("evidence_ids",[])
    operands = []
    for ev in response.get("evidence",[]):
        if ev["id"] not in linked or ev.get("role") != "dimension":
            continue
        label = re.sub(r"\s+dimension$", "", ev["text"].rsplit(":",1)[-1].strip(), flags=re.I)
        for part in re.split(r"\s*[×x]\s*",label,flags=re.I):
            value = length(part.strip())
            if value is None or value<=0:
                return None
            operands.append((ev["id"],part.strip(),value/factor))
    if len(operands)!=2:
        return None
    return unit, operands, rate


def area_check(question, response):
    """Show the arithmetic separately from verification of the footprint and operands."""
    parts = rectangular_operands(question, response)
    if not parts:
        return None
    unit, operands, rate = parts
    (_,_,a),(_,_,b) = operands
    area = a*b
    steps = [f"{eid} · {name} ≈ {display(value)} {unit}" for eid,name,value in operands]
    steps.append(f"{display(a)} {unit} × {display(b)} {unit} ≈ {display(area)} {unit}² (mit ungerundeten Seitenlängen berechnet).")
    if rate:
        steps.append(f"Preis aus der Frage: {display(rate.price)} {rate.currency}/{unit}² × Fläche ≈ {display(rate.price*area)} {rate.currency}.")
    return dict(assumption="Falls beide angegebenen Maße die senkrechten Seiten desselben Rechtecks sind. Die Zuordnung zum Objekt und sein Umriss sind am Plan zu prüfen.",
                steps=steps,model_source_ids=list(dict.fromkeys(eid for eid,_,_ in operands)))
