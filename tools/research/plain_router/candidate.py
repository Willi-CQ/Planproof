"""Appended to the standalone Kaggle worker by prepare.py."""
import re
import unicodedata

scope_prompt = """A floor plan reader supports showing a room, finding printed words and measuring a room's floor AREA.
Decide whether those skills cover EVERYTHING the user actually asks for. Answer Y or N.
Y = supported, also when the user forgot to name the room. Then we can ask which room.
N = they actually request a price, a linear dimension (width/length/height/distance), safety advice or an engineering assessment.
Beachte Verneinungen. Nur der gewünschte Auftrag zählt. Wie viel Platz, Grundfläche und Raumgröße meinen die Fläche.
Is the cellar big? Y
Wo ist denn der Eingang? Y
Can you show me that? Y
Wie breit ist der Eingang? N
Outline the canteen and estimate the cost of its carpet. N
Keine Länge, nur die Größe vom Schlafzimmer bitte. Y
Show me the bathroom without measuring it. Y
Wie lang läuft man bis zum Ausgang? N
Return one letter."""

action_prompt = """Choose what the user wants to do on a drawing. English and German are equally valid.
A = area. How big, floor space, square units, Platz, Größe, Fläche. If they want both outline and size choose A.
B = location of a named room. Show, circle, cannot find, looking for, wo ist, ich suche.
C = text. They specifically ask where lettering/words are printed, point to a written identifier or inscription.
D = ask which room or label: no particular target was identified and no previous drawing selection exists.
Examples:
Wie viel Platz hab ich im Bad? A
Where did they put the small office? B
Ich kann die Kantine nicht finden. B
Da steht irgendwo 'South' – wo genau? C
Wie groß ist der denn? D
Circle it for me please. D
I need the floor space for the attic and its outline. A
Reply with one option."""

extract_prompt = """Copy only the specific room name, identifier or literal words being looked for FROM THE QUESTION.
Return a contiguous piece of the original question in its original language. Keep umlauts, identifiers and modifiers of the name.
Drop articles, the requested measurement, and words describing where/how to look. No translation. No explanation.
If it/that/the room is all you have, return NONE. 'Hall 3' is a name; 'this room' alone isn't.
Examples:
Wo ist denn der Flur? -> Flur
Where are the words Store 7 on here? -> Store 7
Can I get the back office size in square feet? -> back office
Grundfläche der kleinen Küche bitte -> kleinen Küche
Kannst du ihn einkreisen? -> NONE
Which area is the bike room? -> bike room"""

def grounded_name(raw, question):
    if not raw:
        return None
    value = raw.strip(" \t\n\r\"'‘’“”„«».!?")
    if not value or value.upper() == "NONE":
        return None
    value = re.sub(r"^(?:the|a|an|der|die|das|den|dem|des)\s+", "", value, flags=re.I)
    if value.casefold() in {"room","raum","zimmer","it","one","that","this","here","there","der","den","er","sie","es","hier","da","dieser","diesen","this room","that room"}:
        return None
    words = list(re.finditer(r"\w+(?:[-’']\w+)*", question))
    length = len(re.findall(r"\w+(?:[-’']\w+)*", value))
    if not length:
        return None
    def fold(s):
        return "".join(c for c in unicodedata.normalize("NFKD",s.casefold()) if not unicodedata.combining(c))
    matches = {question[a.start():b.end()] for a,b in zip(words,words[length-1:])
               if fold(question[a.start():b.end()]) == fold(value)}
    return matches.pop() if len(matches) == 1 else None

def candidate(questions):
    rows = predict(questions, action_prompt, extract_prompt, scope=scope_prompt)
    for row in rows:
        row["raw_target"] = row["target"]
        row["target"] = grounded_name(row["target"], row["question"])
        if row["op"] not in {"clarify","unsupported"} and row["target"] is None:
            row["op"] = "clarify"
        row["unit"] = None
        if row["op"] == "measure_room":
            feet = re.search(r"\b(?:square\s+(?:feet|foot)|sq\.?\s*ft|ft[²2]|quadratfu(?:ß|ss))\b",
                             row["question"], re.I)
            row["unit"] = "ft2" if feet else "m2"
    return rows
