# PlanProof · Türen auf vollständigen Grundrissen

Das Werkzeug nimmt eine ganze Bild- oder PDF-Seite entgegen und gibt Türvorschläge mit überprüfbaren Koordinaten als JSON aus. Es läuft auf einer CPU ohne API-Schlüssel. Alle veröffentlichten Messungen entstanden auf privaten kostenlosen Remote-CPUs.

## Benutzung

In einer Python-Umgebung ab 3.11 mit den Abhängigkeiten aus `requirements.txt`, im entpackten Verzeichnis:

```sh
python -m pip install -r requirements.txt
python planproof_doors.py drawing.pdf --page 1
python planproof_doors.py examples/arch01.jpg
python planproof_doors.py examples/arch02.jpg --repeat-search
python planproof_doors.py examples/fabulos-upper.jpg --repeat-search
python planproof_doors.py drawing.jpg --example 110 90 145 125
```

Die Beispielkoordinaten in der letzten Zeile durch den eng um Türblatt und Schwenkbereich gezogenen Rahmen auf der eigenen Zeichnung ersetzen. Vier Zahlen bezeichnen links, oben, rechts, unten, jeweils vom linken oberen Bildrand. Bei PDFs sind die Einheiten dargestellte Seitenpunkte und Seitenzahlen beginnen bei 1. Für die beigelegten Archionline-Pläne stehen echte Beispielkoordinaten in `examples/assisted.json`.

| Eingabe | Ausgabe und Interpretation |
|---|---|
| PDF mit lesbaren Vektoren | Einzelne Türschwenkbögen, paarige Türblätter und gedruckte Öffnungskennungen mit Rahmen oder Unsicherheitsstatus. `--schedule schedule.json` ergänzt einen nutzerseitigen Türtyp je Kennung, etwa `{"D01":"single-leaf"}`. Ohne diesen Nachweis bleibt der Typ der Kennung offen. |
| Bild oder PDF ohne unterstützte Vektorevidenz | Ein CNN mit 106.908 Parametern schlägt Rahmen um einflügelige Schwenktüren vor. Fehlende Vorschläge bei einem unbekannten Zeichenstil lassen die tatsächliche Anzahl offen. |
| Bild mit `--repeat-search` | Zwei eingefrorene CNNs schlagen Türen vor. Übereinstimmende Vorschläge dienen als Suchmuster auf demselben Blatt. Diese experimentelle Option greift auch beim Raster-Fallback einer PDF. |
| Bild oder PDF mit `--example` | Ein vom Nutzer vorgegebener Rahmen dient als Beispiel. `additional_candidates` enthält nur weitere Vorschläge. `proposed_total` schließt das Beispiel ein. |

PDF-Vektorsuche und Rastererkennung können auf gemischten Seiten unterschiedliche Teilmengen sehen. Die Standardroute beendet die Suche bei vorhandener unterstützter Vektorevidenz. Der Rückgabewert `review_status` kennzeichnet die Ergebnisse als prüfbedürftig.

Fehlt ein gemeinsames Startsymbol, liefert `--repeat-search` die Vorschläge des angepassten CNNs als `unconfirmed_candidates`. Das sind Einzelmodell-Hinweise zur Prüfung. `proposed_total` zählt sie nicht mit. Auf dem Fabulos-Obergeschoss lagen drei der fünf Hinweise richtig. Die Hauptliste blieb leer.

Bei gedruckten Kennungen liefert `component_frames` eine zweite geometrische Lesung. Zwei gegenüberliegende Pfosten und ein dazwischen gezeichnetes Türblatt belegen Lage, Länge in PDF-Punkten und Richtung der Öffnung. Fehlt der Beleg, bleibt der Rahmen leer. Die ältere rechteckbasierte Zuordnung bleibt in `evidence.marked_openings` zur Überprüfung sichtbar. Auch bei gleichem Anker können sich beide Verfahren widersprechen.

## Gemessene Übertragung

| Quelle und Aufgabe | Ergebnis |
|---|---|
| Zwei veröffentlichte Archionline-JPGs, 11 modellierte Einzel-Schwenktüren | Ursprüngliches CNN gekachelt 6 Treffer + 12 Fehlalarme. Angepasstes CNN 4 + 3. Automatische Wiederholungssuche 6 + 0, davon 1/5 auf Koping und 5/6 auf Fabulos. |
| Dieselben zwei Blätter, je ein Beispiel vorgegeben | 7/9 zusätzliche Türen, 0 Fehlalarme. Auf jedem Blatt fehlte eine Tür. |
| Separat geprüftes Fabulos-Obergeschoss im selben Haus | Angepasstes CNN 3/4 mit zwei Fehlalarmen. Ohne übereinstimmenden Startvorschlag blieb die automatische Wiederholungssuche leer. Mit einer vorgegebenen Tür 2/3 zusätzliche Treffer und zwei Fehlalarme. |
| Zwei verwandte Innerscene-Hotelzeichnungen als Vektor-PDF aus dem Original-DXF | 4/4 Türen mit korrektem Rahmen. Auf einer dritten Zeichnung ohne Einzel-Schwenktüren zwei Fehlalarme. Mit einem vorgegebenen Rasterbeispiel auf jedem Hotelblatt 0/2 zusätzliche Türen. |
| Vier veröffentlichte Bastide-PDFs eines HomeSpec-Projekts | 11/11 Türkennungen mit richtiger Lage. Aus Türpfosten und verbundenem Blatt 9/11 richtige Rahmen, zwei offen, null falsch vorgeschlagen. Die ältere Rahmensuche traf 7/11 bei zwei falsch platzierten Rahmen. |

Archionline-Referenzen stammen aus veröffentlichten, auf den Originalbildern positionierten Sweet-Home-3D-Modellen. Die zusätzliche automatische Wiederholungssuche wurde nach den ersten Befunden entwickelt. Kleine Stichproben, ähnliche Hotelzeichnungen und referenzabhängige Türdefinitionen begrenzen die Übertragbarkeit. Die End-to-End-Qualifikation des PlanProof-Frage-Antwort-Systems steht aus.

## Reproduktion

```sh
python fit.py --training-manifest training/eteks-fit.json --start-weights open-symbol.npz --output reproduced
```

Das Ausgangsmodell stammt aus dem offenen synthetischen PlanProof-Symboldetektor. Die Anpassung verwendet 880 AdamW-Schritte mit Batchgröße 8. Die 42 Trainingsbilder zeigen zwei eTeks-Projekte, 14 Geschossebenen und 260 Türplatzierungen in drei Strichstilen. Einige Geschosse wiederholen denselben Grundriss. Zwölf zusätzliche Bilder eines dritten Projekts dienen zur Kalibrierung. Zwei getrennte CPU-Läufe erzeugten dieselben Gewichte mit SHA-256 `96a60af10bcde11b02f8422b7b8ef4b6a6022524ef478c0dc5ee6f3b3600a4f8`. Die Test-JPGs liegen getrennt unter `examples/`. Sie gehören zum Entwicklungstest.

Ein dritter privater CPU-Lauf hat mit dem obigen Trainingsbefehl und den im Paket enthaltenen Python-Dateien dieselben Gewichte in 207 Sekunden reproduziert. Die enthaltenen Trainingsbilder genügen zur Reproduktion. Optional kann `python prepare.py --root prepared --fetch` die ursprünglichen Projektdateien über die öffentlichen Herausgeber-URLs in `sources.json` abrufen und die Darstellungen neu erzeugen. `SHA256SUMS` nennt alle Paketinhaltshashes. Die JSON-Dateien unter `receipts/` dokumentieren die externen Läufe.

## Rechte

PlanProof-Code steht unter MIT. Für Gewichte und abgeleitete Zeichnungen gelten die Angaben in `NOTICE.md`. Originale Architekturpläne und ihre Urheber sind dort einzeln aufgeführt. Die Distribution enthält keine Python-Pakete.
