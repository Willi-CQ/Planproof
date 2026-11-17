"""Visible native text/table extraction, separate from frozen legacy PDF hints."""

from io import BytesIO
import math
import re
import unicodedata

from PIL import Image
import pymupdf
from shapely.geometry import box as shape_box
from shapely.strtree import STRtree


def _quantity_lines(page, lines):
    """Join only spatially adjacent numeric/unit glyph spans, not room prose."""
    used, result = set(), []
    for index, line in enumerate(lines):
        if index in used:
            continue
        text = unicodedata.normalize('NFKC', line['text']).strip()
        number = re.fullmatch(r'\d+(?:[.,]\d+)?', text)
        squared = re.fullmatch(r'\d+(?:[.,]\d+)?\s*m', text, re.I)
        if not number and not squared:
            continue
        bounds = [v * (page.width if i % 2 == 0 else page.height) / 1000 for i, v in enumerate(line['bbox'])]
        height = bounds[3] - bounds[1]
        choices = []
        for other_index, other in enumerate(lines):
            if other_index == index or other_index in used:
                continue
            unit = unicodedata.normalize('NFKC', other['text']).strip()
            if number and not re.fullmatch(r'm\s*2|ft\s*2|sq\.?\s*ft|m|cm|mm|ft', unit, re.I):
                continue
            if squared and unit != '2':
                continue
            target = [v * (page.width if i % 2 == 0 else page.height) / 1000 for i, v in enumerate(other['bbox'])]
            gap = target[0] - bounds[2]
            overlap = min(target[3], bounds[3]) - max(target[1], bounds[1])
            minimum_height = min(height, target[3] - target[1])
            if not -height * .1 <= gap <= height * .8 or overlap < minimum_height * .25:
                continue
            if squared and (target[1] + target[3]) / 2 >= (bounds[1] + bounds[3]) / 2 - height * .1:
                continue
            choices.append((other_index, other, target, unit))
        if len(choices) != 1:
            continue
        other_index, other, target, unit = choices[0]
        union = [min(bounds[0], target[0]), min(bounds[1], target[1]), max(bounds[2], target[2]), max(bounds[3], target[3])]
        result.append({**line, 'text': text + ('' if squared else ' ') + unit,
                       'bbox': [v * 1000 / (page.width if i % 2 == 0 else page.height) for i, v in enumerate(union)]})
        used.update((index, other_index))
    return tuple([line for index, line in enumerate(lines) if index not in used] + result)


def visible_lines(page):
    if not getattr(page, "pdf_bytes", b""):
        return _quantity_lines(page, [line for line in page.text_lines if line.get("visible") is True])
    with pymupdf.open(stream=page.pdf_bytes, filetype="pdf") as doc:
        pdf = doc[page.page_index]
        sx, sy = page.width / pdf.rect.width, page.height / pdf.rect.height
        matrix = pdf.rotation_matrix * pymupdf.Matrix(sx, sy)
        traces=pdf.get_texttrace()
        painting=pdf.get_bboxlog()
        if len(painting)>20000:
            return ()  # Do not silently truncate a visibility audit.
        geometries=[]
        sequences=[]
        for seq,(kind,bounds,*_) in enumerate(painting):
            if kind!='ignore-text' and bounds[0]<bounds[2] and bounds[1]<bounds[3]:
                sequences.append(seq)
                geometries.append(shape_box(*bounds))
        tree=STRtree(geometries)
        signatures={s['seqno']:tuple((c[0],c[2],c[3]) for c in s['chars']) for s in traces}
        raster=Image.open(BytesIO(page.png)).convert('RGB')
        lines = []
        for span in traces:
            if span.get("type") == 3 or span.get("opacity", 1) <= 0:
                continue
            # A trace span can cross several text baselines (e.g. Kitchen\n24m2).
            # Preserve baselines before associating room labels and measurements.
            dx,dy=span.get('dir',(1,0))
            groups={}
            for char in span['chars']:
                if char[0] >= 0:
                    baseline=round(-dy*char[2][0]+dx*char[2][1],2)
                    groups.setdefault(baseline,[]).append(char)
            for chars in groups.values():
                text=''.join(chr(c[0]) for c in chars).strip()
                original=pymupdf.Rect(chars[0][3])
                for char in chars[1:]:
                    original |= pymupdf.Rect(char[3])
                hidden=False
                for index in tree.query(shape_box(*original)):
                    seq=sequences[int(index)]
                    if seq<=span['seqno']:
                        continue
                    # Fill+stroke text can appear twice with identical glyphs.
                    if signatures.get(seq)==signatures.get(span['seqno']):
                        continue
                    overlap=pymupdf.Rect(painting[seq][1])&original
                    if overlap.get_area()>max(.01,original.get_area()*.01):
                        hidden=True
                        break
                if hidden:
                    continue
                rect=original*matrix
                box = [max(0, rect.x0), max(0, rect.y0), min(page.width, rect.x1), min(page.height, rect.y1)]
                if text and box[0] < box[2] and box[1] < box[3]:
                    crop=raster.crop((math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])))
                    if max(high-low for low,high in crop.getextrema())<4:
                        continue  # White-on-white and other flat, invisible text.
                    lines.append({"text": text[:1000], "bbox": [v * 1000 / (page.width if i % 2 == 0 else page.height) for i, v in enumerate(box)], "visible": True})
        # Rendering modes can duplicate text, including separate fill/stroke
        # spans. Deduplicate only coincident text, never two real repeated labels.
        unique = []
        for line in lines:
            same = ''.join(unicodedata.normalize('NFKC', line['text']).casefold().split())
            if any(same == ''.join(unicodedata.normalize('NFKC', other['text']).casefold().split())
                   and max(abs(a - b) for a, b in zip(line['bbox'], other['bbox'])) < .5 for other in unique):
                continue
            unique.append(line)
        # No silently truncated inventory: callers can mark coverage partial.
        return _quantity_lines(page, unique)


def tables(page, visible=None):
    if not getattr(page, "pdf_bytes", b""):
        return []
    visible=visible_lines(page) if visible is None else visible
    with pymupdf.open(stream=page.pdf_bytes, filetype="pdf") as doc:
        pdf = doc[page.page_index]
        matrix = pdf.rotation_matrix * pymupdf.Matrix(page.width / pdf.rect.width, page.height / pdf.rect.height)
        result = []
        for table in pdf.find_tables().tables:
            for row_index, row in enumerate(table.extract()):
                cells = table.rows[row_index].cells
                for col_index, text in enumerate(row):
                    if not text or cells[col_index] is None:
                        continue
                    rect = pymupdf.Rect(cells[col_index]) * matrix
                    box = [max(0, rect.x0), max(0, rect.y0), min(page.width, rect.x1), min(page.height, rect.y1)]
                    if box[0] < box[2] and box[1] < box[3]:
                        checked=[]
                        for line in visible:
                            lb=[v*(page.width if i%2==0 else page.height)/1000 for i,v in enumerate(line['bbox'])]
                            if box[0]<=lb[0] and box[1]<=lb[1] and box[2]>=lb[2] and box[3]>=lb[3]:
                                checked.append(line['text'])
                        if ''.join(text.split())!=''.join(''.join(checked).split()):
                            continue
                        result.append({"bbox": box, "label": text, "row": row_index, "column": col_index})
        return result


def dimension_lines(page, walls=False):
    """Only explicit thin straight segments; never synthesize a scale from pixels."""
    if not getattr(page,'pdf_bytes',b''):
        return []
    with pymupdf.open(stream=page.pdf_bytes,filetype='pdf') as doc:
        pdf=doc[page.page_index]
        matrix=pdf.rotation_matrix*pymupdf.Matrix(page.width/pdf.rect.width,page.height/pdf.rect.height)
        paths=pdf.get_drawings()
        if len(paths)>20000:
            return []
        result=[]
        for path in paths:
            # PyMuPDF reports width/opacity=None for fill-only paths. Those
            # polygons remain room evidence, but are never dimension/wall strokes.
            if 's' not in path.get('type',''):
                continue
            width,opacity=path.get('width'),path.get('stroke_opacity')
            if (not isinstance(width,(int,float)) or not isinstance(opacity,(int,float))
                or not math.isfinite(width) or not math.isfinite(opacity)
                or width<=0 or opacity<=0 or (width<2 if walls else width>1.5)):
                continue
            for item in path['items']:
                if item[0]=='l':
                    a,b=item[1]*matrix,item[2]*matrix
                    result.append([[a.x,a.y],[b.x,b.y]])
        return result
