"""Visible native text/table extraction, separate from frozen legacy PDF hints."""

import pymupdf


def visible_lines(page):
    if not getattr(page, "pdf_bytes", b""):
        return tuple(line for line in page.text_lines if line.get("visible") is True)
    with pymupdf.open(stream=page.pdf_bytes, filetype="pdf") as doc:
        pdf = doc[page.page_index]
        sx, sy = page.width / pdf.rect.width, page.height / pdf.rect.height
        matrix = pdf.rotation_matrix * pymupdf.Matrix(sx, sy)
        lines = []
        for span in pdf.get_texttrace():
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
                rect=original*matrix
                box = [max(0, rect.x0), max(0, rect.y0), min(page.width, rect.x1), min(page.height, rect.y1)]
                if text and box[0] < box[2] and box[1] < box[3]:
                    lines.append({"text": text[:1000], "bbox": [v * 1000 / (page.width if i % 2 == 0 else page.height) for i, v in enumerate(box)], "visible": True})
        # No silently truncated inventory: callers can mark coverage partial.
        return tuple(lines)


def tables(page):
    if not getattr(page, "pdf_bytes", b""):
        return []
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
            width=path.get('width',2)
            if ((width<2 if walls else width>1.5) or path.get('stroke_opacity',1)<=0):
                continue
            for item in path['items']:
                if item[0]=='l':
                    a,b=item[1]*matrix,item[2]*matrix
                    result.append([[a.x,a.y],[b.x,b.y]])
        return result
