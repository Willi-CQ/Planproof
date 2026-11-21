"""Independent vector/mark/coordinate controls. All detections execute on a Kaggle CPU."""
import json
import math
from pathlib import Path
import tempfile

import pymupdf
from vector_doors import inspect_page


def symbol(page,h,v,w,style):
    x,y=h
    def at(a,b):
        return (x+v[0]*a+w[0]*b,y+v[1]*a+w[1]*b)
    k=.55228475
    if style=='curve':
        page.draw_bezier(at(1,0),at(1,k),at(k,1),at(0,1))
    else:
        points=[at(math.cos(i*math.pi/24),math.sin(i*math.pi/24)) for i in range(13)]
        if style=='exploded':
            for a,b in zip(points,points[1:]):
                page.draw_line(a,b)
        else:
            page.draw_polyline(points)
    page.draw_line(at(0,0),at(0,1))
    page.draw_line(at(0,0),at(-.6,0))


def run():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'fixture.pdf'
        with pymupdf.open() as pdf:
            for rotation in (0,90,180,270):
                page=pdf.new_page(width=620,height=430)
                symbol(page,(80,90),(22,0),(0,22),'curve')
                symbol(page,(171,115),(-18,0),(0,18),'exploded')
                symbol(page,(245,105),(0,-29),(-29,0),'poly')
                symbol(page,(330,90),(20,0),(0,20),'curve')
                symbol(page,(370,90),(-20,0),(0,20),'curve')
                page.draw_circle((420,105),18)
                page.draw_line((420,105),(438,105))
                page.insert_text((90,220),'D-204',fontsize=8)
                page.draw_rect(pymupdf.Rect(88,224,110,226))
                page.insert_text((295,290),'D-L2-09',fontsize=8)
                page.set_cropbox(pymupdf.Rect(10,15,600,405))
                page.set_rotation(rotation)
            page=pdf.new_page(width=650,height=450)
            page.insert_text((20,30),'No marked door geometry.')
            pdf.save(path)
        records=[]
        with pymupdf.open(path) as pdf:
            for page in pdf:
                result=inspect_page(page,schedule={'D-204':'single leaf'})
                if page.number==4:
                    assert result['swing_status']==result['mark_status']=='no_supported_evidence'
                    continue
                assert len(result['swings'])==3 and len(result['paired_leaves'])==2, result
                expected=[]
                for xx,yy in [(80,90),(171,115),(245,105)]:
                    point=pymupdf.Point(xx-10,yy-15)*page.rotation_matrix
                    expected.append(complex(point.x,point.y))
                assert all(any(abs(complex(*s['hinge'])-p)<.15 for s in result['swings']) for p in expected),result
                marks={m['mark']:m for m in result['marked_openings']}
                assert marks['D-204']['status']=='profile' and marks['D-204']['schedule_class']=='single leaf',marks
                assert marks['D-L2-09']['status']=='unresolved'
                first=result['swings'][0]['bbox']
                assert len(inspect_page(page,first)['swings'])==1
                records.append(dict(rotation=page.rotation,swings=3,paired=2,marks=len(marks)))
        return records



if __name__=='__main__':
    print(json.dumps(run(),indent=2))
