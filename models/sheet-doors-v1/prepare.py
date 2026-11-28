"""Prepare project-disjoint eTeks fit drawings and independent Archionline raster pages."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = (HERE.parents[3] / '.artifacts/architect-sheets-20261121'
                if HERE.parent.parent.name == 'free-agent' else HERE / 'prepared')
LINKS = json.loads((HERE / 'sources.json').read_text(encoding='utf-8'))
TARGETS = {'Door', 'Open door', 'Front door', 'Exterior door', 'Craftsman door'}
ETEK_NOTICE = ('Floor layouts by eTeks, Sweet Home Residence, Sweet Home Company and Sweet Home Hotel. '
               'CC BY 3.0 https://creativecommons.org/licenses/by/3.0/. PlanProof rendered simplified 2D sheets '
               'and derived instance boxes. https://www.sweethome3d.com/blog/optimizing-large-designs-in-sweet-home-3d/')
ARCH_NOTICE = ('Archionline, Koping and Fabulos ground-floor plans, CC BY 4.0 '
               'https://creativecommons.org/licenses/by/4.0/. Source images unchanged. '
               'https://www.sweethome3d.com/blog/archionline-interview/')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    payload=json.dumps(data,indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n'
    # The registered manifests use CRLF bytes across operating systems.
    path.write_bytes(payload.replace('\n','\r\n').encode('utf-8'))


def number(e, key, default=0):
    return float(e.get(key, default))


def world(piece, coords):
    angle = number(piece, 'angle')
    c, s = math.cos(angle), math.sin(angle)
    return [(number(piece, 'x') + c*x-s*y, number(piece, 'y') + s*x+c*y) for x,y in coords]


def footprint(piece, extra=0):
    w, h = number(piece,'width')/2, number(piece,'depth')/2 + extra
    return world(piece, [(-w,-h),(w,-h),(w,h),(-w,h)])


def sweep(piece, sash):
    w, h = number(piece,'width'), number(piece,'depth')
    sign = -1 if piece.get('modelMirrored') == 'true' else 1
    x = sign*w*(number(sash,'xAxis')-.5)
    y = h*(number(sash,'yAxis')-.5)
    r = w*number(sash,'width')
    start, end = number(sash,'startAngle'), number(sash,'endAngle')
    angles = np.linspace(start, end, 41)
    points = [(x + sign*r*math.cos(t), y-r*math.sin(t)) for t in angles]
    return world(piece, [(x,y), *points])


def target(piece):
    return piece.get('name') in TARGETS and len(piece.findall('sash')) == 1


def bounds(points):
    a = np.asarray(points)
    return [float(a[:,0].min()),float(a[:,1].min()),float(a[:,0].max()),float(a[:,1].max())]


def wall_line(wall):
    x,y = number(wall,'xStart'),number(wall,'yStart')
    u,v = number(wall,'xEnd'),number(wall,'yEnd')
    a = number(wall,'arcExtent')
    if abs(a)<1e-5 or abs(math.sin(a/2))<1e-5:
        return [(x,y),(u,v)]
    midx,midy = (x+u)/2,(y+v)/2
    cx,cy = midx-(v-y)/(2*math.tan(a/2)),midy+(u-x)/(2*math.tan(a/2))
    t=math.atan2(y-cy,x-cx)
    r=math.hypot(y-cy,x-cx)
    return [(cx+r*math.cos(t+i),cy+r*math.sin(t+i)) for i in np.linspace(0,a,41)]


def render(home, level, theme):
    nodes = [p for p in home.iter() if p.get('level')==level and p.get('visible')!='false']
    walls = [p for p in nodes if p.tag=='wall']
    if not walls:
        return None
    x,y,u,v = bounds([pt for w in walls for pt in wall_line(w)])
    factor = min(1420 / max(1,u-x), 960 / max(1,v-y))
    def display(points):
        return [((px-x)*factor+75,(py-y)*factor+60) for px,py in points]
    page = Image.new('L',(math.ceil((u-x)*factor+150),math.ceil((v-y)*factor+120)),255)
    g = ImageDraw.Draw(page)
    pen, wallcol, furniture = [(35,50,140),(60,105,105),(18,20,180)][theme]
    for room in (r for r in nodes if r.tag=='room'):
        pp = display([(number(p,'x'),number(p,'y')) for p in room.findall('point')])
        if len(pp)>=3:
            g.polygon(pp,fill=(255,244,251)[theme])
            if room.get('name'):
                g.text(tuple(np.mean(pp,axis=0)),room.get('name'),fill=145,anchor='mm')
    for piece in (p for p in nodes if p.tag in ('pieceOfFurniture','light')):
        pp=display(footprint(piece))
        g.line(pp+[pp[0]],fill=furniture,width=1)
    for wall in walls:
        pp=display(wall_line(wall))
        size=max(2,round(number(wall,'thickness',12)*factor))
        g.line(pp,fill=wallcol,width=size)
        if theme==1 and size>3:
            g.line(pp,fill=218,width=size-2)
    objects=[]
    for piece in (p for p in nodes if p.tag=='doorOrWindow'):
        pp=display(footprint(piece,4))
        g.polygon(pp,fill=255)
        base=display(footprint(piece))
        g.line(base+[base[0]],fill=pen,width=1)
        for sash in piece.findall('sash'):
            points=display(sweep(piece,sash))
            g.line(points[1:],fill=pen,width=(1,1,2)[theme])
            g.line([points[0],points[-1]],fill=pen,width=(2,1,2)[theme])
            if target(piece):
                objects.append(bounds(points))
    g.rectangle((12,12,page.width-12,page.height-12),outline=180,width=1)
    g.text((25,page.height-33),'FLOOR PLAN',fill=pen)
    return page,objects


def data(root):
    paths = {name:root/'sources'/name for name in LINKS}
    for name,p in paths.items():
        if sha(p.read_bytes())!=LINKS[name][1]:
            raise ValueError('Unexpected source '+name)
    fit, public, keys = (root/x for x in ('fit','public','keys'))
    for folder in (fit,public,keys):
        folder.mkdir(parents=True,exist_ok=True)
    fitrows=[]
    for group in ('Residence','Company','AlpsHotel'):
        with ZipFile(paths[group+'.sh3d']) as z:
            home=ET.fromstring(z.read('Home.xml'))
        for lvl in home.findall('level'):
            for theme in range(3):
                item=render(home,lvl.get('id'),theme)
                if item is None:
                    continue
                image,boxes=item
                name=f'{group}-{lvl.get("id")}-{theme}.png'
                image.save(fit/name)
                fitrows.append(dict(group=group,level=lvl.get('id'),theme=theme,file=name,boxes=boxes,
                    split='cal' if group=='AlpsHotel' else 'fit',sha256=sha((fit/name).read_bytes())))
    dump(fit/'eteks-fit.json',fitrows)
    (fit/'NOTICE.txt').write_text(ETEK_NOTICE,encoding='utf-8')
    roster=[]
    references={}
    for token,project,image_name in [('arch01','Koping','KopingPlan.jpg'),('arch02','Fabulos','FabulosPlanGroundFloor.jpg')]:
        raw=paths[image_name].read_bytes()
        with ZipFile(paths[project+'.sh3d']) as z:
            home=ET.fromstring(z.read('Home.xml'))
            [(lvl,bg)] = [(lvl,b) for lvl in home.findall('level') for b in lvl.findall('backgroundImage')]
            assert z.read(bg.get('image')) == raw
        scale=number(bg,'scaleDistance')/math.hypot(number(bg,'scaleDistanceXEnd')-number(bg,'scaleDistanceXStart'),
                                                  number(bg,'scaleDistanceYEnd')-number(bg,'scaleDistanceYStart'))
        def pixels(points):
            return [((x+number(bg,'xOrigin'))/scale,(y+number(bg,'yOrigin'))/scale) for x,y in points]
        with Image.open(paths[image_name]) as im:
            width,height=im.size
            audit=im.convert('RGB')
        draws=ImageDraw.Draw(audit)
        objects=[]
        for i,piece in enumerate(home.iter('doorOrWindow')):
            if piece.get('level')!=lvl.get('id') or not target(piece):
                continue
            ps=pixels(sweep(piece,piece.find('sash')))
            bbox=bounds(ps)
            assert 0<=bbox[0]<bbox[2]<=width and 0<=bbox[1]<bbox[3]<=height
            objects.append(dict(id=i,name=piece.get('name'),bbox=bbox))
            draws.rectangle(bbox,outline=(225,30,10),width=2)
            draws.text((bbox[0],bbox[1]-13),str(i),fill=(225,30,10))
        audit.save(keys/(token+'-registered.jpg'),quality=94)
        (public/(token+'.jpg')).write_bytes(raw)
        roster.append(dict(id=token,file=token+'.jpg',sha256=sha(raw),width=width,height=height))
        references[token]=dict(project=project,level=lvl.get('id'),cm_per_pixel=scale,objects=objects)
    dump(public/'architect-pages.json',roster)
    (public/'NOTICE.txt').write_text(ARCH_NOTICE,encoding='utf-8')
    dump(keys/'registered.json',references)
    print('Original reference placements:',{k:len(v['objects']) for k,v in references.items()})
    print('First view per level:', {group:dict(Counter({r['level']:len(r['boxes']) for r in fitrows
            if r['group']==group and r['theme']==0})) for group in ('Residence','Company','AlpsHotel')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    if args.fetch:
        (args.root/'sources').mkdir(parents=True,exist_ok=True)
        for name,(url,digest) in LINKS.items():
            path=args.root/'sources'/name
            if not path.exists():
                with urllib.request.urlopen(url,timeout=90) as resp:
                    raw=resp.read()
                if sha(raw)!=digest:
                    raise ValueError(name)
                path.write_bytes(raw)
    data(args.root)
