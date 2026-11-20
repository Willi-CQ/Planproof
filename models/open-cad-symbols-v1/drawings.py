"""Original procedural plan and symbol artwork for the PlanProof open detector pilot.

The generator uses no outside images, CAD blocks, model output or font files.
Coordinates are pixel edges; the four numeric classes are defined in NAMES.
"""
from dataclasses import dataclass
import math
import random

from PIL import Image, ImageDraw, ImageOps

NAMES = ("airconditioner", "table", "tv_cabinet", "single_door")
SPLITS = {"train": ((0, 1, 2), 107), "calibrate": ((3,), 283), "test": ((4, 5), 941)}
SIZE = (288, 224)


def glyph(kind, variant, rng):
    """Draw a top view on a transparent tile at canonical size 64x64."""
    tile = Image.new("RGBA", (64, 64))
    d = ImageDraw.Draw(tile)
    k = rng.choice((1, 2, 2, 2, 3))
    ink = (rng.randrange(15, 105),) * 3 + (255,)
    paper = (rng.randrange(232, 256),) * 3 + (255,)

    def line(points):
        d.line(points, fill=ink, width=k)

    def rect(box):
        d.rectangle(box, fill=paper, outline=ink, width=k)

    if kind == 0:
        body = (5, 19, 59, 44)
        if variant in (1, 4):
            d.rounded_rectangle(body, radius=5, fill=paper, outline=ink, width=k)
        else:
            rect(body)
        n = (3, 5, 4, 6, 4, 5)[variant]
        for i in range(n):
            x = 12 + i * 29 // max(1, n-1)
            line((x, 24, x + (2 if variant in (2, 5) else 0), 35))
        line((10, 39, 51, 39))
        if variant in (1, 3, 4):
            d.ellipse((48, 25, 52, 29), outline=ink, width=k)
    elif kind == 1:
        for x in (16, 36):
            rect((x, 7, x+10, 19))
            rect((x, 44, x+10, 56))
        if variant in (1, 2, 3, 5):
            rect((3, 26, 13, 37))
            rect((52, 26, 61, 37))
        if variant in (2, 5):
            d.ellipse((9, 15, 55, 49), fill=paper, outline=ink, width=k)
        elif variant == 4:
            d.rounded_rectangle((9, 15, 55, 49), radius=6, fill=paper, outline=ink, width=k)
        else:
            rect((9, 15, 55, 49))
    elif kind == 2:
        rect((3, 20, 61, 44))
        if variant in (1, 3, 5):
            line((19, 22, 19, 42))
            line((45, 22, 45, 42))
        if variant in (2, 4):
            line((7, 41, 57, 41))
        rect((13, 24, 51, 28))
        line((32, 28, 32, 35))
        line((24, 36, 40, 36))
    elif kind == 3:
        r = (43, 45, 41, 46, 44, 42)[variant]
        x, y = 9, 53
        line((x,y,x,y-r))
        if variant in (1, 3, 4):
            line((x+3,y,x+3,y-r))
        d.arc((x-r,y-r,x+r,y+r), start=270, end=359, fill=ink, width=k)
        line((x+r-2,y,x+r+4,y))
        line((x-3,y,x+4,y))
    elif kind == 4:  # Ordinary two-front storage cabinet, no TV stand.
        rect((5, 18, 59, 46))
        line((32,20,32,44))
        line((27,30,27,35))
        line((37,30,37,35))
    elif kind == 5:  # Worktop without chairs.
        rect((4,21,60,43))
        if variant % 2:
            rect((10,25,23,39))
    elif kind == 6:  # Air vent with diagonal cross, no fascia.
        rect((7,18,57,46))
        line((8,19,56,45))
        line((8,45,56,19))
    elif kind == 7:  # Double-leaf door.
        line((7,47,7,23))
        line((55,47,55,23))
        d.arc((-17,23,31,71),270,359,fill=ink,width=k)
        d.arc((31,23,79,71),180,270,fill=ink,width=k)
    elif kind == 8:
        d.ellipse((12,12,52,51), fill=paper, outline=ink, width=k)
        line((16,32,48,32))
    else:
        rect((10,9,53,55))
        for y in range(15,53,7):
            line((12,y,51,y))
    tile = tile.crop(tile.getbbox())
    target = rng.uniform(23, 49)
    sx = target / max(tile.size)
    out = tile.resize((max(2, round(tile.width*sx*rng.uniform(.87,1.14))),
                       max(2, round(tile.height*sx))), Image.Resampling.BILINEAR)
    if rng.randrange(2):
        out = ImageOps.mirror(out)
    return out.rotate(90*rng.randrange(4), expand=True)


def floor_background(rng, split, width, height):
    base = Image.new("RGB", (width, height), (rng.randint(244,255),)*3)
    d = ImageDraw.Draw(base)
    gray = rng.randint(95,170)
    d.rectangle((8,9,width-10,height-9), outline=(gray,)*3, width=rng.randint(1,3))
    # Train, calibration and test have separate layout grammars and seed domains.
    if split == "train":
        px = rng.randrange(width//3,2*width//3)
        py = rng.randrange(height//3,2*height//3)
        walls = [(px,12,px,height-12),(12,py,px,py),(px,py+15,width-12,py+15)]
    elif split == "calibrate":
        walls = [(width//4,10,width//4,height-10),(3*width//4,10,3*width//4,height-10),
                 (width//4,height//2,3*width//4,height//2)]
    else:
        if rng.randrange(2):
            walls = [(12,height//3,width-12,height//3),(12,2*height//3,width-12,2*height//3),
                     (width//2,height//3,width//2,2*height//3)]
        else:
            walls = [(width//3,11,width//3,2*height//3),
                     (width//3,2*height//3,width-11,2*height//3),
                     (2*width//3,11,2*width//3,height//2)]
    for ax,ay,bx,by in walls:
        f = rng.uniform(.33,.70)
        gx, gy = int(ax+(bx-ax)*f), int(ay+(by-ay)*f)
        gap = rng.randint(8,15)
        for p in [(ax,ay,gx-gap*(ax!=bx),gy-gap*(ay!=by)),(gx+gap*(ax!=bx),gy+gap*(ay!=by),bx,by)]:
            d.line(p,fill=(gray,)*3,width=rng.choice((1,2,3)))
    for _ in range(rng.randrange(2,6)):
        x,y = rng.randrange(12,width-36),rng.randrange(12,height-24)
        d.line((x,y,x+rng.randrange(7,30),y),fill=(183,)*3,width=1)
        d.line((x,y-2,x,y+2),fill=(183,)*3,width=1)
    return base


def generate(split, index, size=None):
    if split not in SPLITS:
        raise ValueError("Expected train, calibrate or test")
    variants, offset = SPLITS[split]
    rng = random.Random(index*1009+offset)
    width,height = size or (SIZE if split!="test" else (400,304))
    page = floor_background(rng,split,width,height)
    family = variants[index % len(variants)]
    n = rng.randint(3,10) if split!="test" else rng.randint(6,15)
    # Explicit all-target-null pages with plausible alternative symbols.
    kinds = [rng.randrange(4,10) for _ in range(n)] if index%8==0 else [
        rng.randrange(4) if rng.random()<.62 else rng.randrange(4,10) for _ in range(n)]
    boxes, occupied = [], []
    for kind in kinds:
        art=glyph(kind,family,rng)
        for _ in range(120):
            x,y=rng.randint(9,width-9-art.width),rng.randint(9,height-9-art.height)
            box=(x,y,x+art.width,y+art.height)
            if all(box[2]+3<=l or box[3]+3<=t or x>=r+3 or y>=b+3 for l,t,r,b in occupied):
                break
        else:
            continue
        page.paste(art,(x,y),art)
        occupied.append(box)
        if kind<4:
            boxes.append([kind,*box])
    return page,boxes

