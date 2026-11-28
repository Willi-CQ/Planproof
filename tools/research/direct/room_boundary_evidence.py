"""Check proposed room boundaries against directional ink profiles in original pixels."""

import math

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point, box
from shapely.geometry.polygon import orient


def exterior(ring):
    return [(a, b) for a, b in zip(ring, ring[1:]+ring[:1]) if math.dist(a, b) > 0]


def runs(values):
    ends = np.flatnonzero(np.diff(np.pad(values.astype(np.int8), (1, 1))))
    return list(zip(ends[::2], ends[1::2]))


class OriginalWallScan:
    """Compare ink just outside a candidate edge to the nearby floor texture."""

    def __init__(self, image):
        self.width, self.height = image.size
        if "A" in image.getbands() or "transparency" in image.info:
            white = Image.new("RGBA", image.size, "white")
            white.alpha_composite(image.convert("RGBA"))
            image = white
        self.ink = 255-np.asarray(image.convert("L"))
        size = max(image.size)
        self.radius = round(np.clip(.006*size, 12, 52))
        self.chunk = round(np.clip(.015*size, 36, 145))
        self.offsets = np.arange(-self.radius, self.radius+1, dtype=np.float32)

    def profile(self, a, b):
        length = math.dist(a,b)
        dx,dy = (b[0]-a[0])/length,(b[1]-a[1])/length
        samples = np.linspace(.12,.88,round(np.clip(length/3,12,46)),dtype=np.float32)
        x = a[0]+(b[0]-a[0])*samples + dy*self.offsets[:,None]
        y = a[1]+(b[1]-a[1])*samples - dx*self.offsets[:,None]
        inside = (x>=0)&(y>=0)&(x<self.width)&(y<self.height)
        if inside.mean()<.93:
            return None, (dy,-dx)
        pixels = self.ink[np.rint(y).astype(np.int32).clip(0,self.height-1),
                          np.rint(x).astype(np.int32).clip(0,self.width-1)]
        return (pixels>108).mean(axis=1), (dy,-dx)

    def face(self, profile):
        """Read the inside edge of a dark band or a pair of dark parallel lines."""
        if profile is None:
            return None
        center = self.radius
        # A thin crossing or floor tile line rarely stays dark across a band.
        min_band = max(2,round(self.radius*.18))
        check = (profile >= .38)
        faces = []
        for start,end in runs(check):
            if end-start < min_band or np.mean(profile[start:end]) < .48:
                continue
            # Lines may project onto the floor on either side. Choose the face with
            # a lighter strip on the inside, where the medial wall thickness begins.
            floor = profile[max(0,start-min_band*2):start]
            if len(floor)<2 or np.median(floor)>.29:
                continue
            faces.append((float(profile[start:end].mean()),start-center))

        lines = [(start,end) for start,end in runs(profile>=.63) if start>0 and end<len(profile)]
        lower,upper = max(3,min_band),max(6,round(self.radius*.76))
        for i, (start,end) in enumerate(lines[:-1]):
            far,far_end = lines[i+1]
            separation = far-start
            if not lower <= far-end <= upper:
                continue
            # Three or more almost equally spaced strokes are more consistent with a grid.
            if any(abs(abs(other-start)-separation) <= 2 and other < start
                   or abs((other-far)-separation) <= 2 and other > far
                   for other,_ in lines):
                continue
            between = float(np.mean(profile[end:far]))
            if between>.38:
                continue
            faces.append((min(float(profile[start:end].mean()),float(profile[far:far_end].mean()))*.86,start-center))

        near = [(strength,offset) for strength,offset in faces if abs(offset)<=.84*center]
        if not near:
            return None
        strength, offset = max(near,key=lambda x:x[0]-.30*abs(x[1])/center)
        return strength,offset

    def inspect(self, shape):
        shape = orient(shape, sign=1.)
        coords = [tuple(p) for p in shape.exterior.coords[:-1]]
        lines = []
        total = support = 0.
        for a,b in exterior(coords):
            length = math.dist(a,b)
            n = max(1,min(24,round(length/self.chunk)))
            if length < max(9,.32*self.chunk):
                continue
            for j in range(n):
                aa,bb = [tuple(u+(v-u)*f for u,v in zip(a,b)) for f in (j/n,(j+1)/n)]
                total += math.dist(aa,bb)
                profile, normal = self.profile(aa,bb)
                face = self.face(profile)
                if face is None:
                    lines.append({"kind":"scan_gap","line":[list(aa),list(bb)]})
                    continue
                strength,offset = face
                ends = [[round(v+delta*offset,2) for v,delta in zip(point,normal)] for point in (aa,bb)]
                if not all(0 <= x < self.width and 0 <= y < self.height for x,y in ends):
                    continue
                support += math.dist(aa,bb) * max(0.,1-abs(offset)/(2*self.radius))
                lines.append({"kind":"scan_wall","line":ends,"offset":offset,"strength":round(strength,3)})
        return {"wall_support":round(support/max(1.,total),3),"lines":lines}

    def snap_rectangle(self, shape, point):
        """Offer a measured alternative only when all four near-rectangular edges agree."""
        if shape.interiors:
            return None
        bounds = box(*shape.bounds)
        if min(bounds.bounds[2]-bounds.bounds[0],bounds.bounds[3]-bounds.bounds[1]) < 3*self.radius:
            return None
        if shape.area/bounds.area < .94:
            return None
        corners = [(x,y) for x,y in orient(bounds,sign=1.).exterior.coords[:-1]]
        faces = []
        for a,b in exterior(corners):
            dx,dy = b[0]-a[0],b[1]-a[1]
            walls = []
            for j in range(5):
                ends = [(a[0]+dx*j/5,a[1]+dy*j/5),(a[0]+dx*(j+1)/5,a[1]+dy*(j+1)/5)]
                profile,normal = self.profile(*ends)
                face = self.face(profile)
                if face:
                    walls.append(face[1])
            if len(walls)<3 or np.ptp(walls) > max(3,.39*self.radius):
                return None
            base = a[0] if dy else a[1]
            faces.append((int(bool(dy)),base+np.median(walls)*normal[0 if dy else 1]))
        xs=sorted(v for vertical,v in faces if vertical)
        ys=sorted(v for vertical,v in faces if not vertical)
        snapped=box(xs[0],ys[0],xs[1],ys[1])
        if not (0<=xs[0]<xs[1]<self.width and 0<=ys[0]<ys[1]<self.height):
            return None
        if not snapped.contains(Point(point)) or snapped.intersection(shape).area/snapped.union(shape).area<.82:
            return None
        return snapped
