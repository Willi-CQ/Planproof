"""CPU ROI classifier inference. Regions use page coordinates normalized to 0..1000."""
from pathlib import Path

import numpy as np
from PIL import Image

FEATURE_VERSION = "rgb-histogram-spatial-gradients-v1"

def features(image, region):
    if len(region) != 4 or not np.all(np.isfinite(region)):
        raise ValueError("Four finite ROI coordinates are required")
    x0, y0, x1, y1 = map(float, region)
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        raise ValueError("ROI outside the page")
    width, height = image.size
    bounds = (int(np.floor(x0*width/1000)), int(np.floor(y0*height/1000)),
              int(np.ceil(x1*width/1000)), int(np.ceil(y1*height/1000)))
    crop = image.convert("RGB").crop(bounds)
    sampling = getattr(Image, "Resampling", Image)
    rgb = np.array(crop.resize((48,48),sampling.BILINEAR),dtype=np.uint8)
    quant = rgb.astype(np.int32) // 16
    colors = np.bincount((quant[:,:,0]*256+quant[:,:,1]*16+quant[:,:,2]).ravel(), minlength=4096)
    color_feature = np.sqrt(colors / colors.sum())
    gray = rgb.astype(np.float32).mean(axis=2) / 255
    dy, dx = np.gradient(gray)
    angles = (np.arctan2(dy,dx) % np.pi * (8/np.pi)).astype(int) % 8
    magnitude = np.hypot(dx,dy)
    blocks = []
    for y in range(0,48,12):
        for x in range(0,48,12):
            block = np.s_[y:y+12,x:x+12]
            bins = np.bincount(angles[block].ravel(),weights=magnitude[block].ravel(),minlength=8)
            blocks.extend(bins/(1+np.linalg.norm(bins)))
            blocks.extend(rgb[block].mean(axis=(0,1)) / 255)
    geometry = np.array([np.clip(np.log(crop.width/crop.height),-4,4)/4])
    return np.concatenate([3*color_feature, np.asarray(blocks), geometry]).astype(np.float32)

def load_model(path):
    """Load the data-only NPZ export, verifying the feature contract."""
    with np.load(Path(path), allow_pickle=False) as fitted:
        if str(fitted["feature_version"]) != FEATURE_VERSION:
            raise ValueError("Incompatible ROI features")
        weights = {key: fitted[key].copy() for key in ("classes","coef","intercept","dataset")}
    if weights["coef"].shape != (len(weights["classes"]), 4273) or weights["intercept"].shape != (len(weights["classes"]),):
        raise ValueError("Invalid ROI model shapes")
    return weights

def predict(model, image, region):
    """Return the fitted source model's most likely class for the supplied ROI."""
    scores = model["coef"] @ features(image, region) + model["intercept"]
    return str(model["classes"][scores.argmax()])
