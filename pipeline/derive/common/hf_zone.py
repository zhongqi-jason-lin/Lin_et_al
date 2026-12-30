"""The interfollicular rule of the image pipeline (01_image_processing/revisit_pipeline.py) for a field imaged once.

A nucleus is in the interfollicular epidermis (in_valid_ife) when its center, rounded to the pixel grid, lies outside
every manually drawn follicle outline dilated by a disk of 10 um (37 pixels of 0.27 um)."""
import numpy as np
from scipy.ndimage import binary_dilation
from skimage.morphology import disk

FOLLICLE_DILATION_UM = 10.0
PIXEL_SIZE_UM = 0.27


def dilation_px(radius_um=FOLLICLE_DILATION_UM, pixel_um=PIXEL_SIZE_UM):
    return int(round(radius_um / pixel_um))


def follicle_zone(mask):
    """The excluded zone: the outlined follicles (2-D bool mask) after each is dilated by disk(dilation_px())."""
    mask = np.asarray(mask, bool)
    zone = np.zeros(mask.shape, bool)
    if mask.any():
        zone |= binary_dilation(mask, structure=disk(dilation_px()))
    return zone


def in_valid_ife(zone, cy, cx):
    """Per nucleus: True when its rounded center (row cy, column cx; clipped to the field) is outside the zone."""
    yy = np.clip(np.rint(np.asarray(cy, float)).astype(int), 0, zone.shape[0] - 1)
    xx = np.clip(np.rint(np.asarray(cx, float)).astype(int), 0, zone.shape[1] - 1)
    return ~zone[yy, xx]
