"""Movie S1 (first step): the time-lapse with one collagen surface for all 61 frames.

    python one_surface_stack.py <raw.tif> <geometry_dir> <out.tif>

<raw.tif> is the time-lapse as recorded (61 frames x 86 planes x 3 channels, 0.133 um pixels, planes 0.5 um apart). <geometry_dir> holds what
01_image_processing/timelapse_pipeline.py found for it at 0.27 um per pixel: the height of the collagen surface in every frame, the drift
in z and in x and y, and the crop. Here they are applied to the recorded pixels by whole planes and whole pixels, so no intensity changes.

1. Flatten every frame to the collagen surface of that frame, take out the z drift and the x/y drift, crop to 1325 x 1333 pixels.
2. Move every column once more, so that all frames share one surface: the median height of every column over the 61 frames plus one whole
   number of planes per frame. The collagen then lies near plane 66 (counted from 0) and does not flicker from frame to frame.
Planes moved in from outside the stack are 0. The output is an ImageJ hyperstack (TZCYX, uint16, 55.6 GB)."""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import zoom

COLLAGEN = 66
LUT = [np.stack([np.arange(256, dtype=np.uint8) * q for q in rgb]) for rgb in ((0, 0, 1), (0, 1, 0), (1, 0, 1))]


def move(v, k):
    """out[z] = v[z + k] in every column (0 where z + k is outside the stack). v is (z, y, x), k is (y, x)."""
    n, out = len(v), np.zeros_like(v)
    for q in np.unique(k):
        a, b, here = max(0, -q), min(n, n - q), k == q
        if b > a:
            out[a:b, here] = v[a + q:b + q][:, here]
    return out


class Geometry:
    def __init__(self, folder, shape):
        def one(pattern):
            (f,) = Path(folder).glob(pattern)
            return f

        def table(name):
            return json.loads(one(f"*_{name}.json").read_text())
        self.surface = np.load(one("*_z_surfaces_p3.npy"))                                  # frame, y, x
        refs, xy, crop = table("z_refs"), table("xy_drift_transforms"), table("crop_params")
        self.frames, self.shape = len(self.surface), shape[-2:]
        self.scale = shape[-2] / xy["image_shape_yx"][0]                                    # recorded pixels per pipeline pixel
        self.ref = [round(refs[str(t)]) for t in range(self.frames)]
        self.z_drift = [int(v) for v in table("z_drift_shifts")["shifts_slices_applied"]]
        self.xy_drift = [tuple(int(round(int(v) * self.scale)) for v in yx) for yx in xy["translation_int_px"]]
        r, c, h, w = (int(round(crop[q] * self.scale)) for q in ("r0", "c0", "height", "width"))
        self.crop = (..., slice(r, r + h), slice(c, c + w))
        self.k = self.one_surface()

    def height(self, t):
        """The collagen surface of frame t in planes on the recorded pixels."""
        s = self.surface[t]
        return zoom(s, (self.shape[0] / s.shape[0], self.shape[1] / s.shape[1]), order=1)

    def in_place(self, a, t):
        return np.roll(a, self.xy_drift[t], axis=(-2, -1))[self.crop]

    def one_surface(self):
        """Step 2's move of every column per frame."""
        s = np.stack([self.in_place(self.height(t), t).astype(np.float32) for t in range(self.frames)])
        shared = np.median(s, 0)
        k = []
        for t in range(self.frames):
            flattened = self.ref[t] - np.rint(s[t]).astype(np.int64) - self.z_drift[t]
            wanted = np.rint(COLLAGEN - shared).astype(np.int64) - int(np.rint(np.median(s[t] - shared)))
            k.append(flattened - wanted)
        return np.stack(k).astype(np.int16)

    def frame(self, v, t):
        """One channel of frame t, (z, y, x)."""
        v = move(v, np.rint(self.height(t)).astype(np.int64) - self.ref[t])
        v = move(v, np.full(self.shape, self.z_drift[t]))
        return move(self.in_place(v, t), self.k[t].astype(np.int64))


def main(raw, geometry_dir, out):
    raw = tifffile.memmap(raw, mode="r")
    g = Geometry(geometry_dir, raw.shape)
    um = 0.27 / g.scale
    stack = tifffile.memmap(out, shape=(*raw.shape[:3], *g.k.shape[1:]), dtype=np.uint16, imagej=True, resolution=(1 / um, 1 / um),
                            metadata=dict(axes="TZCYX", unit="um", spacing=0.5, finterval=300.0, mode="composite", LUTs=LUT))
    for t in range(g.frames):
        for c in range(raw.shape[2]):
            stack[t, :, c] = g.frame(np.asarray(raw[t, :, c]), t)
        stack.flush()


if __name__ == "__main__":
    main(*sys.argv[1:4])
