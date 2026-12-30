#!/usr/bin/env python
"""Click the ablation centers manually (napari).

Run it on a desktop from a folder that holds manifest.tsv and assets/ (written by export_images.py):
    pip install "napari[all]" tifffile pandas
    python annotate_centers.py              # every image without a saved center
    python annotate_centers.py --redo       # every image
    python annotate_centers.py --only <text>  # only animals whose name holds this text

Each image opens with its nuclei and MCP-GFP. Find the ablation center, click it once and press s (or the button):
    s = save the last click and go on    n = go on without saving    b = one image back
    r = remove the clicks                q = quit (every saved center is on disk)

Writes ablation_centers.tsv beside manifest.tsv. cx and cy are full-resolution pixels (the click times ds_xy). A center saved
again is added as a new row, and the last row of an image counts."""
import os, sys, argparse, datetime, getpass, math, traceback
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MAN  = os.path.join(HERE, "manifest.tsv")
OUTC = os.path.join(HERE, "ablation_centers.tsv")
COLS = ["cohort", "animal", "timepoint", "cx", "cy", "ds_xy", "mask_H", "mask_W",
        "annotator", "timestamp", "asset"]
_STR = {"cohort": str, "animal": str, "timepoint": str, "asset": str, "annotator": str, "timestamp": str}


def load_manifest(path=MAN):
    man = pd.read_csv(path, sep="\t", dtype=_STR)
    need = ["cohort", "animal", "timepoint", "asset", "ds_xy", "mask_H", "mask_W"]
    miss = [c for c in need if c not in man.columns]
    if miss:
        raise ValueError(f"{path} is missing columns {miss}")
    for c in ("ds_xy", "mask_H", "mask_W"):
        man[c] = man[c].astype(int)
    return man


def read_done(path=OUTC):
    """Keys (cohort, animal, timepoint) that already have a saved center."""
    if not os.path.exists(path):
        return set()
    prev = pd.read_csv(path, sep="\t", dtype=_STR)
    return {(r.cohort, r.animal, r.timepoint) for r in prev.itertuples()}


def select_todo(man, done, redo=False, only=None):
    return [r for r in man.itertuples()
            if (redo or (r.cohort, r.animal, r.timepoint) not in done)
            and (only is None or only in str(r.animal))]


def click_to_fullres(y, x, ds_xy):
    """napari click (y, x) on the downsampled asset -> (cx, cy) full-resolution pixels."""
    return float(x) * ds_xy, float(y) * ds_xy


def in_frame(cx, cy, mask_W, mask_H, ds_xy):
    """True if the full-res point lies on the displayed asset (pixel j spans [j-0.5, j+0.5] asset px)."""
    lo = -0.5 * ds_xy
    return (lo <= cx <= (math.ceil(mask_W / ds_xy) - 0.5) * ds_xy and
            lo <= cy <= (math.ceil(mask_H / ds_xy) - 0.5) * ds_xy)


def make_row(r, cx, cy, annotator, timestamp):
    return [r.cohort, r.animal, r.timepoint, round(cx, 1), round(cy, 1), int(r.ds_xy),
            int(r.mask_H), int(r.mask_W), annotator, timestamp, r.asset]


def append_row(row, path=OUTC):
    df = pd.DataFrame([row], columns=COLS)
    hdr = not os.path.exists(path)
    df.to_csv(path, sep="\t", mode="a", header=hdr, index=False)


def read_asset(path):
    import tifffile
    return tifffile.imread(path)      # (Z, 2, y, x): [nucleus, MCP]


class Annotator:
    """Goes through the images and saves the clicks"""

    def __init__(self, viewer, todo, asset_dir=os.path.join(HERE, "assets"), outc=OUTC,
                 reader=read_asset, annotator=None, now=None):
        self.viewer, self.todo, self.asset_dir, self.outc = viewer, todo, asset_dir, outc
        self.reader = reader
        self.annotator = annotator or getpass.getuser()
        self.now = now or (lambda: datetime.datetime.now().isoformat(timespec="seconds"))
        self.i = 0

    def load(self, i):
        viewer = self.viewer
        for ly in list(viewer.layers):
            viewer.layers.remove(ly)
        r = self.todo[i]
        stack = self.reader(os.path.join(self.asset_dir, r.asset))  # (Z,2,y,x)
        nuc, mcp = stack[:, 0], stack[:, 1]
        viewer.add_image(mcp, name="MCP", colormap="magma",
                         contrast_limits=[float(np.percentile(mcp, 1)), float(np.percentile(mcp, 99.5))])
        viewer.add_image(nuc, name="nucleus", colormap="green", blending="additive", visible=True,
                         contrast_limits=[float(np.percentile(nuc, 1)), float(np.percentile(nuc, 99.5))])
        viewer.add_points(name="CENTER", ndim=3, size=8, face_color="cyan", border_color="white")
        viewer.dims.set_point(0, nuc.shape[0] // 2)
        viewer.layers.selection.active = viewer.layers["CENTER"]
        viewer.layers["CENTER"].mode = "add"
        viewer.title = (f"[{i+1}/{len(self.todo)}] {r.cohort}/{r.animal}/{r.timepoint}  "
                        f"asset {nuc.shape}  ds={r.ds_xy}  |  s=save+next n=skip b=back r=clear q=quit")
        print(f"--> now showing [{i+1}/{len(self.todo)}] {r.cohort}/{r.animal}/{r.timepoint} "
              f"(click the center, then press s)")

    def advance(self, step):
        self.i += step
        if self.i >= len(self.todo):
            print("all done!"); self.viewer.close(); return
        self.i = max(0, self.i)
        self.load(self.i)

    def save(self):
        r = self.todo[self.i]
        pts = np.asarray(self.viewer.layers["CENTER"].data)
        print(f"[save] {len(pts)} point(s) on CENTER layer")
        if len(pts) == 0:
            print("  -> no point clicked yet. Click the center on the image, then Save.")
            return None
        y, x = float(pts[-1][-2]), float(pts[-1][-1])      # last clicked (…,y,x), downsampled
        cx, cy = click_to_fullres(y, x, r.ds_xy)            # back to full-res frame
        if not in_frame(cx, cy, r.mask_W, r.mask_H, r.ds_xy):
            print(f"  -> point ({x:.1f}, {y:.1f}) is outside the image. Press r, click on the image, then Save.")
            return None
        row = make_row(r, cx, cy, self.annotator, self.now())
        append_row(row, self.outc)
        print(f"  SAVED {r.animal}/{r.timepoint}: cx={cx:.1f} cy={cy:.1f} (full-res px)")
        self.advance(+1)
        return row

    def skip(self):
        print(f"[skip] {self.todo[self.i].animal}/{self.todo[self.i].timepoint}"); self.advance(+1)

    def back(self):
        print("[back]"); self.advance(-1)

    def clear(self):
        self.viewer.layers["CENTER"].data = np.empty((0, 3)); print("[clear] points cleared")

    def quit(self):
        print("[quit] progress saved."); self.viewer.close()


def _safe(fn):
    """fn for a button or a key. Its errors are printed (napari would hide them)"""
    def wrapped(*_a):
        try:
            fn()
        except Exception:
            print("!! callback error:"); traceback.print_exc()
    return wrapped


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true", help="re-annotate even if already saved")
    ap.add_argument("--only", default=None, help="substring filter on animal name")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    man = load_manifest(MAN)
    done = set() if args.redo else read_done(OUTC)
    todo = select_todo(man, done, redo=args.redo, only=args.only)
    if not todo:
        print("Nothing to annotate (all done). Use --redo to redo."); return 0
    print(f"{len(todo)} samples to annotate ({len(done)} already done).")

    import napari
    from magicgui.widgets import PushButton, Container, Label

    viewer = napari.Viewer(title="ablation-center annotator")
    ann = Annotator(viewer, todo)

    _btns = [
        ("✓ Save & Next",     ann.save),
        ("Skip (no save)",    ann.skip),
        ("◀ Back",            ann.back),
        ("Clear point",       ann.clear),
        ("Quit (save+exit)",  ann.quit),
    ]
    _widgets = [Label(value="Click the center on the image, then:")]
    for _text, _fn in _btns:
        _b = PushButton(text=_text); _b.clicked.connect(_safe(_fn)); _widgets.append(_b)
    viewer.window.add_dock_widget(Container(widgets=_widgets), area="right", name="annotate")

    viewer.bind_key("s", _safe(ann.save),  overwrite=True)
    viewer.bind_key("n", _safe(ann.skip),  overwrite=True)
    viewer.bind_key("b", _safe(ann.back),  overwrite=True)
    viewer.bind_key("r", _safe(ann.clear), overwrite=True)
    viewer.bind_key("q", _safe(ann.quit),  overwrite=True)

    ann.load(0)
    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
