#!/usr/bin/env python
"""Hair follicles (step 3): draw the follicles manually in napari on a computer with a screen.

    pip install "napari[all]"
    python draw.py                      # inside the packet folder (packet.py). Opens the next image without a drawing

Reads items/<image>.npz and writes the drawing to results/<image>.npz. Buttons in the window and keys: n new follicle, f delete
one, s save and next, b save and back, d skip.
"""
import argparse
import csv
import traceback
from pathlib import Path
import numpy as np


def load_manifest(pkt_dir):
    with (Path(pkt_dir) / "manifest.csv").open() as f:
        return list(csv.DictReader(f))


def read_progress(progress_path):
    rows = {}
    p = Path(progress_path)
    if p.exists():
        with p.open() as f:
            for r in csv.DictReader(f):
                rows[r["key"]] = r["status"]
    return rows


def append_progress(progress_path, key, status, n=""):
    p = Path(progress_path)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["key", "status", "n", "ts"])
        w.writerow([key, status, n, ""])


def build_local_layers(item):
    """Pure helper (no napari): layer specs for one loaded item npz dict."""
    shg = np.asarray(item["shg_mip"], dtype=np.float32)
    p2, p98 = np.percentile(shg, (2, 98))
    spec = [{"type": "image", "name": "SHG MIP", "data": shg,
             "kwargs": {"colormap": "gray", "contrast_limits": [float(p2), float(p98)]}}]
    if "h2b_mip" in item:
        h = np.asarray(item["h2b_mip"], dtype=np.float32)
        n2, n98 = np.percentile(h, (2, 98))
        spec.append({"type": "image", "name": "H2B MIP", "data": h,
                     "kwargs": {"colormap": "magenta", "blending": "additive",
                                "contrast_limits": [float(n2), float(n98)], "opacity": 0.8,
                                "visible": False}})  # hidden at first
    spec.append({"type": "labels", "name": "Follicles",
                 "data": np.asarray(item["seed_labels"]).astype(np.int32).copy(),
                 "kwargs": {}})
    return spec


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Draw hair follicles (napari)")
    ap.add_argument("--packet", type=Path, default=here, help="packet folder (default: this folder)")
    ap.add_argument("--redo", default="",
                    help="images to open again (separated by commas)")
    args = ap.parse_args(argv)
    redo = {s.strip() for s in args.redo.split(",") if s.strip()}
    pkt = args.packet
    items_dir, results_dir = pkt / "items", pkt / "results"
    results_dir.mkdir(exist_ok=True)
    progress = pkt / "progress.csv"

    manifest = load_manifest(pkt)
    done = read_progress(progress)

    def _is_done(m):
        
        if m["slug"] in redo:
            return False
        return done.get(m["key"]) == "done" or (results_dir / f"{m['slug']}.npz").exists()

    pending = [m for m in manifest if not _is_done(m)]
    if not pending:
        print(f"[+] all {len(manifest)} timepoints done.")
        return
    print(f"[+] {len(manifest) - len(pending)}/{len(manifest)} done; "
          f"{len(pending)} to go.")

    import napari
    try:
        from napari.utils.notifications import show_info
    except Exception:
        def show_info(msg):
            print(msg)
    viewer = napari.Viewer(title="Hair follicles")
    state = {"i": 0}

    def _n_follicles(labels):
        u = np.unique(labels)
        return int((u != 0).sum())

    def load(i):
        viewer.layers.clear()
        m = pending[i]
        item = dict(np.load(items_dir / f"{m['slug']}.npz", allow_pickle=False))
        # an image drawn before opens with its drawing
        rp = results_dir / f"{m['slug']}.npz"
        if rp.exists():
            item["seed_labels"] = np.load(rp, allow_pickle=False)["labels"]
        viewer.title = f"Hair follicles — {m['key']}  [{i + 1}/{len(pending)}]"
        foll = None
        for s in build_local_layers(item):
            if s["type"] == "image":
                viewer.add_image(s["data"], name=s["name"], **s["kwargs"])
            else:
                foll = viewer.add_labels(s["data"], name=s["name"])
        # ready to paint a new follicle
        foll.opacity = 0.5
        foll.mode = "paint"
        foll.selected_label = int(np.asarray(foll.data).max()) + 1
        try:
            foll.brush_size = 80
        except Exception:
            pass

        # a right click on a follicle removes it
        @foll.mouse_drag_callbacks.append
        def _rmb_delete(layer, event):
            if getattr(event, "button", 1) != 2:   # 2 = right mouse button
                return
            try:
                v = int(layer.get_value(event.position, world=True))
            except Exception:
                v = 0
            if v:
                d = np.asarray(layer.data)
                d[d == v] = 0
                layer.data = d
                show_info(f"deleted follicle (label {v})")

        viewer.layers.selection.active = foll
        state["foll"] = foll
        show_info(f"{m['key']}  [{i + 1}/{len(pending)}] — {_n_follicles(foll.data)} follicles. "
                  f"'n'=new  'f'=delete  's'=save+next  'b'=save+back  'd'=skip")
        print(f"  [{i + 1}/{len(pending)}] {m['key']}  (seed={m['n_seed']} follicles)")

    def _advance():
        if state["i"] + 1 < len(pending):
            state["i"] += 1
            load(state["i"])
        else:
            print("[+] reached the last timepoint — closing.")
            viewer.close()

    def new_follicle(_=None):
        foll = state["foll"]
        foll.selected_label = int(np.asarray(foll.data).max()) + 1
        foll.mode = "paint"
        show_info(f"New follicle = label {foll.selected_label}. Paint it.")

    def delete_region(_=None):
        # fill with label 0: one click removes a whole follicle
        foll = state["foll"]
        try:
            foll.contiguous = True
        except Exception:
            pass
        foll.selected_label = 0
        foll.mode = "fill"
        show_info("Delete mode: click a follicle to remove the WHOLE region.")

    def _save_current():
        m = pending[state["i"]]
        labels = np.asarray(state["foll"].data).astype(np.int32)
        n = _n_follicles(labels)
        np.savez_compressed(results_dir / f"{m['slug']}.npz",
                            key=np.array(m["key"]), labels=labels)
        append_progress(progress, m["key"], "done", n=n)
        show_info(f"✓ Saved {m['key']} — {n} follicles → results/{m['slug']}.npz")
        print(f"  saved {m['key']} ({n} follicles) → results/{m['slug']}.npz")

    def save_next(_=None):
        _save_current()
        _advance()

    def go_back(_=None):
        # save this visit, then open the one before it
        _save_current()
        if state["i"] > 0:
            state["i"] -= 1
            load(state["i"])
        else:
            show_info("already at the first timepoint")

    def skip_next(_=None):
        print(f"  skipped {pending[state['i']]['key']}")
        _advance()

    def _safe(fn):
        # for keys and buttons: their arguments are not used, and an error is printed
        def wrapped(*_a):
            try:
                fn()
            except Exception:
                print("!! callback error:"); traceback.print_exc()
        return wrapped

    # the buttons work always. The keys below work only while the image has the focus
    try:
        from magicgui.widgets import PushButton, Container, Label
        _btns = [
            ("＋ New follicle (n)", new_follicle),
            ("✗ Delete mode (f)", delete_region),
            ("✓ Save & Next (s)", save_next),
            ("◀ Save & Back (b)", go_back),
            ("Skip — no save (d)", skip_next),
        ]
        _widgets = [Label(value="Right-click a follicle on the image = delete it.")]
        for _text, _fn in _btns:
            _b = PushButton(text=_text); _b.clicked.connect(_safe(_fn)); _widgets.append(_b)
        viewer.window.add_dock_widget(Container(widgets=_widgets), area="right", name="HF annotate")
    except Exception:
        print("!! could not add dock-widget buttons (keys still work):"); traceback.print_exc()

    viewer.bind_key("s", _safe(save_next), overwrite=True)
    viewer.bind_key("d", _safe(skip_next), overwrite=True)
    viewer.bind_key("n", _safe(new_follicle), overwrite=True)
    viewer.bind_key("f", _safe(delete_region), overwrite=True)
    viewer.bind_key("b", _safe(go_back), overwrite=True)
    load(0)
    print("    Buttons (right dock) work always; keys work when the image is focused:")
    print("    'n'=new follicle  'f'=delete one (click)  's'=save+next  'b'=save+back  'd'=skip+next.")
    napari.run()


if __name__ == "__main__":
    main()
