"""Mark the columns of epidermal differentiation units (EDUs) manually on the 3D nuclei in napari.

    python column_annotator.py <set>                   # open the next sample without a correction
    python column_annotator.py <set> <sample>          # open this sample
    python column_annotator.py <set> --only <prefix>   # only the samples whose name starts so
    python column_annotator.py                         # list the sets

A set is a folder beside this script with bundles/<sample>_bundle.npz (the nucleus masks and the columns found automatically).
Every nucleus is shown in the color of its column: yellow is the cap (the top cell), gray belongs to no column. A click on a
nucleus makes it a cap, a click on a cap removes its column, and the columns are built again at once (grow_columns).
's' or the button saves <set>/corrected/ and opens the next sample.
"""
import sys, json, collections
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
# A column starts with every nucleus within 5 um of the axis of its cap. It then grows by the nuclei that touch one of its members,
# lie up to 10 um from the axis and are not higher than the cap. Nuclei count as disks of 4.5 um radius.
SEED_R, OVL, RAD = 5.0, 1.0, 4.5
R_TUBE = 10.0


def grow_columns(xy, depth, capidx, rad):
    capidx = np.asarray(capidx, int)
    cap_xy = xy[capidx]; cap_depth = depth[capidx]
    rmax = rad.max()
    dnc, nci = cKDTree(cap_xy).query(xy)
    col = np.where(dnc <= SEED_R, nci, -1).astype(int)
    tree = cKDTree(xy)
    for _ in range(25):
        members = np.where(col >= 0)[0]
        proposals = collections.defaultdict(set)
        for i in members:
            ci = col[i]
            for j in tree.query_ball_point(xy[i], rad[i] + rmax):
                if col[j] >= 0:
                    continue
                if (np.hypot(*(xy[j] - xy[i])) <= OVL * (rad[i] + rad[j])
                        and depth[j] <= cap_depth[ci] + 1e-6
                        and np.hypot(*(xy[j] - cap_xy[ci])) <= R_TUBE):
                    proposals[j].add(ci)
        if not proposals:
            break
        for j, cols in proposals.items():
            col[j] = min(cols, key=lambda c: np.hypot(*(xy[j] - cap_xy[c])))
    return col


def load_bundle(sample, base=None):
    base = Path(base) if base is not None else HERE
    z = np.load(base / "bundles" / f"{sample}_bundle.npz", allow_pickle=True)
    b = {k: z[k] for k in z.files}
    for k in ("sample", "cohort", "roi"):
        b[k] = str(b[k])
    b["dxy"], b["dz"], b["z0"] = float(b["dxy"]), float(b["dz"]), int(b["z0"])
    b["label2idx"] = {int(l): i for i, l in enumerate(b["label"])}
    return b


def recompute(b, cap_cell_idx):
    xy = np.column_stack([b["x_um"], b["y_um"]]).astype(float)
    depth = b["depth_um"].astype(float)
    cap_cell_idx = np.asarray(cap_cell_idx, int)
    if len(cap_cell_idx) == 0:
        return np.zeros(len(xy), int), np.zeros(len(xy), bool)
    col = grow_columns(xy, depth, cap_cell_idx, np.full(len(xy), RAD))
    column_id = np.where(col >= 0, col + 1, 0)
    is_cap = np.zeros(len(xy), bool); is_cap[cap_cell_idx] = True
    return column_id, is_cap


def save_corrected(b, cap_labels, outdir=None):
    import pandas as pd
    outdir = Path(outdir) if outdir else (HERE / "corrected")
    outdir.mkdir(parents=True, exist_ok=True)
    cap_idx = [b["label2idx"][int(l)] for l in cap_labels if int(l) in b["label2idx"]]
    column_id, is_cap = recompute(b, cap_idx)
    df = pd.DataFrame({"label": b["label"], "x_um": b["x_um"], "y_um": b["y_um"],
                       "depth_um": b["depth_um"], "column_id": column_id, "is_cap": is_cap})
    fc = outdir / f"{b['sample']}_columns_corrected.csv"; df.to_csv(fc, index=False)
    df[df.is_cap][["label", "x_um", "y_um"]].to_csv(outdir / f"{b['sample']}_caps_corrected.csv", index=False)
    n_orig = int(b["is_cap"].sum())
    meta = dict(sample=b["sample"], n_columns=int(is_cap.sum()), n_columns_original=n_orig,
                delta=int(is_cap.sum()) - n_orig, pct_in_col=float(100 * (column_id > 0).mean()))
    (outdir / f"{b['sample']}_edit_summary.json").write_text(json.dumps(meta, indent=2))
    return fc, meta


_PALETTE = np.array([
    [0.90, 0.60, 0.00], [0.35, 0.70, 0.90], [0.00, 0.60, 0.50], [0.95, 0.45, 0.75],
    [0.00, 0.45, 0.70], [0.80, 0.40, 0.00], [0.55, 0.80, 0.30], [0.55, 0.34, 0.75],
    [0.34, 0.71, 0.55], [0.84, 0.37, 0.30], [0.47, 0.67, 0.19], [0.63, 0.29, 0.64],
])
CAP_COLOR = [1.0, 0.85, 0.10, 1.0]
INTERSTITIAL = [0.45, 0.45, 0.45, 0.5]


def color_dict(b, column_id, is_cap):
    """label -> RGBA: yellow cap · palette-per-column member · gray interstitial."""
    d = {}
    for lab, cid, cap in zip(b["label"], column_id, is_cap):
        lab = int(lab)
        if cap:
            d[lab] = CAP_COLOR
        elif cid > 0:
            d[lab] = [*_PALETTE[(cid - 1) % len(_PALETTE)], 0.8]
        else:
            d[lab] = INTERSTITIAL
    return d


def _apply_colors(layer, cdict):
    """Direct label coloring across napari versions (0.5 DirectLabelColormap, else 0.4 color dict)."""
    try:
        from napari.utils.colormaps import DirectLabelColormap
        layer.colormap = DirectLabelColormap(color_dict={**{int(k): v for k, v in cdict.items()},
                                                         0: [0, 0, 0, 0], None: [0, 0, 0, 0]})
        return
    except Exception:
        pass
    try:
        layer.color_mode = "direct"
        layer.color = cdict
    except Exception as e:
        print("[warn] could not set label colors:", e)


def initial_caps(b, base, sample):
    """Resume from a prior correction (corrected/<sample>_caps_corrected.csv) if it exists,
    else start from the bundle's auto-detected caps."""
    f = Path(base) / "corrected" / f"{sample}_caps_corrected.csv"
    if f.exists():
        import pandas as pd
        labs = set(int(l) for l in pd.read_csv(f)["label"] if int(l) in b["label2idx"])
        if labs:
            return labs, "corrected"
    return set(int(l) for l in b["label"][b["is_cap"]]), "auto"


_SUFFIX = "_bundle.npz"


def list_items(base, only=None):
    """Sorted sample names in a set's bundles/ = the sequential annotation queue order
    (only the names starting with `only` when it is given)."""
    names = sorted(p.name[:-len(_SUFFIX)] for p in (Path(base) / "bundles").glob("*" + _SUFFIX))
    return [s for s in names if only is None or s.startswith(only)]


def item_done(base, sample):
    """A sample is DONE once its corrected CSV exists."""
    return (Path(base) / "corrected" / f"{sample}_columns_corrected.csv").exists()


def first_pending(base, order):
    """Index of the earliest not-yet-annotated item, or None if all done."""
    for i, s in enumerate(order):
        if not item_done(base, s):
            return i
    return None


def progress_text(base, order, cur_idx):
    """Multi-line ✓/○ checklist so it's obvious which samples are done vs pending."""
    n_done = sum(item_done(base, s) for s in order)
    lines = [f"Progress: {n_done}/{len(order)} annotated"]
    for i, s in enumerate(order):
        lines.append(f"  {'✓' if item_done(base, s) else '○'} {s}{'   ◀ current' if i == cur_idx else ''}")
    return "\n".join(lines)


def launch_queue(base, start_sample=None, only=None):
    """Sequential annotator: open the next pending bundle. Save goes on to the next one."""
    base = Path(base)
    order = list_items(base, only)
    if not order:
        sys.exit(f"no bundles in {base}/bundles/" + (f" starting with '{only}'" if only else ""))
    import napari
    from magicgui.widgets import PushButton, Container, Label
    if start_sample and start_sample in order:
        idx0 = order.index(start_sample)
    else:
        fp = first_pending(base, order)
        idx0 = fp if fp is not None else 0

    v = napari.Viewer(title="EDU column annotator (3D)", ndisplay=3)
    st = {"idx": idx0, "b": None, "caps": set(), "lyr": None}
    status = Label(value="")
    progress = Label(value="")

    def refresh_colors():
        b = st["b"]
        idx = [b["label2idx"][l] for l in st["caps"] if l in b["label2idx"]]
        c, ic = recompute(b, idx)
        _apply_colors(st["lyr"], color_dict(b, c, ic))
        d = len(st["caps"]) - int(b["is_cap"].sum())
        status.value = (f"[{st['idx']+1}/{len(order)}]  {b['sample']}  —  {len(st['caps'])} columns "
                        f"({'+' if d >= 0 else ''}{d} vs auto) · {100*(c>0).mean():.0f}% cells in a column")

    def on_click(layer, event):
        dragged = False
        yield
        while event.type == "mouse_move":
            dragged = True
            yield
        if dragged:
            return
        try:
            val = layer.get_value(event.position, view_direction=event.view_direction,
                                  dims_displayed=event.dims_displayed, world=True)
        except TypeError:
            val = layer.get_value(event.position, world=True)
        if not val:
            return
        lab = int(val)
        st["caps"].discard(lab) if lab in st["caps"] else st["caps"].add(lab)
        refresh_colors()

    def load(i):
        st["idx"] = i
        sample = order[i]
        b = load_bundle(sample, base)
        caps0, src = initial_caps(b, base, sample)
        st["b"], st["caps"] = b, caps0
        while len(v.layers):            # rebuild layers for the new bundle
            v.layers.pop()
        if "h2b" in b:
            h = b["h2b"]
            hs = (b["dz"], b["mask"].shape[1] * b["dxy"] / h.shape[1],
                  b["mask"].shape[2] * b["dxy"] / h.shape[2])
            v.add_image(h, name="H2B", colormap="gray", scale=hs, blending="additive", opacity=0.9)
        lyr = v.add_labels(b["mask"], name="cells (click to add/remove column)",
                           scale=(b["dz"], b["dxy"], b["dxy"]), opacity=0.7)
        lyr.mode = "pan_zoom"
        lyr.mouse_drag_callbacks.append(on_click)
        st["lyr"] = lyr
        v.title = f"EDU column annotator — {base.name}/{sample}  [{src}]"
        refresh_colors()
        progress.value = progress_text(base, order, i)
        print(f"[{i+1}/{len(order)}] {sample} [{src}] — {len(st['caps'])} columns, {len(b['label'])} cells")

    def do_save(advance=True):
        fc, meta = save_corrected(st["b"], st["caps"], base / "corrected")
        print(f"[saved] {fc.name}  ({meta['n_columns']} cols, Δ{meta['delta']:+d})")
        progress.value = progress_text(base, order, st["idx"])
        if not advance:
            status.value = f"SAVED {fc.name} (stayed)"
            return
        nxt = first_pending(base, order)
        if nxt is None:
            status.value = "ALL DONE — every sample annotated. You can close the window."
            progress.value = progress_text(base, order, -1)
        else:
            load(nxt)

    def do_skip():
        load((st["idx"] + 1) % len(order))

    def do_prev():
        load((st["idx"] - 1) % len(order))

    def do_reset():
        st["caps"] = set(int(l) for l in st["b"]["label"][st["b"]["is_cap"]])   # revert to AUTO
        refresh_colors()

    save_next = PushButton(text="✓ Save & next ▶"); save_next.clicked.connect(lambda: do_save(True))
    save_stay = PushButton(text="Save (stay)"); save_stay.clicked.connect(lambda: do_save(False))
    skip_btn = PushButton(text="Skip ▶ (no save)"); skip_btn.clicked.connect(do_skip)
    prev_btn = PushButton(text="◀ Prev"); prev_btn.clicked.connect(do_prev)
    reset_btn = PushButton(text="Reset to auto"); reset_btn.clicked.connect(do_reset)
    v.window.add_dock_widget(
        Container(widgets=[status, save_next, save_stay, skip_btn, prev_btn, reset_btn, progress]),
        area="right", name="Column editor")
    try:
        v.bind_key("s", lambda _v: do_save(True), overwrite=True)
    except Exception as exc:
        print(f"[keybind] 's' not bound ({exc})")
    load(idx0)
    napari.run()


if __name__ == "__main__":
    sets = sorted(p.name for p in HERE.iterdir() if (p / "bundles").is_dir())
    args, only = sys.argv[1:], None
    if "--only" in args:
        i = args.index("--only")
        if i + 1 >= len(args):
            sys.exit("--only needs the start of a sample's name")
        only = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(f"usage: python column_annotator.py <set> [sample] [--only <prefix>]\nsets: {' '.join(sets) or '(none)'}")
    setname = args[0]
    if setname not in sets:
        sys.exit(f"unknown set '{setname}'. sets: {' '.join(sets)}")
    launch_queue(HERE / setname, args[1] if len(args) > 1 else None, only=only)
