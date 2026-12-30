#!/usr/bin/env python
"""Follow single cells manually from 0 h to 12 h and 24 h in 3D (napari). The tables of Fig. 4 E to G were made with it.

    pip install "napari[all]" pandas        # Python 3.10 or later
    python annotate.py                      # from a folder that holds annotation_queue.csv and patch/

Each cell of the queue is shown at 0 h with a cyan cross. Go to 12 h, click the same cell, go to 24 h, click it again, then
Save. When the cell divided, choose Divide and click both daughters. Lost, Can't tell and Bad segmentation are buttons. The nuclei
(H2B) and the transcripts (MCP-GFP) are shown at the true scale (0.27 um in x and y, 0.50 um in z), and the three visits are aligned
to the collagen, so a cell that did not move keeps its place. If matcher_pred.json lies in the folder, the automatic guess is shown in
magenta and can be accepted (Agree). --blind hides it.
Every saved cell is appended to annotations.csv. A new start goes on with the first cell not yet saved."""
from __future__ import annotations
import argparse
import getpass
import json
from pathlib import Path

import numpy as np
import pandas as pd

# voxel size
XY_UM, Z_UM = 0.27, 0.50


def pick_label_along_ray(vol, scale, origin_world, direction_world, *,
                         step_frac=0.5, max_steps=4000):
    """First non-zero label a camera ray hits. ``vol`` is (Z,Y,X) int labels;
    ``scale``=(sz,sy,sx) world units/voxel; ``origin_world``/``direction_world``
    the ray in world coords. Returns the label, or 0 if the ray misses."""
    vol = np.asarray(vol)
    Z, Y, X = vol.shape
    scale = np.asarray(scale, float)
    o = np.asarray(origin_world, float) / scale
    d = np.asarray(direction_world, float) / scale
    n = np.linalg.norm(d)
    if n == 0:
        return 0
    d = d / n
    for s in range(max_steps):
        p = o + d * (s * step_frac)
        zi, yi, xi = (int(round(p[0])), int(round(p[1])), int(round(p[2])))
        if 0 <= zi < Z and 0 <= yi < Y and 0 <= xi < X:
            v = int(vol[zi, yi, xi])
            if v != 0:
                return v
        elif s * step_frac > (Z + Y + X) * 2:
            break
    return 0


def resolve_fate(child_labels, flag, confirm_daughters=False):
    """Resolve picks + flag into a fate.

    When ``confirm_daughters`` is True (24h after a 12h divide), 2 picks mean that both daughters persisted.
    They do not mean another division."""
    if flag == "seg_unusable":
        return ("segmentation_unusable", list(child_labels))
    if flag == "lost":
        return ("both_lost" if confirm_daughters else "delaminate", [])
    if flag == "ambiguous":
        return ("ambiguous", [])
    k = len(child_labels)
    if confirm_daughters:
        if k >= 2:
            return ("persist_both", list(child_labels[:2]))
        if k == 1:
            return ("persist_one", list(child_labels))
        return ("ambiguous", [])
    if k == 1:
        return ("persist", list(child_labels))
    if k >= 2:
        return ("divide", list(child_labels[:2]))
    return ("ambiguous", [])


def resolve_track_steps(clicks_by_t, flags_by_t, tps):
    """Clicks bucketed by displayed visit index {1:[..],2:[..]} -> one
    {step, fate, child_labels} per step (0->1, 1->2)."""
    steps = []
    prev_fate = None
    for ti in (1, 2):
        if ti >= len(tps):
            break
        confirm = (prev_fate == "divide")
        fate, kids = resolve_fate(clicks_by_t.get(ti, []), flags_by_t.get(ti),
                                  confirm_daughters=confirm)
        steps.append({"step": f"{tps[ti-1]}->{tps[ti]}", "fate": fate,
                      "child_labels": kids})
        prev_fate = fate
    return steps


def _lab_str(labels):
    return ";".join(str(int(x)) for x in labels)


class TrackRecorder:
    """One annotated track-step; the blinded fields freeze at commit."""

    def __init__(self, *, gt_track_id, cohort, animal, roi, step, parent_label,
                 t0_call, t0_pi3d, stratum, annotator):
        self.meta = dict(gt_track_id=gt_track_id, cohort=cohort, animal=animal,
                         roi=roi, step=step, parent_label=parent_label,
                         t0_call=t0_call, t0_pi3d=t0_pi3d, stratum=stratum,
                         annotator=annotator)
        self._blinded = None
        self.telemetry = dict(n_picks=0, n_repicks=0, n_pick_failures=0,
                              used_2d_pane=False)

    def commit_blinded(self, *, child_labels, fate, confidence, commit_timestamp=""):
        if self._blinded is not None:
            raise RuntimeError("blinded record already frozen; cannot re-commit")
        self._blinded = dict(child_labels=list(child_labels), fate=fate,
                             confidence=confidence, commit_timestamp=commit_timestamp)

    def to_row(self):
        b = self._blinded or {}
        return {
            **self.meta,
            "blinded_child_labels": _lab_str(b.get("child_labels", [])),
            "blinded_fate": b.get("fate", ""),
            "blinded_confidence": b.get("confidence", ""),
            "commit_timestamp": b.get("commit_timestamp", ""),
            **self.telemetry,
        }


def _disp_for_true_label(tp_map, true_label):
    """Reverse a maps[tp] {display_id:true_label} dict -> the display id (int) for
    a given true label, or 0 if absent."""
    for disp, lab in tp_map.items():
        if int(lab) == int(true_label):
            return int(disp)
    return 0


_CENTROID_CACHE = {}  # (vol-buffer-ptr, disp_id) -> (z,y,x) or None


def _centroid_zyx(vol3d, disp_id):
    """Center (z, y, x) of a label in one visit's masks. It is kept after the first call (a search takes ~0.1 s)"""
    disp_id = int(disp_id)
    key = (vol3d.ctypes.data, disp_id)
    cached = _CENTROID_CACHE.get(key, False)
    if cached is not False:
        return cached
    idx = np.argwhere(vol3d == disp_id)
    cz = None if idx.size == 0 else idx.mean(axis=0)  # (z,y,x)
    _CENTROID_CACHE[key] = cz
    return cz


def launch_track_annotate(packet_npz, queue_csv, out_csv, *, z_exag=1.0, fov_zoom=5.0,
                          matcher_pred_json=None, show_matcher=True):
    """The napari window. z_exag stretches z for picking. matcher_pred_json: {track: {visit index: [labels]}}, the automatic
    guess (by default matcher_pred.json beside the packet). show_matcher=False hides it."""
    import napari
    from magicgui.widgets import Container, Label, PushButton

    z = np.load(packet_npz, allow_pickle=True)
    mask, nuc = z["mask"], z["nuc"]
    mcp = z["mcp"] if "mcp" in z.files else None    # K10MS2/MCP reporter
    def _clim(a):
        v = a[a > 0]
        return ([float(np.percentile(v, 1)), float(np.percentile(v, 99.5))]
                if v.size else [0.0, 1.0])
    tps = [str(t) for t in z["tps"]]
    bm_anchored = bool(z["bm_anchored"]) if "bm_anchored" in z.files else False
    raw = json.loads((Path(packet_npz).parent / "maps.json").read_text())
    maps = {tp: raw[tp] for tp in tps if tp in raw}
    matcher_pred = {}
    if show_matcher:
        if matcher_pred_json is None:
            sib = Path(packet_npz).parent.parent / "matcher_pred.json"
            matcher_pred_json = str(sib) if sib.exists() else None
        if matcher_pred_json and Path(matcher_pred_json).exists():
            try:
                matcher_pred = json.loads(Path(matcher_pred_json).read_text())
                print(f"[annotate] loaded matcher predictions for {len(matcher_pred)} tracks from {matcher_pred_json}")
            except Exception as exc:
                print(f"[annotate] could not load matcher predictions: {exc}")
                matcher_pred = {}
        else:
            print("[annotate] no matcher_pred.json found — guided overlay disabled")
    queue = pd.read_csv(queue_csv)
    done = set(pd.read_csv(out_csv)["gt_track_id"]) if Path(out_csv).exists() else set()
    todo = queue[~queue["gt_track_id"].isin(done)].reset_index(drop=True)
    # Track committed IDs in order so "prev cell" can undo the last one
    _committed_ids = list(done)
    if len(todo) == 0:
        print("[annotate] every cell in the queue is already in", out_csv,
              "- nothing to do.")
        return

    viewer = napari.Viewer(title="track-a-cell")
    viewer.dims.ndisplay = 3
    scale = (1.0, float(Z_UM) * float(z_exag), float(XY_UM), float(XY_UM))

    viewer.add_image(nuc, name="H2B nuclei", colormap="gray",
                     scale=scale, rendering="attenuated_mip", opacity=0.9,
                     contrast_limits=_clim(nuc), blending="additive")
    if mcp is not None:
        viewer.add_image(mcp, name="MCP reporter", colormap="green",
                         scale=scale, rendering="attenuated_mip", opacity=0.6,
                         contrast_limits=_clim(mcp), blending="additive")
    # only the selected cell is colored
    lbl = viewer.add_labels(mask, name="target cell", scale=scale, opacity=0.6)
    lbl.show_selected_label = True
    # cyan cross: where the cell was at 0 h
    ref = viewer.add_points(np.empty((0, 4)), name="0h position", scale=scale,
                            face_color="cyan", symbol="cross", size=8, opacity=0.9)
    # yellow rings: every cell clicked at this visit
    picks = viewer.add_points(np.empty((0, 4)), name="my picks", scale=scale,
                              face_color="yellow", symbol="ring", size=15, opacity=0.95)
    # magenta: the automatic guess
    mpred_vol = np.zeros(mask.shape, dtype=np.uint8) if matcher_pred else None
    mpred_layer = None
    if matcher_pred:
        mpred_layer = viewer.add_image(
            mpred_vol, name="matcher's guess", scale=scale,
            colormap="magenta", contrast_limits=[0, 1], opacity=0.45,
            rendering="attenuated_mip", blending="additive")

    st = {"row": 0, "clicks_by_t": {1: [], 2: []}, "flag_by_t": {1: None, 2: None},
          "sel_by_t": {0: 0, 1: 0, 2: 0},
          "divide_mode_by_t": {1: False, 2: False},
          # after a division at 12 h, two clicks at 24 h are the two daughters
          "confirm_daughters_by_t": {1: False, 2: False},
          "n_picks": 0, "n_repicks": 0, "n_fail": 0, "used2d": False,
          "zoom_target": None}

    title = Label(value="")
    instr = Label(value="")
    legend = Label(value=(
        "cyan cross = 0h target.  faint magenta = matcher's guess.  yellow ring = YOUR pick.\n"
        "Default = PERSIST: new click REPLACES. For DIVIDE: ✱ Mark as divide (d) then 2 clicks.\n"
        "✓ Agree (g) one-clicks the matcher's guess. Click same cell again = undo."))

    def _restore_annotations_from_rows(saved_rows):
        """Restore clicks/flags/picks from saved annotation rows (a DataFrame).

        Parses blinded_fate + blinded_child_labels per step and populates
        clicks_by_t / flag_by_t / sel_by_t / divide_mode + visual pick rings."""
        step_to_ti = {"0h->12h": 1, "12h->24h": 2}
        for _, row in saved_rows.iterrows():
            ti = step_to_ti.get(str(row.get("step", "")))
            if ti is None or ti >= len(tps):
                continue
            fate = str(row.get("blinded_fate", ""))
            kids_str = str(row.get("blinded_child_labels", ""))
            kids = [int(float(x)) for x in kids_str.split(";") if x.strip()] if kids_str else []

            if fate in ("delaminate", "both_lost"):
                st["flag_by_t"][ti] = "lost"
                if ti == 1:
                    st["flag_by_t"][2] = "lost"
            elif fate == "ambiguous":
                st["flag_by_t"][ti] = "ambiguous"
                if ti == 1:
                    st["flag_by_t"][2] = "ambiguous"
            elif fate == "segmentation_unusable":
                st["flag_by_t"][ti] = "seg_unusable"
                if ti == 1:
                    st["flag_by_t"][2] = "seg_unusable"

            if fate == "divide":
                st["divide_mode_by_t"][ti] = True
            if fate in ("persist_both", "persist_one"):
                st["confirm_daughters_by_t"][ti] = True
                st["divide_mode_by_t"][ti] = True

            for true_lab in kids:
                disp = _disp_for_true_label(maps[tps[ti]], int(true_lab))
                if disp == 0:
                    continue
                st["clicks_by_t"][ti].append(int(true_lab))
                st["sel_by_t"][ti] = int(disp)
                cz = _centroid_zyx(mask[ti], int(disp))
                if cz is not None:
                    new = np.array([[float(ti), float(cz[0]), float(cz[1]), float(cz[2])]])
                    picks.data = np.vstack([picks.data, new]) if len(picks.data) else new

    def _prev_cell():
        """Undo the last committed cell, go back, and restore its picks."""
        if not _committed_ids:
            instr.value = "No previous cell to go back to."
            return
        last_id = _committed_ids.pop()
        # Read saved annotations BEFORE deleting from CSV
        saved_rows = pd.DataFrame()
        if Path(out_csv).exists():
            df = pd.read_csv(out_csv)
            saved_rows = df[df["gt_track_id"] == last_id].copy()
            df = df[df["gt_track_id"] != last_id]
            df.to_csv(out_csv, index=False)
        # Re-queue this track
        nonlocal todo
        prev_row = queue[queue["gt_track_id"] == last_id].iloc[0:1]
        todo = pd.concat([prev_row, todo.iloc[st["row"]:]], ignore_index=True)
        st["row"] = 0
        _start(0)
        # Restore previous picks/flags from the saved rows
        if len(saved_rows):
            _restore_annotations_from_rows(saved_rows)
        _refresh_selection()
        _refresh_divide_button()
        instr.value = _instr_for_tp()
        print(f"[prev] went back to {last_id} — previous picks restored")

    def _sync_confirm_daughters():
        """If 12h is a divide with 2 picks, auto-enter confirm-daughters at 24h."""
        if st["divide_mode_by_t"].get(1) and len(st["clicks_by_t"].get(1, [])) >= 2:
            if not st["confirm_daughters_by_t"].get(2):
                st["confirm_daughters_by_t"][2] = True
                st["divide_mode_by_t"][2] = True  # accumulate mode for 2 picks
                print("[auto] 12h divide → 24h confirm-daughters mode ON")
        elif not st["divide_mode_by_t"].get(1):
            if st["confirm_daughters_by_t"].get(2):
                st["confirm_daughters_by_t"][2] = False
                st["divide_mode_by_t"][2] = False

    def _refresh_selection():
        t = int(viewer.dims.current_step[0])
        lbl.selected_label = int(st["sel_by_t"].get(t, 0))

    def _instr_for_tp():
        t = int(viewer.dims.current_step[0])
        if t == 0:
            return "STEP 1 — this bright cell is your target. Click  ▶ 12h  to find it later."
        tp = tps[t] if t < len(tps) else str(t)
        picked = st["clicks_by_t"].get(t, [])
        confirm = st["confirm_daughters_by_t"].get(t, False)
        divide = st["divide_mode_by_t"].get(t, False)
        if confirm:
            if len(picked) == 0:
                return f"{tp}: find BOTH daughters from the 12h divide (or Lost if both gone)."
            if len(picked) == 1:
                return (f"{tp}: found daughter {picked[0]} — find the 2nd daughter, "
                        f"or ✓ Save (1 persisted, 1 lost).")
            return (f"{tp}: both daughters found ({picked[0]} + {picked[1]}).  "
                    f"✓ Save & next.")
        if divide:
            if len(picked) == 0:
                return f"{tp}: DIVIDE mode — pick the 1st daughter."
            if len(picked) == 1:
                return f"{tp}: DIVIDE — picked {picked[0]}; now pick the 2nd daughter."
            return (f"{tp}: DIVIDE — daughters {picked[0]} + {picked[1]}.  ✓ Save & next, "
                    f"or ↶ Undo to remove the last pick.")
        # persist (default) mode
        if not picked:
            return f"{tp}: click the nucleus near the CENTER of the view that is the SAME cell as 0h."
        return (f"{tp}: persist — picked {picked[-1]} ✓.  Next tp / ✓ Save & next, "
                f"or  ✱ Mark as divide  (d) to pick a 2nd daughter.")

    def _focus_camera_on(cz_voxel):
        """Center the camera on a (z, y, x) voxel. The first cell sets the zoom (napari's own fit times ``fov_zoom``), and every later
        cell starts at it."""
        if cz_voxel is None:
            return
        cz_world = (float(cz_voxel[0]) * scale[1],
                    float(cz_voxel[1]) * scale[2],
                    float(cz_voxel[2]) * scale[3])
        if st["zoom_target"] is None:
            try:
                auto_zoom = float(viewer.camera.zoom)
                st["zoom_target"] = max(1e-3, auto_zoom) * float(fov_zoom)
            except Exception:
                st["zoom_target"] = float(fov_zoom)
        try:
            viewer.camera.center = cz_world
            if st["zoom_target"] is not None:
                viewer.camera.zoom = float(st["zoom_target"])
        except Exception as exc:
            print(f"[camera] could not set view: {exc}")

    def _paint_matcher_pred(gt_track_id):
        """Repaint the magenta mpred volume for the current track. No-op when
        the matcher overlay is disabled."""
        if mpred_layer is None or mpred_vol is None:
            return
        mpred_vol[...] = 0
        preds = matcher_pred.get(str(gt_track_id), {})
        for ti_str, kids in preds.items():
            try:
                ti = int(ti_str)
            except (TypeError, ValueError):
                continue
            if ti >= len(tps):
                continue
            for true_lab in kids:
                disp = _disp_for_true_label(maps[tps[ti]], int(true_lab))
                if disp:
                    np.logical_or(mpred_vol[ti], (mask[ti] == disp).astype(np.uint8),
                                  out=mpred_vol[ti])
        try:
            mpred_layer.data = mpred_vol
        except Exception as exc:
            print(f"[matcher-overlay] refresh failed: {exc}")

    def _add_pick(t, true_lab, disp):
        """Append a pick at tp ``t`` (honors persist-replace vs divide-accumulate).
        Returns False if the divide-mode 2-pick cap was hit."""
        bucket = st["clicks_by_t"][t]
        if int(true_lab) in bucket:
            # already picked → treat as undo by removing it + its ring
            st["n_repicks"] += 1
            bucket.remove(int(true_lab))
            cz = _centroid_zyx(mask[t], int(disp))
            pts = picks.data
            if cz is not None and len(pts):
                same = np.where(
                    (pts[:, 0] == float(t))
                    & np.isclose(pts[:, 1], cz[0]) & np.isclose(pts[:, 2], cz[1])
                    & np.isclose(pts[:, 3], cz[2])
                )[0]
                if same.size:
                    keep = np.ones(len(pts), bool); keep[same[-1]] = False
                    picks.data = pts[keep]
            if bucket:
                st["sel_by_t"][t] = int(_disp_for_true_label(maps[tps[t]], bucket[-1]))
            else:
                st["sel_by_t"][t] = 0
            _refresh_selection()
            return True
        if not st["divide_mode_by_t"][t]:
            if bucket:
                pts = picks.data
                if len(pts):
                    keep = ~np.isclose(pts[:, 0], float(t))
                    picks.data = pts[keep]
                bucket.clear()
        else:
            if len(bucket) >= 2:
                return False
        bucket.append(int(true_lab))
        cz = _centroid_zyx(mask[t], int(disp))
        if cz is not None:
            new = np.array([[float(t), float(cz[0]), float(cz[1]), float(cz[2])]])
            picks.data = np.vstack([picks.data, new]) if len(picks.data) else new
        st["sel_by_t"][t] = int(disp)
        lbl.selected_label = int(disp)
        return True

    def _agree_with_matcher():
        t = int(viewer.dims.current_step[0])
        if t == 0:
            instr.value = "Scrub to 12h or 24h to agree with the matcher's prediction there."
            return
        if not matcher_pred:
            instr.value = "No matcher prediction loaded (matcher_pred.json missing)."
            return
        r = todo.iloc[st["row"]]
        preds = matcher_pred.get(str(r.gt_track_id), {})
        kids = preds.get(str(t), []) or []
        if not kids:
            instr.value = (f"{tps[t]}: matcher predicts NO match here (delaminate). "
                           f"If you can find it, click that cell instead.")
            return
        # If matcher predicts 2+ daughters, enter divide mode automatically.
        if len(kids) >= 2 and not st["divide_mode_by_t"][t]:
            _toggle_divide()
        added = 0
        for true_lab in kids[:2]:
            disp = _disp_for_true_label(maps[tps[t]], int(true_lab))
            if disp == 0:
                continue
            if _add_pick(t, true_lab, disp):
                added += 1
        instr.value = _instr_for_tp()
        print(f"[agree] tp={tps[t]} adopted {added} of {len(kids)} matcher prediction(s)")

    def _refresh_divide_button():
        t = int(viewer.dims.current_step[0])
        ti = t if t in (1, 2) else 1
        confirm = st["confirm_daughters_by_t"].get(ti, False)
        on = st["divide_mode_by_t"].get(ti, False)
        if confirm:
            btn_divide.text = f"↔ Confirm daughters ({tps[ti]}) — find both"
        elif on:
            btn_divide.text = f"✱ Divide ON ({tps[ti]}) — click 2 daughters"
        else:
            btn_divide.text = "✱ Mark as divide (d)"

    def _start(i):
        st.update(row=i, clicks_by_t={1: [], 2: []}, flag_by_t={1: None, 2: None},
                  sel_by_t={0: 0, 1: 0, 2: 0},
                  divide_mode_by_t={1: False, 2: False},
                  confirm_daughters_by_t={1: False, 2: False},
                  used2d=False, n_picks=0, n_repicks=0, n_fail=0)
        r = todo.iloc[i]
        # 0h target: display id + centroid for the highlight + cyan cross.
        disp0 = _disp_for_true_label(maps[tps[0]], int(r.t0_label))
        st["sel_by_t"][0] = disp0
        cz = _centroid_zyx(mask[0], disp0) if disp0 else None
        if cz is not None:
            # the cross and the camera stay at the 0 h position, so a movement is visible
            ref.data = np.array([[float(t), cz[0], cz[1], cz[2]] for t in range(len(tps))])
            st["cz0"] = cz
        else:
            ref.data = np.empty((0, 4))
            st["cz0"] = None
        picks.data = np.empty((0, 4))  # fresh cell -> no picks yet
        _paint_matcher_pred(r.gt_track_id)  # update matcher's faint magenta guide
        viewer.dims.set_point(0, 0)  # show 0h
        _refresh_selection()
        _focus_camera_on(cz)  # small per-cell FOV re-centered on the target
        _refresh_divide_button()
        anchor = "BM-anchored" if bm_anchored else "RAW-Z (not anchored!)"
        title.value = (f"Cell {i+1} / {len(todo)}   ({r.t0_call})   [{anchor}]")
        instr.value = _instr_for_tp()

    def _goto(ti):
        if ti < len(tps):
            viewer.dims.set_point(0, ti)
            _refresh_selection()
            instr.value = _instr_for_tp()

    def _on_scrub(event=None):
        _sync_confirm_daughters()
        _refresh_selection()
        _refresh_divide_button()
        instr.value = _instr_for_tp()

    viewer.dims.events.current_step.connect(_on_scrub)

    @viewer.mouse_drag_callbacks.append
    def _on_click(v, event):
        if event.type != "mouse_press":
            return
        t = int(viewer.dims.current_step[0])
        if t == 0:
            instr.value = "That's the target. Click  ▶ 12h  first, then pick its match."
            return
        disp = pick_label_along_ray(mask[t], scale[1:],
                                    np.array(viewer.cursor.position[1:]),
                                    np.array(viewer.camera.view_direction))
        st["n_picks"] += 1
        if disp == 0:
            st["n_fail"] += 1
            instr.value = "missed — rotate so the target faces you and click again."
            return
        true_lab = maps[tps[t]].get(str(int(disp)))
        if true_lab is None:
            st["n_fail"] += 1
            return
        bucket = st["clicks_by_t"][t]
        # a second click on a picked cell takes the pick back
        if int(true_lab) in bucket:
            st["n_repicks"] += 1
            bucket.remove(int(true_lab))
            cz = _centroid_zyx(mask[t], int(disp))
            pts = picks.data
            if cz is not None and len(pts):
                same = np.where(
                    (pts[:, 0] == float(t))
                    & np.isclose(pts[:, 1], cz[0]) & np.isclose(pts[:, 2], cz[1])
                    & np.isclose(pts[:, 3], cz[2])
                )[0]
                if same.size:
                    keep = np.ones(len(pts), bool)
                    keep[same[-1]] = False
                    picks.data = pts[keep]
            if bucket:
                st["sel_by_t"][t] = int(_disp_for_true_label(maps[tps[t]], bucket[-1]))
            else:
                st["sel_by_t"][t] = 0
            _refresh_selection()
            instr.value = _instr_for_tp()
            print(f"[unpick] tp={tps[t]} label={true_lab} (clicks_by_t={st['clicks_by_t']})")
            return
        # Mode-aware add: persist (default) REPLACES; divide ACCUMULATES up to 2.
        if not st["divide_mode_by_t"][t]:
            # PERSIST: clear any existing rings/picks at this tp first.
            if bucket:
                pts = picks.data
                if len(pts):
                    keep = ~np.isclose(pts[:, 0], float(t))
                    picks.data = pts[keep]
                bucket.clear()
        else:
            if len(bucket) >= 2:
                instr.value = (f"{tps[t]}: already 2 daughters picked. "
                               f"Click one of them to undo it, or ↶ Undo.")
                return
        bucket.append(int(true_lab))
        cz = _centroid_zyx(mask[t], int(disp))
        if cz is not None:
            new = np.array([[float(t), float(cz[0]), float(cz[1]), float(cz[2])]])
            picks.data = np.vstack([picks.data, new]) if len(picks.data) else new
        st["sel_by_t"][t] = int(disp)
        lbl.selected_label = int(disp)
        instr.value = _instr_for_tp()
        _sync_confirm_daughters()
        print(f"[pick] tp={tps[t]} label={true_lab} (clicks_by_t={st['clicks_by_t']})")

    def _set_flag(f):
        t = int(viewer.dims.current_step[0])
        ti = t if t in (1, 2) else 1
        st["flag_by_t"][ti] = f
        # Early termination: lost/ambiguous/seg_unusable at 12h → skip 24h
        if ti == 1 and f in ("lost", "ambiguous", "seg_unusable"):
            st["flag_by_t"][2] = f
            instr.value = (f"{tps[1]}: marked '{f}' — cell terminated. "
                           f"Click ✓ Save & next (24h skipped).")
        else:
            instr.value = f"{tps[ti]}: marked '{f}'. Click ✓ Save & next (or pick a cell to override)."
        print(f"[flag] tp={tps[ti] if ti < len(tps) else ti} {f}")

    def _undo():
        t = int(viewer.dims.current_step[0])
        ti = t if t in (1, 2) else 1
        bucket = st["clicks_by_t"].get(ti, [])
        if bucket:
            bucket.pop()
        # remove the LATEST ring at this tp from the picks layer
        pts = picks.data
        if len(pts):
            same_tp = np.where(np.round(pts[:, 0]) == ti)[0]
            if same_tp.size:
                keep = np.ones(len(pts), bool)
                keep[same_tp[-1]] = False
                picks.data = pts[keep]
        # if any picks remain at this tp, highlight the most-recent remaining one
        if bucket:
            last_disp = _disp_for_true_label(maps[tps[ti]], bucket[-1])
            st["sel_by_t"][ti] = int(last_disp)
        else:
            st["sel_by_t"][ti] = 0
        st["flag_by_t"][ti] = None
        _refresh_selection()
        instr.value = _instr_for_tp()
        print(f"[undo] clicks_by_t={st['clicks_by_t']}")

    def _toggle_divide():
        """Toggle divide mode for the CURRENT visit. Turning OFF truncates the
        bucket to the first pick (drops any extra rings)."""
        t = int(viewer.dims.current_step[0])
        ti = t if t in (1, 2) else 1
        new_mode = not st["divide_mode_by_t"][ti]
        st["divide_mode_by_t"][ti] = new_mode
        bucket = st["clicks_by_t"][ti]
        if not new_mode and len(bucket) > 1:
            # leaving divide with >1 pick — keep the first, drop the rest's rings
            for extra_lab in list(bucket[1:]):
                extra_disp = _disp_for_true_label(maps[tps[ti]], extra_lab)
                cz = _centroid_zyx(mask[ti], extra_disp) if extra_disp else None
                pts = picks.data
                if cz is not None and len(pts):
                    same = np.where(
                        (pts[:, 0] == float(ti))
                        & np.isclose(pts[:, 1], cz[0])
                        & np.isclose(pts[:, 2], cz[1])
                        & np.isclose(pts[:, 3], cz[2])
                    )[0]
                    if same.size:
                        keep = np.ones(len(pts), bool)
                        keep[same[-1]] = False
                        picks.data = pts[keep]
            del bucket[1:]
            if bucket:
                st["sel_by_t"][ti] = int(_disp_for_true_label(maps[tps[ti]], bucket[-1]))
                _refresh_selection()
        _refresh_divide_button()
        instr.value = _instr_for_tp()
        print(f"[divide-mode] tp={tps[ti]} {'ON' if new_mode else 'OFF'}")

    def _commit():
        # Block save if any NON-TERMINATED tp is in divide mode with <2 picks
        # (but confirm_daughters allows 1 pick = persist_one).
        terminated_at = None
        for ti in (1, 2):
            if ti >= len(tps):
                continue
            if st["flag_by_t"][ti] in ("lost", "ambiguous", "seg_unusable"):
                terminated_at = ti
                break
            if (st["divide_mode_by_t"][ti]
                    and not st["confirm_daughters_by_t"].get(ti, False)
                    and len(st["clicks_by_t"][ti]) < 2):
                tp = tps[ti]
                instr.value = (f"{tp} is in DIVIDE mode but only {len(st['clicks_by_t'][ti])} "
                               f"pick(s) — pick the 2nd daughter, OR toggle ✱ off, "
                               f"OR mark Can't tell.")
                _goto(ti)
                return
        r = todo.iloc[st["row"]]
        # a cell saved again replaces its earlier rows
        if Path(out_csv).exists():
            _df = pd.read_csv(out_csv)
            if (_df["gt_track_id"] == r.gt_track_id).any():
                _df[_df["gt_track_id"] != r.gt_track_id].to_csv(out_csv, index=False)
        steps = resolve_track_steps(st["clicks_by_t"], st["flag_by_t"], tps)
        # Early termination: only emit steps up to the first lost/ambiguous
        if terminated_at is not None:
            steps = steps[:terminated_at]
        for idx, step in enumerate(steps):
            if idx == 0:
                parent_lbl = int(r.t0_label)
            else:
                prev = steps[0]["child_labels"]
                parent_lbl = int(prev[0]) if prev else int(r.t0_label)
            rec = TrackRecorder(gt_track_id=r.gt_track_id, cohort=r.cohort,
                                animal=r.animal, roi=r.roi, step=step["step"],
                                parent_label=parent_lbl, t0_call=r.t0_call,
                                t0_pi3d=float(r.t0_pi3d), stratum=r.stratum,
                                annotator=getpass.getuser())
            rec.telemetry.update(n_picks=st["n_picks"], n_repicks=st["n_repicks"],
                                 n_pick_failures=st["n_fail"], used_2d_pane=st["used2d"])
            rec.commit_blinded(child_labels=step["child_labels"],
                               fate=step["fate"], confidence="high")
            pd.DataFrame([rec.to_row()]).to_csv(
                out_csv, mode="a", header=not Path(out_csv).exists(), index=False)
            print(f"[commit] {r.gt_track_id} step={step['step']} -> "
                  f"{step['fate']} {step['child_labels']}")
        # the last saved cell stays last for Prev
        if r.gt_track_id in _committed_ids:
            _committed_ids.remove(r.gt_track_id)
        _committed_ids.append(r.gt_track_id)
        nxt = st["row"] + 1
        if nxt >= len(todo):
            st["row"] = len(todo)
            title.value = "ALL DONE — thank you!"
            instr.value = "Every queued cell is annotated. You can close the window."
            return
        _start(nxt)

    viewer.bind_key("l", lambda v: _set_flag("lost"), overwrite=True)
    viewer.bind_key("a", lambda v: _set_flag("ambiguous"), overwrite=True)
    viewer.bind_key("s", lambda v: _set_flag("seg_unusable"), overwrite=True)
    viewer.bind_key("u", lambda v: _undo(), overwrite=True)
    viewer.bind_key("d", lambda v: _toggle_divide(), overwrite=True)
    viewer.bind_key("Backspace", lambda v: _prev_cell(), overwrite=True)
    if matcher_pred:
        viewer.bind_key("g", lambda v: _agree_with_matcher(), overwrite=True)
    viewer.bind_key("Enter", lambda v: _commit(), overwrite=True)

    def _btn(text, cb):
        b = PushButton(text=text)
        b.clicked.connect(cb)
        return b

    def _toggle_2d():
        viewer.dims.ndisplay = 2 if viewer.dims.ndisplay == 3 else 3
        st["used2d"] = True

    btn_divide = PushButton(text="✱ Mark as divide (d)")
    btn_divide.clicked.connect(_toggle_divide)

    nav = [
        _btn("◀ 0h", lambda: _goto(0)),
        _btn("▶ 12h", lambda: _goto(1)),
        _btn("▶ 24h", lambda: _goto(2)),
    ]
    actions = []
    if matcher_pred:
        actions.append(_btn("✓ Agree w/ matcher (g)", _agree_with_matcher))
    actions += [
        btn_divide,
        _btn("Lost / left (l)", lambda: _set_flag("lost")),
        _btn("Can't tell (a)", lambda: _set_flag("ambiguous")),
        _btn("Bad segmentation (s)", lambda: _set_flag("seg_unusable")),
        _btn("↶ Undo (u)", _undo),
        _btn("toggle 2D / 3D", _toggle_2d),
        _btn("✓ Save & next ▶ (Enter)", _commit),
        _btn("← Prev cell (redo)", _prev_cell),
    ]
    viewer.window.add_dock_widget(
        Container(widgets=[title, instr, *nav, legend, *actions]),
        area="right", name="track-a-cell")
    _start(0)
    napari.run()
    return viewer


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="Follow single cells manually in 3D. Run with no "
                    "arguments from the folder holding annotation_queue.csv + patch/.")
    ap.add_argument("--packet", default=str(here / "patch" / "track_volume.npz"),
                    help="(default: ./patch/track_volume.npz)")
    ap.add_argument("--queue", default=str(here / "annotation_queue.csv"),
                    help="(default: ./annotation_queue.csv)")
    ap.add_argument("--out", default=str(here / "annotations.csv"),
                    help="created or appended to (default: ./annotations.csv)")
    ap.add_argument("--z-exag", type=float, default=1.0,
                    help="z stretch for picking (default 1 = true physical scale)")
    ap.add_argument("--fov-zoom", type=float, default=5.0,
                    help="per-cell zoom factor over auto-fit (default 5 ≈ ~50µm FOV; "
                         "bigger = more zoomed in / smaller FOV)")
    ap.add_argument("--matcher-pred", default=str(here / "matcher_pred.json"),
                    help="(default: ./matcher_pred.json) JSON with matcher's "
                         "predicted children per track; if missing the guided "
                         "overlay is silently disabled")
    ap.add_argument("--blind", dest="show_matcher", action="store_false",
                    default=True,
                    help="hide matcher's prediction (independent annotation)")
    a = ap.parse_args(argv)

    missing = [p for p in (a.packet, a.queue) if not Path(p).exists()]
    maps_p = Path(a.packet).parent / "maps.json"
    if not maps_p.exists():
        missing.append(str(maps_p))
    if missing:
        raise SystemExit(
            "Cannot find the required file(s):\n  " + "\n  ".join(missing) +
            f"\n\nExpected next to this script ({here}):\n"
            "  annotation_queue.csv\n  patch/track_volume.npz\n  patch/maps.json\n"
            "Run 'python annotate.py' from inside the folder that holds them.")
    print(f"[annotate] folder : {here}")
    print(f"[annotate] packet : {a.packet}")
    print(f"[annotate] queue  : {a.queue}")
    print(f"[annotate] out    : {a.out}  (resumable)")
    print(f"[annotate] z-exag : {a.z_exag}  (1 = true physical scale)")
    print(f"[annotate] fov-zoom: {a.fov_zoom}  (bigger = smaller FOV per cell)")
    print(f"[annotate] matcher overlay: {'ON' if a.show_matcher else 'OFF (blind)'}")
    launch_track_annotate(a.packet, a.queue, a.out, z_exag=a.z_exag,
                          fov_zoom=a.fov_zoom,
                          matcher_pred_json=a.matcher_pred,
                          show_matcher=a.show_matcher)


if __name__ == "__main__":
    main()
