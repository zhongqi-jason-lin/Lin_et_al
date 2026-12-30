"""The EDU columns of the E-cadherin mice for fig. S5C's images and Fig. 5D's densities.

An EDU top is a nucleus that is the highest within two steps of the Delaunay triangulation of the nuclei, whose next nucleus below
(within 8 um to the side) is at most 6 um lower, and that has at most 2 suprabasal nuclei (more than 8.5 um above the collagen) 6-15
um to its side which are not more than 6 um lower. A column grows from its top: nuclei that touch it (radius 4.5 um) and lie within
10 um sideways of the top are added.

Heights = above the collagen. The nuclei come from the image pipeline's tables of matched nuclei. For the control and Ecad-het mice with
one field they come from the files of the column annotator (the same nuclei)."""
import collections

import numpy as np
import scipy.sparse as spm
import tifffile
from scipy.spatial import Delaunay, cKDTree
from skimage.measure import ransac
from skimage.transform import EuclideanTransform

from common import store
from common.paths import inp, inputs, lab_name

DXY, WIN, SUPRA_UM = 0.27, 100.0, 8.5
GAP_MAX, LAT, CROWD_MAX, CROWD_R_IN, CROWD_R_OUT, CROWD_DZ = 6.0, 8.0, 2, 6.0, 15.0, 6.0
K_HOPS, R_TUBE, SEED_R, OVL = 2, 10.0, 5.0, 1.0
ANN = "downstream/column_annotator/ecad_revisit/bundles"
SUPRA = "snapshot/Ecad/suprabasal_ablation"
EDU = "snapshot/Ecad/EDU_ablation"
CREER = "snapshot/Ecad/CreER_arch"
GKEY = {"CTR": "CTR", "het": "het", "homo": "cKO"}
TPS = ("0h", "2weeks")
STORE_TPS = {"0h": lab_name("D3"), "2weeks": lab_name("D17")}


# ---- tops and columns ----------------------------------------------------------------------------------------------
def _delaunay_adj(pts):
    tri = Delaunay(pts); r, c = [], []
    for s in tri.simplices:
        for a in s:
            for b in s:
                if a != b: r.append(a); c.append(b)
    A = spm.coo_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(len(pts), len(pts))).tocsr()
    A.data[:] = 1; return A


def _khop(A, k):
    R = A.copy(); P = A.copy()
    for _ in range(k - 1):
        P = (P @ A); P.data[:] = 1; R = R + P
    R = (R > 0).tocsr(); R.setdiag(False); R.eliminate_zeros(); return R.tocoo()


def graph_nms_caps(xy, depth, k=K_HOPS):
    R = _khop(_delaunay_adj(xy), k)
    dominated = np.zeros(len(xy), bool)
    dom = depth[R.col] > depth[R.row]
    dominated[R.row[dom]] = True
    return np.where(~dominated)[0]


def grow_columns(xy, depth, capidx, rad):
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
                if col[j] >= 0: continue
                if (np.hypot(*(xy[j] - xy[i])) <= OVL * (rad[i] + rad[j])
                        and depth[j] <= cap_depth[ci] + 1e-6
                        and np.hypot(*(xy[j] - cap_xy[ci])) <= R_TUBE):
                    proposals[j].add(ci)
        if not proposals: break
        for j, cols in proposals.items():
            col[j] = min(cols, key=lambda c: np.hypot(*(xy[j] - cap_xy[c])))
    return col


# ---- the fields ----------------------------------------------------------------------------------------------------
def base_of(gf, samp):
    return f"{EDU}/{lab_name('Ecad EDU ablation')}/{samp}/hpc_analysis" if gf == "EDU" else f"{SUPRA}/{gf}/hpc_analysis/{samp}"


def _table(df):
    df = df[df.passes_matched_selection.astype(bool)]
    xy = np.column_stack([df.matched_centroid_x_vox.astype(float), df.matched_centroid_y_vox.astype(float)]) * DXY
    return xy, df.distance_above_collagen_um.astype(float).to_numpy(), df.label.astype(int).to_numpy()


def bundle(geno, an, tp):
    return np.load(inp(f"{ANN}/{GKEY[geno]}_{an}_{lab_name('field')}_{tp}_bundle.npz"), allow_pickle=True)


def load(geno, an, src, gf, samp, tp):
    """(xy um, distance from the collagen um, label) of the field's cells."""
    if src == "bundle":
        z = bundle(geno, an, tp)
        return np.column_stack([z["x_um"], z["y_um"]]), z["depth_um"].astype(float), z["label"].astype(int)
    return _table(store.load("matched", (samp, lab_name("field1"), tp), base_of(gf, samp)))


def load_store(batch, samp, roi, tp):
    return _table(store.load("matched", (samp, roi, STORE_TPS[tp]), f"{CREER}/{batch}/{samp}/hpc_analysis"))


def _ife(ref):
    z = np.load(inp(ref))
    ife = z["common_valid"].copy()
    if "follicle_union" in z: ife &= ~z["follicle_union"]
    return ife


def ife_of(gf, samp):
    return _ife(f"{base_of(gf, samp)}/{lab_name('field1')}/registered/{lab_name('field1')}_valid_ife.npz")


def ife_store(batch, samp, roi):
    return _ife(f"{CREER}/{batch}/{samp}/hpc_analysis/{roi}/registered/{roi}_valid_ife.npz")


def in_ife(pts, ife):
    r = np.clip((pts[:, 1] / DXY).astype(int), 0, ife.shape[0] - 1); c = np.clip((pts[:, 0] / DXY).astype(int), 0, ife.shape[1] - 1)
    return ife[r, c]


def _mp(p):
    d, _ = cKDTree(p).query(p, k=2); return float(np.median(d[:, 1]))


def rigid(c2, c0):
    g = _mp(c0); d, j = cKDTree(c0).query(c2); m = d < g
    try:
        mo, _ = ransac((c2[m], c0[j[m]]), EuclideanTransform, min_samples=2, residual_threshold=g * .5, max_trials=500, rng=0)
    except Exception:
        mo = None
    return mo(c2) if mo is not None else c2.copy()


def _A(p):
    x, y = p[:, 0], p[:, 1]; return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def warp(c2r, c0, it=3):
    g = _mp(c0); cur = c2r.copy()
    for _ in range(it):
        d, j = cKDTree(c0).query(cur); m = d < g * 1.2
        if m.sum() < 10: break
        A = _A(cur[m]); cx = np.linalg.lstsq(A, c0[j[m], 0], rcond=None)[0]; cy = np.linalg.lstsq(A, c0[j[m], 1], rcond=None)[0]
        Aa = _A(cur); cur = np.column_stack([Aa @ cx, Aa @ cy])
    return cur


def edu_tops(xy, d):
    cand = graph_nms_caps(xy, d)
    t = cKDTree(xy); keep = np.zeros(len(cand), bool)
    for k, c in enumerate(cand):
        nb = np.array(t.query_ball_point(xy[c], max(LAT, CROWD_R_OUT))); nb = nb[nb != c]
        lat = np.linalg.norm(xy[nb] - xy[c], axis=1)
        below = (lat <= LAT) & (d[nb] < d[c])
        gap = d[c] - d[nb][below].max() if below.any() else np.inf
        crowd = int(((lat > CROWD_R_IN) & (lat <= CROWD_R_OUT) & (d[nb] > SUPRA_UM) & (d[nb] >= d[c] - CROWD_DZ)).sum())
        keep[k] = (gap <= GAP_MAX) and (crowd <= CROWD_MAX)
    return cand[keep]


def mask_of(geno, an, src, gf, samp, tp):
    if src == "bundle":
        return bundle(geno, an, tp)["mask"]
    return tifffile.imread(inputs(f"{base_of(gf, samp)}/{lab_name('field1')}/{tp}/*_flat_refined_matched_nucleus_masks_filtered.tif")[0])


def field_top(mask, d, lab):
    """label of the topmost voxel per pixel (which end of z is the top: mean z of the 15 highest vs 15 lowest cells)."""
    zmean = lambda L: float(np.nanmean([np.nonzero(mask == l)[0].mean() if (mask == l).any() else np.nan for l in L[:15]]))  # noqa: E731
    m = mask if zmean(lab[np.argsort(d)[-50:]]) < zmean(lab[np.argsort(d)[:50]]) else mask[::-1]
    nz = m > 0; first = np.argmax(nz, axis=0); top = np.take_along_axis(m, first[None], 0)[0]; top[~nz.any(0)] = 0
    return top.astype(np.int32)


def crop(top, o):
    n = int(round(WIN / DXY)); r0, c0 = int(round(o[1] / DXY)), int(round(o[0] / DXY))
    sub = top[r0:r0 + n, c0:c0 + n]
    if sub.shape != (n, n): raise ValueError(f"window {o} leaves the image {top.shape}")
    return sub
