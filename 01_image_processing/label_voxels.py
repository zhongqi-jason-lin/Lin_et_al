"""The voxels of every nucleus for the site calls of both pipelines."""
import numpy as np
from scipy.ndimage import find_objects


def label_voxels(mask, labels):
    """The voxels (zz, yy, xx) of each label of a 3D mask in the form of np.where(mask == label). Each label is searched only inside
    its bounding box. The labels keep their order and the voxels the order of the stack: the random draws for the cutoff depend on
    both. A label that is not in the mask gets empty arrays."""
    boxes, out = find_objects(mask), {}
    for lab in labels:
        box = boxes[lab - 1] if 0 < lab <= len(boxes) else None
        if box is None:
            out[lab] = tuple(np.empty(0, dtype=np.intp) for _ in range(mask.ndim))
        else:
            out[lab] = tuple(c + s.start for c, s in zip(np.where(mask[box] == lab), box))
    return out
