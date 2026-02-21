"""Transform utilities: 4x4 matrix helpers for OCC geometry."""

from __future__ import annotations

import numpy as np
from OCC.Core.TopLoc import TopLoc_Location


def rigid_safe_4x4(tr: np.ndarray) -> np.ndarray:
    """Return *tr* if it is a valid rigid transform (|det| ~ 1), else identity."""
    if tr.size != 16:
        return np.eye(4, dtype=np.float64)
    tr = np.asarray(tr, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(tr)):
        return np.eye(4, dtype=np.float64)
    try:
        det = np.linalg.det(tr)
        if not np.isfinite(det) or abs(det) < 0.5 or abs(det) > 1.5:
            return np.eye(4, dtype=np.float64)
    except (np.linalg.LinAlgError, ValueError):
        return np.eye(4, dtype=np.float64)
    return tr


def occ_location_to_4x4(location: TopLoc_Location) -> np.ndarray:
    """Convert OCC TopLoc_Location to 4x4 row-major float64 matrix.

    Returns identity if the resulting transform is singular or non-rigid.
    """
    trsf = location.Transformation()
    mat = trsf.VectorialPart()
    tx = trsf.TranslationPart().X()
    ty = trsf.TranslationPart().Y()
    tz = trsf.TranslationPart().Z()
    out = np.eye(4, dtype=np.float64)
    for i in range(3):
        for j in range(3):
            out[i, j] = mat.Value(i + 1, j + 1)
    out[0, 3] = tx
    out[1, 3] = ty
    out[2, 3] = tz
    return rigid_safe_4x4(out)
