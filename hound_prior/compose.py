"""Per-pixel winners across sources, after each source is sliced at the same height.

priority: {"geometry": [src, ...], "semantics": [...], "material": [...]}, highest priority first. For each cell and
group, the first source with a valid value wins:
  geometry   found (a floor in the window)                          -> elev, elev_std, blocked
  semantics  found, labelled, and its floor within semantic_z_tol of the geometry winner's floor -> label, conf
  material   found, material >= 0, same z check                       -> material
The z check stops e.g. an OSM "grass" drape on the ground from labelling a bridge deck that a mesh put above it.
Derived: lethal (1 free / 0 lethal; label lethal or blocked), feature log-odds per channel (+conf on the label's
channel, -conf on the others; 0 if unlabelled or the class has no channel), stairs_logodds, grass_logodds (+-conf of the material winner: grass + / paved -).
"""
import numpy as np

from .columns import NO_LABEL


def compose(slices, priority, classes, semantic_z_tol=0.3):
    any_s = next(iter(slices.values()))
    shape = any_s["elev"].shape
    names = list(slices)
    out = {
        "elev": np.full(shape, np.nan, np.float32), "elev_std": np.full(shape, np.nan, np.float32),
        "blocked": np.zeros(shape, bool), "label": np.full(shape, NO_LABEL, np.uint8),
        "conf": np.zeros(shape, np.float32), "material": np.full(shape, -1, np.int8),
        "win_geometry": np.full(shape, -1, np.int8), "win_semantics": np.full(shape, -1, np.int8),
        "win_material": np.full(shape, -1, np.int8), "mat_conf": np.zeros(shape, np.float32),
    }
    free = np.ones(shape, bool)
    for s in priority.get("geometry", []):
        if s not in slices:
            continue
        S = slices[s]
        w = free & S["found"]
        out["elev"][w], out["elev_std"][w], out["blocked"][w] = S["elev"][w], S["elev_std"][w], S["blocked"][w]
        out["win_geometry"][w] = names.index(s)
        free &= ~w
    has_geo = out["win_geometry"] >= 0
    for grp, ok_fn, fields in (
            ("semantics", lambda S: S["label"] != NO_LABEL, ("label", "conf")),
            ("material", lambda S: S["material"] >= 0, ("material",))):
        free = np.ones(shape, bool)
        for s in priority.get(grp, []):
            if s not in slices:
                continue
            S = slices[s]
            zok = ~has_geo | (np.abs(np.nan_to_num(S["elev"]) - np.nan_to_num(out["elev"])) <= semantic_z_tol)
            w = free & S["found"] & ok_fn(S) & zok
            for f in fields:
                out[f][w] = S[f][w]
            if grp == "material":
                out["mat_conf"][w] = S["conf"][w]
            out[f"win_{grp}"][w] = names.index(s)
            free &= ~w
    lab, conf = out["label"], out["conf"]
    out["lethal"] = np.where(classes.lethal[lab] | out["blocked"], 0.0, 1.0).astype(np.float32)
    ch = classes.channel[lab]
    C = len(classes.channels)
    feat = np.zeros((C,) + shape, np.float32)
    labelled = (lab != NO_LABEL) & (conf > 0) & (ch >= 0)
    for c in range(C):
        feat[c] = np.where(labelled, np.where(ch == c, conf, -conf), 0.0)
    out["feat_logodds"] = feat
    out["stairs_logodds"] = feat[classes.channels.index("stairs")] if "stairs" in classes.channels else np.zeros(shape, np.float32)
    mat = out["material"]
    out["grass_logodds"] = np.where(mat == 1, out["mat_conf"], np.where(mat == 0, -out["mat_conf"], 0.0)).astype(np.float32)
    out["sources"] = names
    return out
