"""Prior class table (hound_prior/prior_classes.yaml): ids, lethal flags, merge rank, semantic concept bits."""
import hashlib
from pathlib import Path

import numpy as np
import yaml

from .columns import NO_LABEL


DEFAULT = Path(__file__).with_name("prior_classes.yaml")
LOGODDS_SCALE = 32.0  # int8 units per nat: kMaskLogOddsScale in include/hound_mapping/mask_map.hpp


def resolve(path):
    """A class table path; None or "default" = the table shipped with hound_prior."""
    return DEFAULT if path in (None, "default") else Path(path)


class Classes:
    def __init__(self, path=None):
        raw = open(resolve(path), "rb").read()
        d = yaml.safe_load(raw)
        self.items = d["classes"]
        self.by_name = {c["name"]: c for c in self.items}
        self.lethal = np.zeros(256, bool)
        self.rank = np.zeros(256, np.int32)
        for c in self.items:
            self.lethal[c["id"]] = bool(c.get("lethal", False))
            self.rank[c["id"]] = int(c.get("rank", 0))
        self.lethal[NO_LABEL] = False

        # semantic concepts, in bit order, and the phrases that name each one
        self.concepts = list(d["concepts"])
        self.concepts_sha = hashlib.sha256(yaml.safe_dump(d["concepts"], sort_keys=False).encode()).hexdigest()[:16]
        self.phrase_to_concept = {}
        for k, phrases in d["concepts"].items():
            for p in [k] + list(phrases):
                prev = self.phrase_to_concept.setdefault(p.strip().lower(), k)
                if prev != k:
                    raise ValueError(f"phrase {p!r} names two concepts: {prev}, {k}")
        groups = d.get("groups", {})
        # prior cap so that live evidence always wins (same rounding as MaskMap::setUpdate in cuda/mask_map.cu)
        lu = d.get("live_update", {"prob_min": 0.12, "prob_max": 0.97})
        live_lo = max(-127, round(LOGODDS_SCALE * np.log(lu["prob_min"] / (1 - lu["prob_min"]))))
        live_hi = min(127, round(LOGODDS_SCALE * np.log(lu["prob_max"] / (1 - lu["prob_max"]))))
        self.prior_lo, self.prior_hi = -(live_hi - 1), -live_lo   # live bit = log-odds > 0

        def expand(names, where):
            out = []
            for n in names or []:
                if n in groups:
                    out += expand(groups[n], where)
                elif n in self.concepts:
                    out.append(n)
                else:
                    raise ValueError(f"{where}: unknown concept or group {n!r}")
            return out

        def signs(entry, where):
            s = np.zeros(len(self.concepts), np.int8)
            for n in expand(entry.get("not_bits"), where):
                s[self.concepts.index(n)] = -1
            for n in expand(entry.get("bits"), where):   # bits win over not_bits if a group overlaps
                s[self.concepts.index(n)] = 1
            return s

        # bit_sign[label, k] / material_sign[material, k]: +1 evidence for concept k, -1 rules it out, 0 says nothing
        self.bit_sign = np.zeros((256, len(self.concepts)), np.int8)
        for c in self.items:
            self.bit_sign[c["id"]] = signs(c, f"class {c['name']}")
        self.material_sign = np.zeros((128, len(self.concepts)), np.int8)
        for mid, m in (d.get("materials") or {}).items():
            self.material_sign[int(mid)] = signs(m, f"material {m.get('name', mid)}")

    def id(self, name):
        return int(self.by_name[name]["id"])

    def material(self, name):
        return int(self.by_name[name].get("material", -1))

    def bit_index(self, phrases):
        """Active prompt phrases (bit order of the live map) -> concept index per bit, -1 = no prior for that bit."""
        return np.array([self.concepts.index(self.phrase_to_concept[p.strip().lower()])
                         if p.strip().lower() in self.phrase_to_concept else -1 for p in phrases], np.int32)
