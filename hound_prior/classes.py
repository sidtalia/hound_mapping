"""Prior class table (hound_prior/prior_classes.yaml): ids, lethal flags, feature channels, merge rank."""
from pathlib import Path

import numpy as np
import yaml

from .columns import NO_LABEL


DEFAULT = Path(__file__).with_name("prior_classes.yaml")


def resolve(path):
    """A class table path; None or "default" = the table shipped with hound_prior."""
    return DEFAULT if path in (None, "default") else Path(path)


class Classes:
    def __init__(self, path=None):
        d = yaml.safe_load(open(resolve(path)))
        self.items = d["classes"]
        self.channels = list(d["channels"])
        self.by_name = {c["name"]: c for c in self.items}
        self.lethal = np.zeros(256, bool)
        self.rank = np.zeros(256, np.int32)
        self.channel = np.full(256, -1, np.int32)
        for c in self.items:
            self.lethal[c["id"]] = bool(c.get("lethal", False))
            self.rank[c["id"]] = int(c.get("rank", 0))
            if c.get("channel") is not None:
                self.channel[c["id"]] = self.channels.index(c["channel"])
        self.lethal[NO_LABEL] = False

    def id(self, name):
        return int(self.by_name[name]["id"])

    def material(self, name):
        return int(self.by_name[name].get("material", -1))
