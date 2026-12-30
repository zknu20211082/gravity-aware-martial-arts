"""Errors computed from the exported predictions."""

import re

import numpy as np
import pandas as pd

from gravattn.paths import RESULTS
from gravattn.rules import CODES, KIND

INDEX_COLUMNS = ["clip", "kick", "participant", "code", "reference"]


class Predictions:
    """Reference values and predictions of one data set, one row per clip and code."""

    def __init__(self, dataset, n_seeds=None):
        table = pd.read_csv(RESULTS / "predictions" / f"{dataset}.csv", dtype={"code": str})
        self.participant = table.participant.values
        self.code = table.code.values
        self.reference = table.reference.values
        self.participants = np.unique(self.participant)
        self.codes = [c for c in CODES if (self.code == c).any()]
        self.sd = {c: self.reference[self.code == c].std() for c in self.codes}
        columns = {}
        for name in table.columns.difference(INDEX_COLUMNS):
            columns.setdefault(re.sub(r"_s\d+$", "", name), []).append(name)
        # Seeds are the first axis
        self.value = {m: table[sorted(c)[:n_seeds]].values.T for m, c in columns.items()}

    def codes_of(self, kind):
        return [c for c in self.codes if KIND[c] == kind]

    def absolute_error(self, method):
        """Absolute error per row, averaged over seeds."""
        return np.abs(self.value[method] - self.reference).mean(0)

    def participant_mae(self, method, code):
        """Mean absolute error of each participant; missing participants are NaN."""
        rows = self.code == code
        error = pd.Series(self.absolute_error(method)[rows])
        return error.groupby(self.participant[rows]).mean().reindex(self.participants).values

    def participant_nmae(self, method, codes):
        """Normalized error of each participant, averaged over the codes performed."""
        e = [self.participant_mae(method, c) / self.sd[c] for c in codes]
        return np.nanmean(e, 0)

    def rmse(self, method, code):
        """Root mean square error over clips and seeds."""
        rows = self.code == code
        return np.sqrt(np.mean((self.value[method][:, rows] - self.reference[rows]) ** 2))
