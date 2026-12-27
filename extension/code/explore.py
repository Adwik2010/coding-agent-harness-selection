"""Generate the local, dependency-free pair explorer with audited per-pair results."""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import json
from panels import load, emit


def build(D):
    reference = pd.read_csv("tables/binary_arms.csv")
    fixed = pd.read_csv("tables/transport.csv").set_index("panel")
    rows = []
    payload = {}
    for key in ["deep", "hub_tb"]:
        p = D[key]
        P = {}
        for x, y in combinations(range(len(p.h)), 2):
            h, k = p.h[x], p.h[y]
            one = []
            Y = p.y[:, :, x]
            Z = p.y[:, :, y]
            gap = Y - Z
            vote = (1 + np.sign(((gap.sum(1)[:, None] - gap) / (len(p.m) - 1)).round(10))) / 2
            also = np.zeros_like(vote)
            for f in np.unique(p.f):
                also[p.f == f] = (1 + np.sign(gap[p.f != f].mean(0).round(10))) / 2
            C = p.cost["usd"][:, :, x]
            E = p.cost["usd"][:, :, y]
            val = Z + gap * vote
            fav = Z + gap * also
            ref = Z + gap * vote.mean(0)
            cv = E + vote * (C - E)
            cf = E + also * (C - E)
            for j, m in enumerate(p.m):
                v = [np.mean(z[:, j]) for z in [val, fav, ref, cv, cf, vote, also, Y, Z]]
                rows.append([key, m, h, k, *v])
                one.append(v)
            P[str(x) + "-" + str(y)] = np.array(one).round(9).tolist()
        payload[key] = dict(
            models=list(p.m), arms=list(p.h), tasks=len(p.t), groups=len(set(p.g)), cells=P
        )
    d = pd.DataFrame(
        rows,
        columns="panel model first second rate favorite shuffled cost favorite_cost first_use favorite_first first_rate second_rate".split(),
    )
    joined = d.merge(reference, on=["panel", "model", "first", "second"], validate="one_to_one")
    assert len(d) == len(joined) == 4872
    assert max(abs(joined.vote + joined.favorite - joined.rate)) < 1e-10
    for k, s in d.groupby("panel"):
        assert np.isclose((s.rate - s.shuffled).mean(), fixed.loc[k, "pair"], atol=1e-11, rtol=0)
    emit(d, "explorer.csv")
    src = Path("code/explorer.html").read_text(encoding="utf8")
    Path("Pair-explorer.html").write_text(
        src.replace(
            "/*PAYLOAD*/null", json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
        ),
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    build(load())
