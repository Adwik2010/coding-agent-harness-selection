"""Post hoc concentration check. Fixed-policy deletions keep the trained rules."""

import pandas as pd
from pathlib import Path

out = Path(__file__).resolve().parent
x = pd.read_csv(out / "liu_scores.csv")
v = []
for panel, f in x.groupby("subset"):
    for k, g in f.groupby("group"):
        h = f[f.group != k]
        v.append((panel, k, g.task.nunique(), h.task.nunique(), g.gain.mean(), h.gain.mean()))
b = pd.DataFrame(v, columns="panel repository n kept gain gain_without".split())
b.to_csv(out / "concentration.csv", index=False, lineterminator="\n", float_format="%.14g")
print(b[b.repository == "django/django"].to_string(index=False))
e = pd.read_csv("tables/explorer.csv")
e = e[(e["first"] != "oppi") & (e.second != "oppi")].copy()
e["vs_shuffle"] = e.rate - e.shuffled
e["vs_favorite"] = e.rate - e.favorite
s = e.groupby("panel")[["vs_shuffle", "vs_favorite"]].mean()
s.to_csv(out / "pair_without_oppi.csv", lineterminator="\n", float_format="%.14g")
print(s.to_string())
