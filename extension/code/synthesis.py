"""Reader-facing claim map and numerical guardrails, original sign retained."""

from pathlib import Path
import pandas as pd
import numpy as np
import json


def read(k):
    return pd.read_csv("tables/" + k + ".csv")


def main():
    A = read("intervals").set_index(["panel", "metric"])
    B = read("transport").set_index("panel")
    J = read("support").set_index("panel")
    U = read("agreement_repeats").set_index(["panel", "subset", "metric"])
    Q = read("quota_summary").set_index(["panel", "quota", "metric"])
    e = json.loads(Path("evidence/independent.json").read_text())
    assert e["status"] == "passed" and e["max_abs_error"] < 1e-10
    h = read("historical").query("panel=='greedy'")
    assert (
        len(h) == 1413
        and h.switch.sum() == 30
        and np.isclose(h.positive.sum(), 29)
        and np.isclose(h.query("switch==0").positive.sum(), 27.3)
    )
    assert np.isclose(A.loc["deep", "primary"]["mean"], 7 / 1926)
    r = json.loads(Path("tables/ripple.json").read_text())
    assert np.isclose(B.loc["ripple_tb"].pair - B.loc["ripple_deep"].pair, r["effect"])
    claims = []

    def put(lab, p, k, n, a, b, c, strength, units="pp", scale=100):
        claims.append([lab, p, k, n, units, a * scale, b * scale, c * scale, strength])

    for p, row in J.iterrows():
        for k in [
            "primary",
            "named_gain",
            "mix_diff",
            "assignment_diff",
            "equal_diff",
            "equal_gain",
            "half_gain",
            "vote_mix",
            "vote_targeting",
            "vote_gain",
            "vote_split_T",
            "same_gain",
            "split_gain",
            "named_usd",
            "anonymous_usd",
            "global_usd",
        ]:
            if (p, k) not in A.index:
                continue
            a = A.loc[(p, k)]
            status = (
                "internal primary" if (p, k) == ("deep", "primary") else "diagnostic or sensitivity"
            )
            put(
                k,
                "tables/intervals.csv",
                p + " / " + k,
                row.tasks,
                a["mean"],
                a.low,
                a.high,
                status,
                "USD" if "usd" in k else "pp",
                1 if "usd" in k else 100,
            )
    for p, a in B.iterrows():
        put(
            "pair versus matched usage",
            "tables/transport.csv",
            p,
            a.tasks,
            a.pair,
            a.lo,
            a.hi,
            "exploratory or transport",
            "reward x 100" if p.startswith(("Li_", "HM_")) else "pp",
        )
    put(
        "Terminal minus Deep, Ripple",
        "tables/ripple.json",
        "21 harnesses",
        "87 + 108",
        r["effect"],
        *r["interval"],
        "predefined follow-up, shared archive",
    )
    for (p, q, k), a in Q.iterrows():
        put(
            "historical agreement override",
            "tables/quota_summary.csv",
            f"{p} / {q} / {k}",
            a.n,
            a["mean"],
            a.low,
            a.high,
            "development",
            "squared rate x 100" if k == "latent_square" else "pp",
        )
    for (p, b, k), a in U.iterrows():
        n = read("historical").query("panel==@p")
        put(
            "historical decomposition",
            "tables/agreement_repeats.csv",
            f"{p} / {b} / {k}",
            len(n) if b == "all" else (n.switch == (b == "switch")).sum(),
            a["mean"],
            a.low,
            a.high,
            "development",
            "squared rate x 100" if k == "sq" else "pp",
        )
    for _, a in read("null_summary").iterrows():
        put(
            "observed vs conditional reference",
            "tables/null_summary.csv",
            a.panel,
            1024,
            a.observed,
            a.null_q025,
            a.null_q975,
            "simulation range, not effect CI",
        )
    for _, a in read("shortlists").query("metric=='top_total'").iterrows():
        put(
            "tie-uniform best donor over global",
            "tables/shortlists.csv",
            f"{a.panel} / top {a.k}",
            int(J.loc[a.panel].tasks),
            a["mean"],
            a.low,
            a.high,
            "exploratory shortlist",
        )
    old = (
        pd.read_csv("../scores/summary.csv")
        .query("case=='greedy_complete' and target=='ALL'")
        .iloc[0]
    )
    put(
        "earlier locked gain, seed 7132026",
        "../scores/summary.csv",
        "greedy_complete, ALL",
        471,
        old.gain_pp,
        old.lo_pp,
        old.hi_pp,
        "original analysis",
        "pp",
        1,
    )
    for _, a in read("shortlists").query("metric=='pair_total'").iterrows():
        put(
            "uniform donor pair versus Global",
            "tables/shortlists.csv",
            f"{a.panel} / top {a.k}",
            int(J.loc[a.panel].tasks),
            a["mean"],
            a.low,
            a.high,
            "exploratory",
        )
    for table in ["tie_effect", "tie_repeats", "binary_summary"]:
        for _, a in read(table).iterrows():
            price = a.metric.endswith("_usd")
            put(
                a.metric,
                "tables/" + table + ".csv",
                a.panel + " / " + a.metric,
                int(J.loc[a.panel].tasks),
                a["mean"],
                a.low,
                a.high,
                "review check",
                "USD" if price else "pp",
                1 if price else 100,
            )
    for _, a in read("binary_external").iterrows():
        put(
            "between-archive comparison",
            "tables/binary_external.csv",
            a.target + " / " + a.source,
            a.n,
            a.estimate,
            a.low,
            a.high,
            "exploratory",
        )
    for _, a in read("release_stress").iterrows():
        put(
            "adjudication sensitivity",
            "tables/release_stress.csv",
            a.roster + " / " + a.panel + " / " + a["sample"],
            a.tasks,
            a.gain,
            a.low,
            a.high,
            "exploratory",
        )
    for _, a in read("alignment").iterrows():
        put(
            a.quantity,
            "tables/alignment.csv",
            a.panel + " / " + a.quantity,
            int(J.loc[a.panel].tasks),
            a["mean"],
            a.low,
            a.high,
            "exploratory",
            "pp" if a.quantity == "linear_gain" else "squared probability x 100",
        )
    for _, a in read("apache").iterrows():
        put(
            a.metric,
            "tables/apache.csv",
            a.test + " / " + a.metric,
            int(a.tasks),
            a["mean"],
            a.low,
            a.high,
            "third plan" if a.test == "primary" else "sensitivity",
        )
    for _, a in read("calibration_summary").iterrows():
        price = a.metric.endswith("_usd")
        put(
            a.metric,
            "tables/calibration_summary.csv",
            a.panel + " / " + a.budget + " / " + a.metric,
            int(J.loc[a.panel].tasks),
            a["mean"],
            a.low,
            a.high,
            "exploratory",
            "USD" if price else "pp",
            1 if price else 100,
        )
    for _, a in read("common_flags").iterrows():
        put(
            "common strict support",
            "tables/common_flags.csv",
            a.panel + " / " + a.roster,
            a.tasks,
            a["mean"],
            a.low,
            a.high,
            "exploratory",
        )
    for c in claims:
        if c[0] == "split_gain":
            c[-1] = "legacy, all-run comparator. Use paired_lex and paired_uniform in paper"
    u = read("partition_counts")
    assert ((u.equal > u["global"]).sum(), (u.equal == u["global"]).sum()) == (3, 2)
    assert ((u.named > u["global"]).sum(), (u.named == u["global"]).sum()) == (1, 0)
    file = pd.DataFrame(
        claims,
        columns=[
            "quantity",
            "source",
            "filter",
            "tasks_or_specified_units",
            "unit",
            "estimate",
            "low95",
            "high95",
            "status",
        ],
    )
    file.to_csv("CLAIMS.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(len(file), "claim links; exact arithmetic passed.")


if __name__ == "__main__":
    main()
