"""Rebuild the extension in a *new extraction*. Run from the extension directory."""

import argparse
import os
import sys
import subprocess
import time
import platform
from pathlib import Path

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ARROW_NUM_THREADS",
]:
    os.environ[key] = "1"
os.environ.setdefault("X_DATA", str(Path("external_inputs").absolute()))
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(os.environ["X_DATA"]).absolute().parent / "plot-cache")
)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, "code")


def main():
    start = time.perf_counter()
    from sources import fetch, save, utc
    import pyarrow

    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument(
        "--refit", action="store_true", help="Include the slow 86 training-set deletions"
    )
    args = parser.parse_args()
    log = dict(
        utc=utc(), python=sys.version, platform=platform.platform(), workers=args.workers, stages=[]
    )

    def stage(name, fn):
        print(name, flush=True)
        stage_start = time.perf_counter()
        result = fn()
        log["stages"].append(dict(stage=name, seconds=time.perf_counter() - stage_start))
        return result

    def script(file):
        subprocess.run([sys.executable, "-B", "code/" + file + ".py"], check=True)

    from groups import make
    from panels import load
    import predict
    import score
    import transport
    import probes
    import figures
    import paired
    import clarify
    import sensitivity
    import partitions
    import alignment
    import apache_test
    import calibration
    import common

    stage(
        "fetch",
        lambda: [
            fetch(x)
            for x in [
                "tb.csv",
                "hub.csv.gz",
                "pair.csv",
                "ht.parquet",
                "live.csv",
                "live_index.jsonl.xz",
                "hm.csv",
                "li.tsv",
            ]
        ],
    )
    stage("groups", make)
    panels = stage("audit", lambda: load(True))
    stage("develop", lambda: script("test_learn"))
    stage("predict", lambda: predict.run(panels, args.workers))
    stage("score", lambda: score.run(panels))
    stage("external_checks", lambda: transport.run(panels))
    stage("stress", lambda: probes.run(panels))
    stage("matched_pairs", lambda: paired.run(panels))
    stage("release", lambda: sensitivity.stress("tables"))
    stage("weighting", lambda: clarify.run(panels))
    stage("alignment", lambda: alignment.run(panels))
    stage("alternate_partitions", lambda: partitions.run(args.workers))
    stage("common_support", lambda: common.run(panels))
    stage("new_target", lambda: apache_test.run(panels))
    stage("calibration", lambda: calibration.run(panels))
    for task in ("margins", "theory", "independent", "paired_replay", "external_audit"):
        stage(task, lambda: script(task))
    if args.refit:
        import refit

        stage("refit", lambda: refit.run(args.workers))
    stage("report", figures.run)
    if Path("code/synthesis.py").exists():
        stage("claim_map", lambda: script("synthesis"))
    log["elapsed"] = time.perf_counter() - start
    log["utc_end"] = utc()
    save("evidence/rebuild.json", log)
    print("Rebuilt in", round(log["elapsed"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
