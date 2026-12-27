"""Pin public response matrices only. No task prompts, logs or generated code."""

from pathlib import Path
import os
import hashlib
import time
import json
import datetime
import requests

BASE = Path(os.getenv("X_DATA", "external_inputs"))


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


GE = "https://raw.githubusercontent.com/dariakryvosheieva/agent-psychometrics/1c34d34a0ee82c92b1c63deb834495c5440bd362/"
HM = "https://raw.githubusercontent.com/hmarkc/HM-Router/fb3c0f7cd73f47ecd6df79657c627a94abcc8d3d/"
LI = "https://huggingface.co/datasets/yixuanli97/finding-the-right-fit/resolve/92ffbd7daf5ce7bc4b1e996e962a46ca52876820/"
MIT = "MIT repository; underlying benchmark rights separate"
REF = {
    "tb.csv": (
        "https://raw.githubusercontent.com/solomonmg/totalevalerror-replication/4513d575eb339b858e361afa169167c0099755aa/data/processed/tbench2_trials.csv",
        "Apache-2.0, see LICENSE-DATA.md",
    ),
    "pair.csv": (
        "https://raw.githubusercontent.com/lisazhao-gz/pairing-matters/622a1098e001e0e66322da192222ee3321e03e42/data/solve_matrix_100.csv",
        "CC BY 4.0 data",
    ),
    "ht.parquet": (
        "https://huggingface.co/datasets/melissapan/harnesstax/resolve/3131f466576ff8f6fd746d71e36d548efbccdb76/runs.parquet",
        "CC BY 4.0",
    ),
    "live.csv": (
        "https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/final-resultset/results.csv",
        "Public summary only, no explicit license for aggregates. Not redistributed.",
    ),
    "hub.csv.gz": (
        "https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/releases/v0.1.24/20261225T140008Z/trials.csv.gz",
        "Public benchmark trial table, no explicit data license. Not redistributed.",
    ),
    "live_index.jsonl.xz": (
        "https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/agent-action-trajectories/agent-action-traces.jsonl.xz",
        "Public index only. No aggregate license specified. Not redistributed.",
    ),
    "ge.jsonl": (GE + "data/terminalbench/responses_per_attempt.jsonl", MIT),
    "ge_meta.json": (GE + "data/terminalbench/meta.json", MIT),
    "ge_swe.jsonl": (GE + "data/swebench_verified/responses.jsonl", MIT),
    "hm.csv": (
        HM + "data/hm_router_bench.csv",
        "Public aggregate scores. No explicit repository license. Not redistributed.",
    ),
    "li.tsv": (
        LI + "results/task_level.tsv",
        "CC BY-NC 4.0, statistical evaluation only, no model fitting.",
    ),
}


def fetch(name):
    url, lic = REF[name]
    p = BASE / name
    logs = BASE / "receipts.json"
    record = read(logs) if logs.exists() else {}
    if not p.exists():
        BASE.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            try:
                with requests.get(url, timeout=35, stream=True) as r:
                    r.raise_for_status()
                    data = bytearray()
                    for block in r.iter_content(65536):
                        data += block
                        if len(data) > 17000000:
                            raise ValueError("Size limit")
                break
            except requests.RequestException as e:
                if i == 3:
                    raise
                time.sleep(
                    max(
                        2**i,
                        int(e.response.headers.get("Retry-After", "0"))
                        if e.response is not None
                        else 0,
                    )
                )
        p.write_bytes(data)
        p.chmod(0o444)
        record[name] = dict(url=url, license=lic, sha256=sha(p), bytes=len(data), retrieved=utc())
        save(logs, record)
    if sha(p) != record[name]["sha256"] or record[name]["url"] != url:
        raise ValueError("cache or source URL mismatch " + name)
    if Path("sources.json").exists() and name in read("sources.json"):
        if sha(p) != read("sources.json")[name]["sha256"]:
            raise ValueError("pinned input mismatch")
    return p


if __name__ == "__main__":
    for k in REF:
        print(fetch(k))
