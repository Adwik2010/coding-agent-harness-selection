import collections
import csv
import hashlib
import pathlib
import requests
import tomllib
from urllib.parse import quote

rev = "69671fbaac6d67a7ef0dfec016cc38a64ef7a77c"
repo = "harbor-framework/terminal-bench-2"
sess = requests.Session()
total = 0


def get(url, cap):
    global total
    with sess.get(url, timeout=8, stream=True) as r:
        r.raise_for_status()
        b = r.raw.read(cap + 1, decode_content=True)
        assert len(b) <= cap
        total += len(b)
        assert total < 650000
        return b


import json

root = json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{rev}", 80000))
tasks = [v["path"] for v in root["tree"] if v["type"] == "tree" and not v["path"].startswith(".")]
print("task directories", len(tasks), flush=True)
assert len(tasks) == 89
rows = []
for task in sorted(tasks):
    url = f"https://raw.githubusercontent.com/{repo}/{rev}/{quote(task)}/task.toml"
    raw = get(url, 5000)
    meta = tomllib.loads(raw.decode())["metadata"]
    rows.append((task, meta["category"], meta["difficulty"], hashlib.sha256(raw).hexdigest()))
out = pathlib.Path(__file__).with_name("replication_categories.csv")
with out.open("w", encoding="utf8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["task_name", "category", "difficulty", "toml_sha256"])
    writer.writerows(rows)
print(
    "bytes",
    total,
    "categories",
    collections.Counter(row[1] for row in rows),
    "difficulties",
    collections.Counter(row[2] for row in rows),
    "SHA-256",
    hashlib.sha256(out.read_bytes()).hexdigest(),
)
