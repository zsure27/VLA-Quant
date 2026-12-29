"""Recompute the historical Spatial pilot using four archived JSON artifacts only.

Run with Python 3.10+ (standard library). Prints JSON. No writes, network or CUDA.
"""
from collections import Counter
from hashlib import sha256
import json
from math import comb, prod
from pathlib import Path


BASE = (Path(__file__).resolve().parents[2] / "_legacy/results/experiments"
        / "p2-shared-peft/20261008-046-b2-b3")
FILES = (
    ("B3-first50-protocol-gate.json", "PASS_PROTOCOL_FIRST50", 20, 25),
    ("boundary-25-29-v1-first50-protocol-gate.json", "PASS_PROTOCOL_BOUNDARY_FIRST50", 25, 30),
    ("boundary-30-39-v1-first100-protocol-gate.json", "PASS_PROTOCOL_BOUNDARY_FIRST100", 30, 40),
)
NAMES = ("A4", "B3", "A0", "BF16")


def require(condition, note):
    if not condition:
        raise ValueError(note)


def task_interval(deltas, episodes):
    # Exact distribution of the task-cluster empirical bootstrap. Draw 10 tasks
    # with replacement, retaining every reset in each drawn task as a pair.
    dist = {0: 1}
    for _ in deltas:
        new = Counter()
        for total, ways in dist.items():
            for delta in deltas:
                new[total + delta] += ways
        dist = new
    def pct(q):
        cum = 0
        for total, ways in sorted(dist.items()):
            cum += ways
            if 1000 * cum >= q * sum(dist.values()):
                return 100 * total / episodes
    return [pct(25), pct(975)]


def compute():
    hashes = {}
    def read(name):
        data = (BASE / name).read_bytes()
        hashes[name] = sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        return json.loads(data)

    rows, queries = {}, Counter()
    for name, gate, start, end in FILES:
        record = read(name)
        n = 10 * (end - start)
        part = record["paired_rows"]
        require(record["gate"] == gate and record["paired_episodes"] == len(part) == n, name)
        for r in part:
            key = (r["task_id"], r["init_state_index"])
            require(key not in rows and key[0] in range(10) and key[1] in range(start, end), key)
            require(all(type(r[k]) is bool for k in NAMES), key)
            rows[key] = r
        for k in NAMES:
            case = record["cases"][k]
            require(case["episodes"] == n and case["successes"] == sum(r[k] for r in part), k)
            require(type(case["query_count"]) is int and case["query_count"] >= n, k)
            queries[k] += case["query_count"]
    require(set(rows) == {(t, s) for t in range(10) for s in range(20, 40)}, "missing key")
    wins = {k: sum(r[k] for r in rows.values()) for k in NAMES}
    require(wins == dict(A4=30, B3=192, A0=195, BF16=194), "unexpected cohort")
    calls = {k: queries[k] / wins[k] for k in NAMES}
    cells = {s: [] for s in ("both", "A0_only", "B3_only", "neither")}
    for key, r in sorted(rows.items()):
        label = ("neither", "B3_only", "A0_only", "both")[2 * r["A0"] + r["B3"]]
        cells[label].append(key)
    a, b = (len(cells[k]) for k in ("A0_only", "B3_only"))
    p = min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / (2 ** (a + b)))
    delta = [sum(rows[t, s]["A0"] - rows[t, s]["B3"] for s in range(20, 40)) for t in range(10)]
    art = read("B3-train1000-artifact.json")
    targets = art["targets"]
    require(art["gate"] == "PASS_TRAIN_CONTRACT" and art["model_id"] == "B3"
            and art["base"] == "A4" and art["steps"] == 1000, "wrong adapter")
    require(len(targets) == len({t["name"] for t in targets}) == 224, "wrong scope")
    require(all(t["name"].startswith("language_model.") and t["rank"] == 8 and
                t["bits"] == 2 and t["group"] == 64 and len(t["shape"]) == 2 and
                t["parameters"] == 8 * sum(t["shape"]) for t in targets), "unexpected tensor")
    weights = sum(prod(t["shape"]) for t in targets)
    factors = sum(sum(t["shape"]) for t in targets)
    require(8 * factors == 19_988_480 and weights == 6_476_005_376, "unexpected size")
    mib = 2 ** 20
    return {
        "scope": "Historical Spatial development only, task 0-9, reset 20-39, no new model execution",
        "source_sha256_lf": hashes, "pairs": len(rows),
        "successes": wins, "total_queries_including_failures": dict(queries),
        "queries_per_success": calls,
        "A0_vs_B3": {
            "counts": {k: len(v) for k, v in cells.items()},
            "task_reset_except_both": {k: v for k, v in cells.items() if k != "both"},
            "net_successes_by_task": delta, "difference_pp": 100 * (a - b) / len(rows),
            "task_bootstrap_percentile_95_pp": task_interval(delta, len(rows)),
            "exact_two_sided_mcnemar_p_descriptive": p,
            "hindsight_whole_episode_successes": len(rows) - len(cells["neither"]),
            "equal_cost_mean_query_latency_ratio_B3_over_A0": calls["A0"] / calls["B3"]},
        "language_224_theory_excluding_metadata": {
            "weights": weights, "w2_mib": weights / 4 / mib, "w4_mib": weights / 2 / mib,
            "w2_plus_w4_bank_mib": 3 * weights / 4 / mib,
            "BF16_factors_by_rank": {r: {"parameters": r * factors, "mib": 2 * r * factors / mib,
                                        "extra_linear_MAC_percent_per_token": 100 * r * factors / weights}
                                     for r in (4, 8, 16)}},
        "historical_B3_training_seconds": art["training_seconds"],
        "deployment_latency_measured": False,
    }


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, allow_nan=False))
