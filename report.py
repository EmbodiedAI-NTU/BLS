import argparse
import csv
import json
from collections import defaultdict
from math import hypot
from pathlib import Path
from statistics import mean, pstdev, stdev

RESULTS = Path("results")
DOMAINS = (
    "antmaze-mn",
    "antmaze-ln",
    "antmaze-ms",
    "antmaze-ls",
    "antmaze-me",
    "cube-single",
    "cube-double",
    "scene",
    "puzzle-3x3",
)
AGENTS = ("laplacian", "icvf", "hilp", "fb", "tdjepa")
DMC = ("walker", "cheetah", "quadruped", "pointmass")
THRESHOLDS = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def write(name, header, rows):
    path = RESULTS / f"{name}.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow([round(x, 5) if isinstance(x, float) else x for x in row])
    print(path)


def read(key):
    data = json.loads((RESULTS / f"{key}.json").read_text())
    return data["results"] if isinstance(data, dict) else data


def score(prefix, field):
    values = [100 * mean(r[field] for r in read(f"{prefix}/{seed}")) for seed in range(3)]
    return mean(values), stdev(values)


def average(pairs, rounded=True):
    values, errors = zip(*pairs)
    if rounded:
        values = [round(v, 1) for v in values]
        errors = [round(e, 1) for e in errors]
    return mean(values), hypot(*errors) / len(errors)


def show(pair):
    return f"{pair[0]:.1f} +/- {pair[1]:.1f}"


def ogbench():
    rows = []
    for suite in ("state", "pixels"):
        for agent in AGENTS:
            values = [[score(f"{suite}/{agent}/{domain}", k) for k in ("ls", "bls")] for domain in DOMAINS]
            values.append([average(column) for column in zip(*values)])
            for domain, pair in zip((*DOMAINS, "Average"), values):
                rows.append([suite, agent, domain, *map(show, pair)])
    write("ogbench", ["Observation", "Representation", "Domain", "OLS", "BLS"], rows)


def comparisons():
    rows = defaultdict(list)
    for domain in DOMAINS:
        methods = []
        for agent in AGENTS:
            key = f"{agent}/{domain}"
            ols, bls = [score(f"state/{key}", k) for k in ("ls", "bls")]
            rela, lola = [score(f"{m}/{key}", m) for m in ("rela", "lola")]
            methods.append([ols, rela, lola, bls])
            if agent == "fb":
                zol = score(f"zol/{key}", "zol")
                anchored = score(f"bls_zol/{key}", "bls")
                rows["fb_anchors"].append([ols, zol, bls, anchored])
                rows["fb_baselines"].append([ols, zol, bls, anchored, rela, lola])
            else:
                rows[agent].append([ols, bls, rela, lola])
        rows["online_average"].append([average(column) for column in zip(*methods)])
    headers = {
        "fb_anchors": ["OLS", "ZOL", "BLS@OLS", "BLS@ZOL"],
        "online_average": ["OLS", "ReLA", "LoLA", "BLS"],
        "fb_baselines": ["OLS", "ZOL", "BLS@OLS", "BLS@ZOL", "ReLA", "LoLA"],
    }
    by_agent = []
    for name, values in rows.items():
        values.append([average(column, rounded=name != "online_average") for column in zip(*values)])
        data = [[domain, *map(show, row)] for domain, row in zip((*DOMAINS, "Average"), values)]
        if name in headers:
            write(name, ["Domain", *headers[name]], data)
        else:
            by_agent.extend([[name, *row] for row in data])
    write("online_by_representation", ["Representation", "Domain", "OLS", "BLS", "ReLA", "LoLA"], by_agent)


def dimensions():
    rows = []
    for d in (25, 50, 100, 200, 500, 1000):
        key = "state/hilp/antmaze-mn" if d == 50 else f"dimensions/hilp/{d}"
        rows.append([d, show(score(key, "ls")), show(score(key, "bls"))])
    write("dimensions", ["Dimension", "OLS", "BLS"], rows)


def dmc():
    tasks = defaultdict(list)
    groups = []
    for domain in DMC:
        for agent in AGENTS[1:]:
            seeds = [read(f"dmc/{agent}/{domain}/{i}") for i in range(3)]
            values = []
            for rows in zip(*seeds, strict=True):
                pair = [mean(r[k] for r in rows) for k in ("ls", "bls")]
                tasks[domain + "-" + rows[0]["task"].replace("_", "-")].extend(map(round, pair))
                values.append(pair)
            groups.append([domain, agent, *map(mean, zip(*values))])
    tasks["Average"] = list(map(mean, zip(*tasks.values())))
    for values in tasks.values():
        values.extend([mean(values[::2]), mean(values[1::2])])
    header = [f"{a} {m}" for a in (*AGENTS[1:], "Average") for m in ("OLS", "BLS")]
    write("dmc", ["Task", *header], [[task, *[round(v, 1) for v in row]] for task, row in tasks.items()])
    write("dmc_by_domain", ["Domain", "Representation", "OLS", "BLS"], groups)


def goals():
    rows = []
    for metric in ("success", "proximity", "distance"):
        row = [metric]
        for key in ("ls", "psig", "wr", "bg", "bls"):
            scores = [mean(r[key][metric] for r in read(f"goal/{i}")) for i in range(1, 6)]
            row.append(f"{mean(scores):.3f} +/- {pstdev(scores):.3f}")
        rows.append(row)
    write("humenv_goal", ["Metric", "OLS", "PsiG", "WR", "B(g)", "BLS@B(g)"], rows)


def rewards():
    rows = []
    tasks = defaultdict(list)
    for i in range(1, 6):
        ls = read(f"reward/ls/{i}")
        wr = read(f"reward/wr/{i}")
        values = []
        for a, b in zip(ls, wr, strict=True):
            assert a["task"] == b["task"]
            row = [a[k] / a["expert"] for k in ("wr", "psig", "ls", "bls")] + [b["bls"] / b["expert"]]
            tasks[a["task"]].append(row)
            values.append(row)
        rows.append(list(map(mean, zip(*values))))
    summary = [f"{mean(col):.3f} +/- {pstdev(col):.3f}" for col in zip(*rows)]
    header = ["WR", "PsiG", "OLS", "BLS@OLS", "BLS@WR"]
    write(
        "humenv_reward",
        ["Checkpoint", *header],
        [[f"S-{i}", *[f"{x:.3f}" for x in row]] for i, row in enumerate(rows, 1)] + [["Mean", *summary]],
    )
    write("humenv_reward_by_task", ["Task", *header], [[k, *map(mean, zip(*v))] for k, v in tasks.items()])


def gcrl():
    rows = []
    for domain in DOMAINS:
        hilp = [score(f"state/hilp/{domain}", k)[0] for k in ("ls", "bls")]
        scores = []
        for i in range(3):
            key = f"gcrl/{domain}/{i}"
            with (RESULTS / key / "eval.csv").open() as f:
                scores.append(
                    next(float(r["evaluation/overall_success"]) for r in csv.DictReader(f) if int(r["step"]) == 1000000)
                )
        rows.append([domain, *hilp, 100 * mean(scores)])
    rows.append(["Average", *map(mean, zip(*(r[1:] for r in rows)))])
    write("gcrl", ["Domain", "OLS", "BLS", "GCRL"], rows)


def strength():
    output_rows = []
    for domain in ("antmaze-mn", "scene", "walker", "quadruped"):
        tasks = defaultdict(list)
        for seed in range(2):
            for row in read(f"lambda/{domain}/{seed}"):
                if "skip" not in row:
                    tasks[row["task"]].append(row)
        curves = []
        for values in tasks.values():
            keys = list(values[0]["lams"])
            curve = [mean(r["ls"] for r in values)] + [mean(r["lams"][k]["score"] for r in values) for k in keys]
            scale = max(abs(curve[0]), max(curve[1:]), 1e-6) if domain in DMC else 0.01
            curves.append([x / scale for x in curve])
        output_rows.append([domain, *map(mean, zip(*curves))])
    write("lambda", ["Domain", "OLS", *keys], output_rows)


def threshold():
    rows = []
    for q in THRESHOLDS:
        gains = []
        for domain in DMC:
            path = f"dmc/tdjepa/{domain}/0" if q == 0.1 else f"threshold/{domain}/{q}"
            gains.extend(r["bls"] - r["ls"] for r in read(path))
        rows.append([q, mean(gains)])
    write("threshold", ["Top fraction", "Mean return gain"], rows)


if __name__ == "__main__":
    reports = {
        "ogbench": ogbench,
        "baselines": comparisons,
        "dimensions": dimensions,
        "dmc": dmc,
        "goal": goals,
        "reward": rewards,
        "gcrl": gcrl,
        "lambda": strength,
        "threshold": threshold,
    }
    parser = argparse.ArgumentParser(description="Summarize completed evaluations in results/.")
    parser.add_argument("sections", nargs="*", help=", ".join(reports))
    args = parser.parse_args()
    for section in args.sections or reports:
        if section not in reports:
            parser.error(f"Unknown experiment: {section}")
        reports[section]()
