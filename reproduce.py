"""Reproduce the course report and talk from the saved, matched experiment records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import figures
import illustrations
from summaries import BUDGETS, METHODS, MODELS, SEEDS, summarize

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(name):
    return json.loads((RECORDS / name).read_bytes())


def records(name):
    with (RECORDS / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_rows(rows, cfg):
    starts, orders = {}, {}
    for r in rows:
        m, o, j = r["model"], r["optimizer"], r["trial"]
        require(r["learning_rate"] == cfg["grids"][o][j - 1], "Learning rate differs")
        require(r["params"] == cfg["parameter_counts"][m], "Parameter count differs")
        require(r["status"] == "complete" and r["steps"] == 5865, "Incomplete published run")
        require(r["initial_weights_sha256"] == starts.setdefault((m, r["init_seed"]), r["initial_weights_sha256"]),
                "Initial weights differ for a paired seed")
        key = r.get("order_seed", cfg["validation_order_seed"])
        require(r["batch_order_sha256"] == orders.setdefault(key, r["batch_order_sha256"]),
                "Minibatch order differs for a paired seed")
        history = r["history"]
        require([e["epoch"] for e in history] == list(range(1,16)), "Epochs missing")
        require(all(e["val_correct"]/10000 == e["val_accuracy"] for e in history), "Validation count differs")
        first = next((e for e in history if e["val_accuracy"] >= cfg["target"]), None)
        require(r["first_target_epoch"] == (first["epoch"] if first else None), "85% target epoch differs")
        require(r["seconds_to_target"] == (first["cumulative_seconds"] if first else None), "Target time differs")
        elapsed = sum(e["train_seconds"] + e["val_seconds"] for e in history)
        require(math.isclose(r["total_seconds"], elapsed, rel_tol=1e-10), "Elapsed time differs")
    require(len(starts) == 20 and len(set(orders.values())) == 4, "Wrong matched start/order coverage")


def select_and_pair(validation, repeats, cfg):
    visits = {(r["model"], r["optimizer"], r["trial"]):r for r in validation}
    scored = {(r["model"], r["optimizer"], r["trial"], r["init_seed"]):r for r in repeats}
    require(len(visits) == len(validation) == 100 and len(scored) == len(repeats) == 90, "Wrong raw coverage")
    best, cells, used = {}, {}, set()
    for model in MODELS:
        for opt in METHODS:
            for budget in range(1, 6):
                pool = [visits[model, opt, j] for j in range(1, budget+1)]
                require(all(row["init_seed"] == cfg["validation_init_seed"] for row in pool), "Wrong search seed")
                win = max(pool, key=lambda row: (row["history"][-1]["val_correct"], -row["trial"]))
                correct = win["history"][-1]["val_correct"]
                best[model, opt, budget] = correct
                if budget not in BUDGETS:
                    continue
                scores, setting_ids = [], set()
                for init, order in SEEDS:
                    key = model, opt, win["trial"], init
                    r = scored[key]
                    used.add(key)
                    require(r["order_seed"] == order and budget in r["budgets"], "Unmatched repeat")
                    cm = r["test_confusion"]
                    require(len(cm) == 10 and all(len(row) == 10 and sum(row) == 1000 and
                            all(type(n) is int and n >= 0 for n in row) for row in cm), "Invalid confusion counts")
                    n = sum(cm[k][k] for k in range(10))
                    require(n == r["test_correct"] and n/10000 == r["test_accuracy"], "Invalid test count")
                    scores.append(n)
                    setting_ids.add(r["setting_id"])
                require(len(setting_ids) == 1, "Setting ID differs by seed")
                cells[model, opt, budget] = dict(version="v2" if opt == "adamw" else "v1",
                    id=setting_ids.pop(), trial=win["trial"], lr=win["learning_rate"],
                    val_correct=correct, scores=scores)
    require(used == set(scored), "Unreferenced or duplicated repeat")
    examples = {o:scored["cnn_large", o, cells["cnn_large",o,5]["trial"], 1171] for o in ("adam", "adamw")}
    return visits, best, cells, examples


def extras(raw, best, cfg):
    sensitivity, cost, trials = [], [], []
    for m in MODELS:
        subset = [r for (model, _, _), r in raw.items() if model == m]
        hit = [r for r in subset if r["first_target_epoch"] is not None]
        hit_steps = [r["first_target_epoch"]*cfg["updates_per_epoch"] for r in hit]
        cost.append(dict(model=m, attempts=len(subset), reached=len(hit), train_seconds=sum(e["train_seconds"] for r in subset for e in r["history"]),
            validation_seconds=sum(e["val_seconds"] for r in subset for e in r["history"]),
            total_seconds=sum(r["total_seconds"] for r in subset), median_seconds_per_run=median(r["total_seconds"] for r in subset),
            peak_mib=max(r["peak_allocated_mib"] for r in subset), min_hit_updates=min(hit_steps),
            max_hit_updates=max(hit_steps), median_seconds_to_target=median(r["seconds_to_target"] for r in hit)))
        for o in METHODS:
            settings = [raw[m,o,j] for j in range(1,6)]
            counts = [r["history"][-1]["val_correct"] for r in settings]
            sensitivity.append(dict(model=m, optimizer=o, min_correct=min(counts), max_correct=max(counts),
                                    spread_pp=(max(counts)-min(counts))/100))
            for j,r in enumerate(settings,1):
                e=r["history"][-1]
                trials.append(dict(model=m, optimizer=o, trial=j, learning_rate=r["learning_rate"],
                    final_correct=e["val_correct"], best_correct_so_far=best[m,o,j], final_val_loss=e["val_loss"],
                    first_target_epoch=r["first_target_epoch"], seconds_to_target=r["seconds_to_target"],
                    total_seconds=r["total_seconds"], peak_mib=r["peak_allocated_mib"]))
    return {"sensitivity.csv": sensitivity, "cost.csv": cost, "validation_trials.csv": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output", help="dedicated directory for generated tables and figures")
    args = parser.parse_args()
    out = args.out.resolve()
    require(out != ROOT and not out.is_relative_to(RECORDS), "Choose a separate output directory")
    if out.exists() and any(out.iterdir()):
        stamp = out/"run_info.json"
        require(stamp.is_file() and json.loads(stamp.read_text())["kind"] == "fashion-mnist-course-analysis",
                "Choose an empty directory or an existing analysis output directory")
    cfg, ref = read_json("protocol.json"), read_json("reference.json")
    for name, expected in ref["raw_inputs"].items():
        require(sha(RECORDS / name) == expected, f"Input checksum differs for {name}")
    validation, repeats = records("validation.jsonl"), records("repeats.jsonl")
    validate_rows(validation+repeats,cfg)
    raw,best,cells,example_runs = select_and_pair(validation,repeats,cfg)
    tables = summarize(cells)
    tables.update(extras(raw,best,cfg))
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(prefix="fashion-review-",dir=out.parent) as tmp:
        work=Path(tmp)
        for name,rows in tables.items():
            save_table(work/name,rows)
        for name,expected in ref["tables"].items():
            require(sha(work/name) == expected, f"Recomputed table differs from locked results: {name}")
        error_result=illustrations.render(RECORDS,work,example_runs)
        require(sha(work/"error_examples.csv")==ref["error_csv_sha256"],"Official mistake selections differ")
        slide_tables=figures.render(work,tables,raw,best)
        for name,rows in slide_tables.items():
            save_table(work/name,rows)
        info=dict(kind="fashion-mnist-course-analysis",validation_runs=len(validation),repeat_runs=len(repeats),
                  matched_repeat_settings=len(repeats)//3,validation_updates_each=5865,seed_pairs=cfg["repeat_seed_pairs"],
                  search_seconds=sum(r["total_seconds"] for r in validation),
                  repeat_seconds=sum(r["total_seconds"] for r in repeats),
                  search_target_hits=sum(r["first_target_epoch"] is not None for r in validation),**error_result)
        require(info["search_target_hits"]==80 and error_result==dict(predictions_equal=9905,only_adam_correct=35,only_adamw_correct=46),
                "Locked timings/target or prediction check failed")
        (work/"run_info.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
        out.mkdir(exist_ok=True)
        for path in sorted(work.iterdir(),key=lambda p:p.name=="run_info.json"):
            path.replace(out/path.name)
    print(f"PASS: {len(validation)} validation runs, {len(repeats)} paired repeats, 40 method/model/budget cells.")
    print("Four numeric tables and the 24 error selections match their original locked reference checksums.")
    print(f"Outputs: {out}")
    tuned=[r for r in tables["test_summary.csv"] if r["model"]=="cnn_small" and r["budget"]==5 and r["optimizer"]=="adamw"][0]
    print(f"Tuned small CNN, AdamW: {tuned['test_mean_pct']:.3f}% mean, {tuned['test_sample_sd_pp']:.3f} pp seed SD.")


if __name__=="__main__":
    main()
