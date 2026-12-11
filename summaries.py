"""Paired comparisons and ranks, using exact counts on the same 10,000 images."""
from itertools import combinations
from statistics import mean, stdev

MODELS = ("softmax", "mlp_small", "mlp_large", "cnn_small", "cnn_large")
METHODS = ("sgd", "momentum", "adam", "adamw")
BUDGETS = (1, 5)
SEEDS = ((1171, 2171), (1172, 2172), (1173, 2173))
TEST_SIZE = 10000

def compare(a, b):
    return (a > b) - (a < b)


def ranked(values):
    """Competition ranks and ordered groups; equal integer scores share a rank."""
    scores = sorted(set(values.values()), reverse=True)
    groups = [[name for name, score in values.items() if score == value] for value in scores]
    ranks = {}
    for group in groups:
        rank = len(ranks) + 1
        ranks.update({name: rank for name in group})
    return ranks, groups


def ordering_change(before, after):
    if before is None or after is None:
        return "incomplete"
    if before == after:
        return "same"
    if not before:
        return "tie_broken"
    if not after:
        return "tie_formed"
    return "reversed"


def paired(left, right):
    """Differences in percentage points; each coordinate uses the same seed."""
    diffs = [a - b if a is not None and b is not None else None for a, b in zip(left, right)]
    valid = [d for d in diffs if d is not None]
    factor = 100 / TEST_SIZE
    out = {f"seed_{seed}_gap_pp": None if d is None else d * factor
           for (seed, _), d in zip(SEEDS, diffs)}
    n = len(valid)
    full = n == len(SEEDS)
    total = sum(valid)
    # Compare mean^2 against the sample variance exactly using integer correct counts.
    near = (total != 0 and total**2 * (n - 1) <= n * (n * sum(d*d for d in valid) - total**2))
    out.update(paired_seeds=n, mean_gap_pp=mean(valid)*factor if full else None,
               sample_sd_gap_pp=stdev(valid)*factor if full else None,
               exact_mean_tie=(total == 0) if full else None,
               nonzero_gap_within_one_paired_sd=near if full else None)
    return out


def summarize(cells):
    summary, comparisons, changes, rankings = [], [], [], []
    panel_winners = {}
    for model in MODELS:
        for budget in BUDGETS:
            panel = {name: cells[model, name, budget] for name in METHODS}
            val_scores = {name: cell["val_correct"] for name, cell in panel.items()}
            test_scores = {name: sum(cell["scores"]) for name, cell in panel.items()
                           if None not in cell["scores"]}
            val_rank, val_groups = ranked(val_scores)
            test_rank, test_groups = ranked(test_scores)
            missing = [name for name in METHODS if name not in test_scores]
            panel_winners[model, budget] = (val_groups[0], None if missing else test_groups[0])
            rankings.append(dict(model=model, budget=budget,
                validation_groups_best_first=" > ".join(" = ".join(g) for g in val_groups),
                test_groups_best_first_complete_methods=" > ".join(" = ".join(g) for g in test_groups),
                missing_three_seed_methods=" | ".join(missing), all_methods_complete=not missing,
                validation_test_same_top_set=(set(val_groups[0]) == set(test_groups[0])) if not missing else None))
            for name, cell in panel.items():
                scores = cell["scores"]
                full = name in test_scores
                row = dict(model=model, optimizer=name, budget=budget, version=cell["version"],
                           setting_id=cell["id"], selected_trial=cell["trial"],
                           learning_rate=cell["lr"], validation_correct=val_scores[name],
                           validation_pct=val_scores[name]/100, validation_rank=val_rank[name])
                for (seed, _), score in zip(SEEDS, scores):
                    row[f"correct_seed_{seed}"] = score
                    row[f"pct_seed_{seed}"] = score/100 if score is not None else None
                row.update(test_correct_sum=test_scores.get(name),
                           test_mean_pct=mean(scores)/100 if full else None,
                           test_sample_sd_pp=stdev(scores)/100 if full else None,
                           test_rank_among_complete=test_rank.get(name),
                           completed_seeds=sum(s is not None for s in scores), attempted_seeds=len(scores))
                summary.append(row)
            for left, right in combinations(METHODS, 2):
                gap = val_scores[left] - val_scores[right]
                test_sign = (compare(test_scores[left], test_scores[right])
                             if left in test_scores and right in test_scores else None)
                first_left, first_right = cells[model, left, 1], cells[model, right, 1]
                first_val = compare(first_left["val_correct"], first_right["val_correct"])
                first_test = (compare(sum(first_left["scores"]), sum(first_right["scores"]))
                              if None not in first_left["scores"] and None not in first_right["scores"] else None)
                comparisons.append(dict(model=model, budget=budget, left=left, right=right,
                    validation_pair_change_1_to_5=ordering_change(first_val, compare(gap, 0)) if budget == 5 else None,
                    test_pair_change_1_to_5=ordering_change(first_test, test_sign) if budget == 5 else None,
                    validation_left_minus_right_pp=gap/100,
                    validation_to_test_order=ordering_change(compare(gap, 0), test_sign),
                    **paired(panel[left]["scores"], panel[right]["scores"])))
        for name in METHODS:
            first, fifth = (cells[model, name, b] for b in BUDGETS)
            changes.append(dict(model=model, optimizer=name, preset_trial=first["trial"],
                tuned_trial=fifth["trial"], same_setting_reused=first["id"] == fifth["id"],
                validation_five_minus_one_pp=(fifth["val_correct"] - first["val_correct"])/100,
                **paired(fifth["scores"], first["scores"])))
        start_val, start_test = panel_winners[model, 1]
        end_val, end_test = panel_winners[model, 5]
        val_changed = set(start_val) != set(end_val)
        test_changed = (set(start_test) != set(end_test)) if start_test and end_test else None
        # Only the budget-five row records what changed from budget one.
        for row in rankings[-2:]:
            at_five = row["budget"] == 5
            row.update(validation_top_set_changed_1_to_5=val_changed if at_five else None,
                       test_top_set_changed_1_to_5=test_changed if at_five else None,
                       same_top_set_transition=(set(start_val) == set(start_test) and
                                                set(end_val) == set(end_test))
                                               if at_five and test_changed is not None else None)
    return {"test_summary.csv": summary, "paired_comparisons.csv": comparisons,
            "budget_changes.csv": changes, "rankings.csv": rankings}
