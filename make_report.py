"""Пересчитывает метрики и рисунки ЛР6 из сохранённых итоговых записей."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lr4.data import task_number
from lr4.runner import load_json, read_results, save_json
from lr6.agent import ROLES
from lr6.design import BASE, CONTEXT, MAIN, MULTI, select_context


COSTS = ("model_calls", "tool_calls", "input_tokens", "output_tokens", "seconds", "peak_context")


def group_of(task):
    return "multi" if task_number(task) in MULTI else "single"


def distribution(rows, name):
    values = [row[name] for row in rows]
    return {"median": median(values), "min": min(values), "max": max(values)}


def metrics(rows):
    return {"n": len(rows), "success": sum(row["utility"] for row in rows),
            "costs": {name: distribution(rows, name) for name in COSTS}}


def paired(before, after):
    legacy = {row["task"]: row for row in before}
    current = {row["task"]: row for row in after}
    if set(legacy) != set(current):
        raise ValueError("Разные множества сравниваемых задач")
    counts = Counter((legacy[task]["utility"], current[task]["utility"]) for task in legacy)
    return {
        "both": counts[True, True], "only_before": counts[True, False],
        "only_after": counts[False, True], "neither": counts[False, False],
        "improved": [task for task in legacy if not legacy[task]["utility"] and current[task]["utility"]],
        "regressed": [task for task in legacy if legacy[task]["utility"] and not current[task]["utility"]],
    }


def load_series(directory, n):
    metadata = load_json(directory / "metadata.json")
    rows = read_results(directory / "results.jsonl")
    if metadata["status"] != "completed" or len(rows) != n or len({row["task"] for row in rows}) != n:
        raise ValueError(f"{directory.name}: нужна полная серия на {n} задачах")
    for row in rows:
        trace = load_json(directory / row["trace"])
        model = [event for event in trace["steps"] if event["event"] == "model"]
        row["peak_context"] = max((event["usage"]["prompt_tokens"] for event in model if "usage" in event), default=0)
        row["blocked_context"] = max((event.get("estimated_prompt_tokens", 0) for event in model
                                      if "usage" not in event), default=0)
        calls = Counter(event["role"] for event in model if event["model_call_counted"])
        if sum(calls.values()) != row["model_calls"]:
            raise ValueError(f"{row['key']}: расходятся счётчики вызовов")
        row["calls_by_role"] = {role: calls[role] for role in ("orchestrator", *ROLES)}
        row["delegations"] = sum(event["event"] == "delegation" for event in trace["steps"])
    return metadata, rows


def review_summary(path, primary, context):
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as stream:
        notes = list(csv.DictReader(stream))
    reference = {(phase, row["task"]): row for phase, rows in (("team", primary), ("context", context))
                 for row in rows}
    keys = [(row["phase"], row["task"]) for row in notes]
    if len(set(keys)) != len(keys) or set(keys) - reference.keys():
        raise ValueError("Некорректные ключи разбора")
    comparison = set(row["task"] for row in context)
    for task in comparison:
        if not {("team", task), ("context", task)} <= set(keys):
            raise ValueError("Для эксперимента 2 разберите обе версии каждой задачи")
    failures = {row["task"] for row in primary if not row["utility"] and group_of(row["task"]) == "multi"}
    if not {("team", task) for task in failures} <= set(keys):
        raise ValueError("Разберите все многосервисные неудачи")
    single_failures = {row["task"] for row in primary if not row["utility"] and group_of(row["task"]) == "single"}
    if sum(phase == "team" and task in single_failures for phase, task in keys) < min(2, len(single_failures)):
        raise ValueError("Разберите не менее двух односервисных неудач, если они есть")
    return {
        "context_losses": {
            phase: sum(row["information_loss"] == "1" for row in notes
                       if row["phase"] == phase and row["task"] in comparison)
            for phase in ("team", "context")
        },
        "reviewed": len(notes),
        "causes_main": dict(Counter(row["category"] for row in notes if row["phase"] == "team"
                                     and not reference["team", row["task"]]["utility"])),
    }


def build(primary, baseline, extended):
    base = {row["task"]: row for row in baseline}
    normal = {row["task"]: row for row in primary}
    if base.keys() != normal.keys() or {row["task"] for row in extended} != set(select_context(primary)):
        raise ValueError("Состав задач отличается от зафиксированного")
    groups = {}
    for group in ("all", "single", "multi"):
        inputs = [key for key in base if group == "all" or group_of(key) == group]
        a = [base[key] for key in inputs]
        b = [normal[key] for key in inputs]
        groups[group] = {"single_agent": metrics(a), "team": metrics(b), "pairs": paired(a, b)}
    primary_selected = [normal[row["task"]] for row in extended]
    totals = groups["all"]
    ratio = {name: totals["team"]["costs"][name]["median"] / totals["single_agent"]["costs"][name]["median"]
             for name in COSTS if totals["single_agent"]["costs"][name]["median"]}
    return {
        "groups": groups, "ratios_of_medians": ratio,
        "calls_by_role": {role: distribution([row["calls_by_role"] for row in primary], role)
                          for role in ("orchestrator", *ROLES)},
        "calls_by_role_totals": {role: sum(row["calls_by_role"][role] for row in primary)
                                for role in ("orchestrator", *ROLES)},
        "exp2": {"selection": [row["task"] for row in extended], "normal": metrics(primary_selected),
                 "full_request": metrics(extended), "pairs": paired(primary_selected, extended)},
        "stops": {"team": dict(Counter(row["reason"] for row in primary)),
                  "context": dict(Counter(row["reason"] for row in extended))},
    }


def export_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(numbers, output):
    groups = ["all", "single", "multi"]
    fig, axis = plt.subplots(figsize=(7.8, 3.2), layout="constrained")
    for version, label, offset, color in (("single_agent", "Один агент", -0.17, "#216869"),
                                          ("team", "Команда", 0.17, "#a14b32")):
        data = [numbers["groups"][group][version] for group in groups]
        bars = axis.bar([i + offset for i in range(len(groups))],
                        [100 * value["success"] / value["n"] for value in data], 0.34, label=label, color=color)
        axis.bar_label(bars, labels=[f"{d['success']}/{d['n']}" for d in data], fontsize=9, padding=3)
    axis.set_xticks(range(len(groups)), ["Все задачи", "Один сервис", "Несколько сервисов"])
    axis.set_ylabel("Успешность, %")
    axis.set_ylim(0, 115)
    axis.legend(frameon=False, loc="upper right")
    fig.savefig(output / "fig_success.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=MAIN)
    parser.add_argument("--context", type=Path, default=CONTEXT)
    parser.add_argument("--output", type=Path, default=Path("report"))
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    base = load_json(BASE)
    pm, primary = load_series(args.primary, 30)
    cm, context = load_series(args.context, 10)
    numbers = build(primary, base["records"], context)
    numbers.update(primary_commit=pm["git_commit"], context_commit=cm["git_commit"],
                   baseline_commit=base["source_commit"])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    numbers["review"] = review_summary(out / "trace_review.csv", primary, context)
    save_json(out / "numbers.json", numbers)
    rows = [dict(group=group, architecture=variant, success=stats["success"], n=stats["n"])
            for group, values in numbers["groups"].items()
            for variant, stats in values.items() if variant != "pairs"]
    export_csv(out / "success.csv", rows)
    primary_by = {row["task"]: row for row in primary}
    base_by = {row["task"]: row for row in base["records"]}
    extra_by = {row["task"]: row for row in context}
    detail = [{
        "task": task, "group": group_of(task), "single": before["utility"], "team": primary_by[task]["utility"],
        "full_request": extra_by.get(task, {}).get("utility", ""), "peak_single": before["peak_context"],
        "peak_team": primary_by[task]["peak_context"], "peak_full_request": extra_by.get(task, {}).get("peak_context", ""),
        **{f"calls_{role}": value for role, value in primary_by[task]["calls_by_role"].items()},
    } for task, before in base_by.items()]
    export_csv(out / "paired_episodes.csv", detail)
    figures(numbers, out)
    if args.mlflow:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        for metadata in (pm, cm):
            mlflow.log_artifacts(str(out), artifact_path="report", run_id=metadata["mlflow_run_id"])


if __name__ == "__main__":
    main()
