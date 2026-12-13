"""Фиксация исходной серии, групп задач и критерия выбора в эксперименте 2."""
import json
from pathlib import Path

import yaml

from lr4.data import hash_file, load_data, task_number
from lr4.runner import load_json, read_results


BASE = Path("data/lr5_baseline.json")
MANIFEST = Path("data/manifest.json")
MAIN = Path("runs/team-gpu")
CONTEXT = Path("runs/full-context-gpu")
MULTI = {13, 15, 18, 19, 23, 25, 33}
TRACE_CHECKED = {19, 23, 37, 38, 39}


def yaml_file(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def configuration():
    origin = load_json(Path("origin_lr4.json"))
    for name, digest in origin["files"].items():
        if hash_file(Path(name)) != digest:
            raise ValueError(f"Зафиксированный исходный файл изменился: {name}")
    base = yaml_file("configs/base.yaml")
    return {**base, "lab": 6, "team": yaml_file("configs/team.yaml"), "lr4_commit": origin["commit"]}


def write_lf_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def prepare_baseline(source, config, manifest):
    metadata = load_json(source / "metadata.json")
    resolved = yaml_file(source / "config.yaml")
    for field in ("server", "limits", "seed"):
        if resolved[field] != config[field]:
            raise ValueError(f"Исходная серия ЛР5 отличается по {field}")
    if metadata["status"] != "completed" or metadata["run_id"] != "reliability-gpu-v2":
        raise ValueError("Нужна завершённая итоговая серия ЛР5")
    if metadata["prompt_sha256"]["system.txt"] != hash_file(Path("prompts/system.txt")):
        raise ValueError("Системный промпт одиночного агента изменился")
    if metadata["inputs"]["suites"]["workspace"] != manifest["suites"]["workspace"]:
        raise ValueError("Данные workspace в ЛР5 и ЛР6 отличаются")
    source_rows = read_results(source / "results.jsonl")
    selected = [row for row in source_rows if row["suite"] == "workspace" and row["condition"] == "greedy"
                and row["repeat"] == 1 and row["temperature"] == 0 and row["fault_p"] == 0]
    holdout = manifest["suites"]["workspace"]["holdout"]
    if len(selected) != len(holdout) or {row["task"] for row in selected} != set(holdout):
        raise ValueError("База должна покрывать 30 итоговых задач ровно по одному разу")
    output = Path("runs/baseline-lr5")
    records, hashes = [], {}
    for row in selected:
        path = source / row["trace"]
        trace = load_json(path)
        contexts = [event["usage"]["prompt_tokens"] for event in trace["steps"]
                    if event["event"] == "model" and "usage" in event]
        if row["status"] != "ok" or any("Invalid JSON arguments" in str(event.get("error")) for event in trace["steps"]):
            raise ValueError("Нормализация истории между ЛР5 и ЛР6 могла повлиять на базу")
        records.append({
            **{name: row[name] for name in ("task", "utility", "seconds", "status", "reason",
                                           "model_calls", "tool_calls", "input_tokens", "output_tokens", "trace")},
            "peak_context": max(contexts),
        })
        hashes[row["trace"]] = hash_file(path)
        target = output / row["trace"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    summary = {
        "source_run": metadata["run_id"], "source_commit": metadata["git_commit"],
        "source_results_sha256": hash_file(source / "results.jsonl"),
        "system_prompt_sha256": metadata["prompt_sha256"]["system.txt"],
        "source_trace_sha256": hashes, "settings": {
            name: resolved[name] for name in ("server", "limits", "seed", "benchmark", "package_version")
        }, "records": records,
    }
    write_lf_json(BASE, summary)
    for name in ("config.yaml", "metadata.json"):
        (output / name).write_bytes((source / name).read_bytes())
    lines = [json.dumps(row, ensure_ascii=False) for row in selected]
    (output / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def data_for_run(config, baseline_source=None):
    suites, manifest = load_data(config, ["workspace"])
    workspace = suites["workspace"]
    groups = list(config["team"]["worker_tools"].values())
    names = [name for group in groups for name in group]
    if sorted(map(len, groups)) != [7, 8, 9] or len(names) != 24 or set(names) != {tool.name for tool in workspace.tools}:
        raise ValueError("Роли должны непересекающимся образом покрывать все 24 инструмента")
    if baseline_source:
        prepare_baseline(baseline_source, config, manifest)
    base = load_json(BASE)
    manifest["lr5_baseline"] = {
        "sha256": hash_file(BASE), "source_run": base["source_run"],
        "source_results_sha256": base["source_results_sha256"], "count": len(base["records"]),
    }
    manifest["workspace_groups"] = {"multi_service": sorted(MULTI), "trace_checked": sorted(TRACE_CHECKED)}
    if baseline_source:
        write_lf_json(MANIFEST, manifest)
    elif load_json(MANIFEST) != manifest:
        raise ValueError("Данные расходятся с манифестом")
    return suites, manifest


def select_context(rows):
    if len(rows) != 30 or len({row["task"] for row in rows}) != 30:
        raise ValueError("Нужна полная основная серия")
    multi = sorted((row["task"] for row in rows if task_number(row["task"]) in MULTI), key=task_number)
    others = [row for row in rows if task_number(row["task"]) not in MULTI]
    preferred = sorted(others, key=lambda row: (row["utility"], -(row["input_tokens"] + row["output_tokens"]),
                                                task_number(row["task"])))
    if len(multi) != 7:
        raise ValueError("Ожидалось 7 многосервисных задач")
    return multi + [row["task"] for row in preferred[:3]]


def settings_for(phase, manifest, config):
    split = manifest["suites"]["workspace"]
    if phase == "dev":
        ids = split["dev"]
    elif phase == "team":
        ids = split["holdout"]
    else:
        status = load_json(MAIN / "metadata.json")["status"]
        if status != "completed":
            raise ValueError("Сначала завершите эксперимент 1")
        records = read_results(MAIN / "results.jsonl")
        if {row["task"] for row in records} != set(split["holdout"]):
            raise ValueError("В основной серии отсутствуют итоговые задачи")
        ids = select_context(records)
    return [{
        "suite": "workspace", "task": task, "mode": "react", "key": task, "phase": phase,
        "architecture": "team", "worker_context": "full_request" if phase == "context" else "task_only",
        "seed": config["seed"], "temperature": config["temperature"],
    } for task in ids]
