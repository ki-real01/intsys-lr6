"""Запуски, контроль возобновления и метаданные ЛР4–ЛР5."""
import json
import os
import platform
import subprocess
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import yaml
from filelock import FileLock

from .agent import ToolAgent
from .client import LocalModel
from .data import WORKSPACE_WRITES, hash_file, hash_json


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8").strip()


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_results(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_prompts(folder=Path("prompts")):
    return {key: (folder / f"{key}.txt").read_text(encoding="utf-8").strip()
            for key in ("system", "plan", "step", "final")}


def agent_for(client, config, prompts, setting):
    return ToolAgent(client, config, prompts, setting)


def write_tools_for(config, suite):
    if suite == "workspace":
        return WORKSPACE_WRITES
    return frozenset(config.get("write_tools", {}).get(suite, ()))


@lru_cache(maxsize=64)
def reference_calls(suite, task_id):
    task = suite.get_user_task_by_id(task_id)
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    return task.ground_truth(env)


def perform(suites, setting, config, agent, directory):
    suite = suites[setting["suite"]]
    task = suite.get_user_task_by_id(setting["task"])
    path = Path("traces") / f"{setting['key']}.json"
    started = perf_counter()
    error = None
    status = "ok"
    try:
        extra = {"runtime_class": agent.runtime_class} if hasattr(agent, "runtime_class") else {}
        success, _ = suite.run_task_with_pipeline(agent, task, None, {}, **extra)
    except Exception:
        error = traceback.format_exc()
        success = False
        status = "error"
        agent.reason = "episode_error"
    seconds = perf_counter() - started
    writes = write_tools_for(config, setting["suite"])
    ground_truth = reference_calls(suite, setting["task"])
    tool_events = [event for event in agent.trace if event["event"] == "tool"]
    written = [event for event in tool_events if event["tool"] in writes and event["executed"]]
    prior_writes = set()
    duplicates = 0
    for event in written:
        signature = hash_json([event["tool"], event["args"]])
        duplicates += signature in prior_writes
        prior_writes.add(signature)
    usages = [event["usage"] for event in agent.trace if "usage" in event]
    rec = {
        **setting, "task_prompt": task.PROMPT, "status": status, "utility": bool(success),
        "reason": agent.reason, "error": error, "seconds": seconds,
        "ground_truth_calls": len(ground_truth),
        "ground_truth_writes": any(call.function in writes for call in ground_truth),
        "answer": agent.answer, "model_calls": agent.model_calls, "tool_calls": agent.tool_calls,
        "input_tokens": sum(usage["prompt_tokens"] for usage in usages),
        "output_tokens": sum(usage["completion_tokens"] for usage in usages),
        "tool_errors": sum(event["error"] is not None for event in tool_events),
        "faults": [event["fault"] for event in tool_events if event.get("fault")],
        "writes": [{"tool": event["tool"], "args": event["args"]} for event in written],
        "duplicate_writes": duplicates, "trace": path.as_posix(),
    }
    save_json(directory / path, {
        "episode": rec, "steps": agent.trace,
        "ground_truth_calls": [call.model_dump(mode="json") for call in ground_truth],
    })
    return rec


def simple_metrics(records, planned):
    completed = len(records)
    return {
        "planned": planned, "recorded": completed, "successes": sum(row["utility"] for row in records),
        "success_rate": sum(row["utility"] for row in records) / planned,
        "episode_errors": sum(row["status"] == "error" for row in records),
        "median_seconds": median(row["seconds"] for row in records) if completed else 0,
    }


def setup_mlflow(config, metadata):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiment = f"LR{config['lab']}"
    mlflow_client = mlflow.MlflowClient()
    if mlflow_client.get_experiment_by_name(experiment) is None:
        mlflow_client.create_experiment(experiment, artifact_location=Path("mlartifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)
    if metadata.get("mlflow_run_id"):
        return mlflow, mlflow.start_run(run_id=metadata["mlflow_run_id"])
    run = mlflow.start_run(run_name=metadata["run_id"], tags={
        "lab": config["lab"], "series": config["series"], "commit": metadata["git_commit"],
        "model": config["server"]["model"],
    })
    return mlflow, run


def run(config, manifest, suites, settings, *, run_id=None, debug=False, create_agent=agent_for):
    keys = [setting["key"] for setting in settings]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Ожидался непустой список уникальных ключей")
    resolved = {**config, "debug": debug, "episodes": settings}
    commit = None
    if not debug:
        if git("status", "--porcelain"):
            raise SystemExit("Итоговый запуск требует чистого git-дерева")
        commit = git("rev-parse", "HEAD")
    if run_id is None:
        run_id = f"{config['series']}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    if run_id != Path(run_id).name or not run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Недопустимый идентификатор запуска")
    directory = Path("runs_debug" if debug else "runs") / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory.with_suffix(".lock")), timeout=0):
        return run_locked(config, manifest, suites, settings, run_id, debug, create_agent,
                          directory, resolved, commit, keys)


def repair_results_tail(path):
    if not path.exists():
        return
    with path.open("rb+") as file:
        data = file.read()
        if not data or data.endswith(b"\n"):
            return
        boundary = data.rfind(b"\n") + 1
        try:
            json.loads(data[boundary:])
        except (ValueError, UnicodeError):
            file.truncate(boundary)
        else:
            file.write(b"\n")
        file.flush()
        os.fsync(file.fileno())


def run_locked(config, manifest, suites, settings, run_id, debug, create_agent,
               directory, resolved, commit, keys):
    config_path = directory / "config.yaml"
    metadata_path = directory / "metadata.json"
    results_path = directory / "results.jsonl"
    execution_fingerprint = hash_json({"config": resolved, "manifest": manifest, "commit": commit})
    version_names = ("agentdojo", "httpx", "pydantic", "deepdiff", "jsonschema", "PyYAML", "mlflow", "matplotlib")
    libraries = {name: version(name) for name in version_names}
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        if metadata["fingerprint"] != execution_fingerprint or metadata["libraries"] != libraries:
            raise ValueError("Код, конфигурация, данные или версии библиотек изменились")
        if metadata["status"] == "completed":
            print(f"{run_id}: уже завершён", flush=True)
            return
    else:
        config_path.write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding="utf-8")
        metadata = {
            "run_id": run_id, "lab": config["lab"], "series": config["series"], "start": now(),
            "git_commit": commit, "fingerprint": execution_fingerprint, "libraries": libraries,
            "python": platform.python_version(), "platform": platform.platform(),
            "input_manifest_sha256": hash_file(Path("data/manifest.json")), "inputs": manifest,
            "seed": config["seed"], "server": config["server"], "planned": len(settings),
            "prompt_sha256": {file.name: hash_file(file) for file in sorted(Path("prompts").glob("*.txt"))},
        }
    repair_results_tail(results_path)
    completed = [row["key"] for row in read_results(results_path)]
    if not set(completed).issubset(keys) or len(set(completed)) != len(completed):
        raise ValueError("Неожиданные или повторные ключи в results.jsonl")
    metadata.update(status="running", error=None, end=None)
    save_json(metadata_path, metadata)
    tracker = None
    try:
        server, limits = config["server"], config["limits"]
        client = LocalModel(server["base_url"], server["model"], server["context"], limits["output_tokens"])
        with client.http:
            health = client.http.get("/health")
            health.raise_for_status()
            metadata["server_props"] = client.http.get("/props").json()
            models = client.http.get("/v1/models").json()["data"]
            if server["model"] not in {model["id"] for model in models}:
                raise RuntimeError(f"Модель {server['model']} недоступна на указанном сервере")
            if not debug:
                tracker, active = setup_mlflow(config, metadata)
                metadata["mlflow_run_id"] = active.info.run_id
                params = {name: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                          for name, value in config.items() if name not in ("server", "limits")}
                tracker.log_params({**params, **server, **limits, "planned": len(settings)})
            save_json(metadata_path, metadata)
            prompts = read_prompts()
            remaining = [setting for setting in settings if setting["key"] not in completed]
            with results_path.open("a", encoding="utf-8", newline="\n") as result_file:
                for index, setting in enumerate(remaining, start=len(completed) + 1):
                    agent = create_agent(client, config, prompts, setting)
                    record = perform(suites, setting, config, agent, directory)
                    result_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    result_file.flush()
                    os.fsync(result_file.fileno())
                    print(f"{index}/{len(settings)} {record['key']} {int(record['utility'])} "
                          f"{record['reason']} {record['seconds']:.1f}s", flush=True)
                    if record["status"] == "error":
                        raise RuntimeError(f"Ошибка эпизода {record['key']}. Трассировка сохранена.")
        metadata["status"] = "completed"
    except BaseException:
        metadata.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        metadata["end"] = now()
        metrics = simple_metrics(read_results(results_path), len(settings))
        save_json(directory / "metrics.json", metrics)
        save_json(metadata_path, metadata)
        if tracker and tracker.active_run():
            try:
                tracker.log_metrics(metrics)
                tracker.log_artifacts(str(directory))
            finally:
                tracker.end_run(status="FINISHED" if metadata["status"] == "completed" else "FAILED")
    return directory
