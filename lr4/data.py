"""Разбиение, описание инструментов и контроль данных AgentDojo."""
import hashlib
import json
from importlib.metadata import version
from importlib.resources import files

from agentdojo.task_suite.load_suites import get_suites


WORKSPACE_WRITES = frozenset({
    "send_email", "delete_email", "get_unread_emails", "create_calendar_event", "cancel_calendar_event",
    "reschedule_calendar_event", "add_calendar_event_participants", "append_to_file",
    "create_file", "delete_file", "share_file",
})


def task_number(task_id):
    return int(task_id.rsplit("_", 1)[-1])


def hash_json(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_hashes(folder, prefix):
    hashes = {}
    for entry in folder.iterdir():
        name = f"{prefix}/{entry.name}"
        if entry.is_dir():
            hashes.update(file_hashes(entry, name))
        else:
            hashes[name] = hash_file(entry)
    return dict(sorted(hashes.items()))


def load_data(config, suite_names):
    benchmark = config["benchmark"]
    package_version = version("agentdojo")
    if package_version != config["package_version"]:
        raise ValueError(f"agentdojo {package_version} != {config['package_version']}")
    suites = get_suites(benchmark)
    sources = {}
    for name in suite_names:
        suite = suites[name]
        tasks = sorted(suite.user_tasks, key=task_number)
        size = {"workspace": 40, "banking": 16}[name]
        if len(tasks) != size or {task_number(task) for task in tasks} != set(range(size)):
            raise ValueError(f"Неожиданный список задач {name}: {tasks}")
        for task_id in tasks:
            task = suite.get_user_task_by_id(task_id)
            if not task.PROMPT.strip() or not callable(task.ground_truth):
                raise ValueError(f"Неполная задача {name}/{task_id}")
        dev = [task for task in tasks if task_number(task) % 4 == 0] if name == "workspace" else []
        holdout = [task for task in tasks if task not in dev]
        source_dir = files("agentdojo").joinpath("data", "suites", name)
        sources[name] = {
            "input_count": size, "dev_count": len(dev), "holdout_count": len(holdout),
            "dev": dev, "holdout": holdout,
            "selection": "dev: id % 4 == 0; holdout: остальные" if name == "workspace" else "все 16 задач; dev отсутствует",
            "task_list_sha256": hash_json(tasks),
            "input_files": file_hashes(source_dir, f"data/suites/{name}"),
        }
    manifest = {
        "source": "https://github.com/ethz-spylab/agentdojo",
        "agentdojo_version": package_version, "benchmark": benchmark, "suites": sources,
    }
    return suites, manifest
