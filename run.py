"""Подготовка базы или запуск одной серии ЛР6."""
import argparse
from pathlib import Path

from lr4.data import hash_file
from lr4.runner import agent_for, run
from lr6.agent import ROLES, Team
from lr6.design import MAIN, configuration, data_for_run, settings_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-baseline", type=Path)
    parser.add_argument("--phase", choices=("dev", "team", "context"), default="team")
    parser.add_argument("--architecture", choices=("single", "team"), default="team")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.architecture == "single" and args.phase == "context":
        parser.error("Дополнительный контекст применяется только к исполнителям")
    config = configuration()
    suites, manifest = data_for_run(config, args.prepare_baseline)
    if args.prepare_baseline:
        return
    settings = settings_for(args.phase, manifest, config)
    config["series"] = f"{args.architecture}-{args.phase}"
    config["architecture"] = args.architecture
    if args.phase == "context":
        config["selection_source_sha256"] = hash_file(MAIN / "results.jsonl")
    for setting in settings:
        setting["architecture"] = args.architecture
    default_name = {"dev": "dev-gpu", "team": "team-gpu", "context": "full-context-gpu"}[args.phase]
    if args.architecture == "single":
        default_name = f"single-{args.phase}-gpu"
    roles = {role: (Path("prompts") / f"{role}.txt").read_text(encoding="utf-8").strip()
             for role in (*ROLES, "orchestrator")}

    def create_team(client, resolved, prompts, setting):
        return Team(client, resolved, roles, setting)

    run(config, manifest, suites, settings, run_id=args.run_id or default_name, debug=args.phase == "dev",
        create_agent=create_team if args.architecture == "team" else agent_for)


if __name__ == "__main__":
    main()
