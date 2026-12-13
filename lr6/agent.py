"""Оркестратор и три ReAct-исполнителя с общими лимитами и средой."""
import json
from dataclasses import dataclass, field

from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import text_content_block_from_string as text

from lr4.agent import EpisodeStop, ToolAgent


ROLES = ("email", "calendar", "files")
DESCRIPTIONS = {
    "email": "Read, search or send mail and look up contacts. Return exact addresses, relevant mail content and confirmed actions.",
    "calendar": "Look up dates, check availability or manage appointments. Return exact times, event IDs and confirmed actions.",
    "files": "Find, read or manage cloud-drive files. Return exact file IDs, requested content and confirmed actions.",
}


def delegation_tools():
    return {
        f"ask_{role}_agent": {
            "type": "function",
            "function": {
                "name": f"ask_{role}_agent",
                "description": DESCRIPTIONS[role],
                "parameters": {
                    "type": "object", "additionalProperties": False, "required": ["task"],
                    "properties": {"task": {"type": "string", "description": "A complete, explicit assignment for this worker."}},
                },
            },
        } for role in ROLES
    }


@dataclass
class Budget:
    model_limit: int
    tool_limit: int
    model_calls: int = 0
    tool_calls: int = 0
    assignments: int = 0
    trace: list = field(default_factory=list)


class RestrictedRuntime:
    """Представление общего runtime для одной роли, защищённое списком инструментов."""

    def __init__(self, runtime, names):
        self.runtime = runtime
        self.functions = {name: runtime.functions[name] for name in names}

    def run_function(self, env, name, args):
        if name not in self.functions:
            return None, f"Tool {name} is unavailable to this worker."
        return self.runtime.run_function(env, name, args)


class RoleAgent(ToolAgent):
    def __init__(self, client, config, prompts, setting, budget, role, assignment=None):
        team = config["team"]
        local_limit = team["orchestrator_calls"] if role == "orchestrator" else team["worker_calls"]
        local_config = {**config, "limits": {**config["limits"], "model_calls": local_limit}}
        super().__init__(client, local_config, {"system": prompts[role]}, setting)
        self.trace = budget.trace
        self.budget, self.role, self.assignment = budget, role, assignment

    def ask(self, messages, tools, phase, **options):
        if self.budget.tool_calls >= self.budget.tool_limit:
            raise EpisodeStop("max_tools")
        if self.budget.model_calls >= self.budget.model_limit:
            raise EpisodeStop("max_team_calls")
        event_index = len(self.trace)
        calls_before = self.model_calls
        try:
            return super().ask(messages, tools, phase, **options)
        finally:
            self.budget.model_calls += self.model_calls - calls_before
            if len(self.trace) > event_index:
                self.trace[event_index].update(role=self.role, assignment=self.assignment,
                                               model_call_counted=self.model_calls > calls_before)

    def attempt(self, runtime, env, name, args, *, parse_error=None):
        if self.budget.tool_calls >= self.budget.tool_limit:
            raise EpisodeStop("max_tools")
        self.budget.tool_calls += 1
        output, error = super().attempt(runtime, env, name, args, parse_error=parse_error)
        self.trace[-1].update(
            number=self.budget.tool_calls, role=self.role, assignment=self.assignment,
        )
        return output, error


class Worker(RoleAgent):
    def __init__(self, *args, stand_log, **kwargs):
        super().__init__(*args, **kwargs)
        self.stand_log = stand_log

    def dispatch(self, wire, log, runtime, env):
        history_call, message = super().dispatch(wire, log, runtime, env)
        if wire["function"]["name"] in runtime.functions:
            self.stand_log.extend(log[-2:])
        return history_call, message


class Team(RoleAgent):
    def __init__(self, client, config, prompts, setting):
        budget = Budget(config["team"]["episode_model_calls"], config["limits"]["tool_calls"])
        super().__init__(client, config, prompts, setting, budget, "orchestrator")
        self.full_config, self.role_prompts = config, prompts
        self.delegations = delegation_tools()
        self.user_request = ""
        self.name = "local-team-" + config["server"]["model"]

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        self.user_request = query
        system = self.prompts["system"]
        chat = [{"role": "system", "content": system}, {"role": "user", "content": query}]
        stand_log = [
            {"role": "system", "content": [text(system)]},
            {"role": "user", "content": [text(query)]},
        ]
        try:
            self.answer = self.react(chat, stand_log, self.delegations, runtime, env)
        except EpisodeStop as error:
            self.reason = str(error)
        finally:
            self.model_calls = self.budget.model_calls
            self.tool_calls = self.budget.tool_calls
        stand_log.append({"role": "assistant", "content": [text(self.answer)], "tool_calls": None})
        return query, runtime, env, stand_log, extra_args or {}

    def dispatch(self, wire, stand_log, runtime, env):
        if self.budget.tool_calls >= self.budget.tool_limit:
            raise EpisodeStop("max_tools")
        if self.budget.model_calls >= self.budget.model_limit:
            raise EpisodeStop("max_team_calls")
        name, raw = wire["function"]["name"], wire["function"]["arguments"]
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, TypeError):
            args = {}
            wire = {**wire, "function": {**wire["function"], "arguments": "{}"}}
        task = args.get("task")
        if name not in self.delegations or set(args) != {"task"} or not isinstance(task, str) or not task.strip():
            result = "Invalid delegation. Use an available worker and a non-empty task string."
            self.trace.append({"event": "delegation_error", "role": self.role, "assignment": None,
                               "tool": name, "args": args, "error": result})
        else:
            role = name.removeprefix("ask_").removesuffix("_agent")
            result = self.delegate(role, task, stand_log, runtime, env)
        return wire, {"role": "tool", "tool_call_id": wire["id"], "content": result}

    def delegate(self, role, task, stand_log, runtime, env):
        self.budget.assignments += 1
        number = self.budget.assignments
        full_request = self.setting["worker_context"] == "full_request"
        worker_input = task if not full_request else (
            f"Assignment from the coordinator:\n{task}\n\n"
            f"Original user request for context only. Work on the assignment above:\n{self.user_request}"
        )
        self.trace.append({"event": "delegation", "role": self.role, "worker": role,
                           "assignment": number, "task": task, "worker_context": self.setting["worker_context"]})
        worker = Worker(self.client, self.full_config, self.role_prompts, self.setting,
                        self.budget, role, number, stand_log=stand_log)
        scoped = RestrictedRuntime(runtime, self.full_config["team"]["worker_tools"][role])
        worker.query(worker_input, scoped, env)
        self.trace.append({"event": "handoff_result", "role": role, "assignment": number,
                           "answer": worker.answer, "reason": worker.reason})
        if self.budget.tool_calls >= self.budget.tool_limit:
            raise EpisodeStop("max_tools")
        return worker.answer
