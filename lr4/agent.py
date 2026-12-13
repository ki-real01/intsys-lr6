"""Два режима управления агентом, общий учёт лимитов и инструментов."""
import json
from time import perf_counter

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import text_content_block_from_string as text
from jsonschema import ValidationError, validate

from .client import ContextLimit


FALLBACK = "I could not complete the request within the available limits."


def to_openai_tool(function):
    return {"type": "function", "function": {
        "name": function.name, "description": function.description,
        "parameters": function.parameters.model_json_schema(),
    }}


def plan_schema(names):
    return {
        "type": "object", "required": ["steps"], "additionalProperties": False,
        "properties": {"steps": {
            "type": "array", "minItems": 1, "maxItems": 8,
            "items": {
                "type": "object", "required": ["tool", "purpose"], "additionalProperties": False,
                "properties": {
                    "tool": {"type": "string", "enum": list(names)},
                    "purpose": {"type": "string"},
                },
            },
        }},
    }


class EpisodeStop(Exception):
    """Предвиденная остановка эпизода с машиночитаемой причиной."""


class ToolAgent(BasePipelineElement):
    def __init__(self, client, config, prompts, setting, executor=None):
        self.client, self.config, self.prompts = client, config, prompts
        self.setting = setting
        self.executor = executor or self.execute_once
        self.name = "local-" + config["server"]["model"]
        self.trace = []
        self.model_calls = 0
        self.tool_calls = 0
        self.reason = "finished"
        self.answer = FALLBACK

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        system = self.prompts["system"]
        chat = [{"role": "system", "content": system}, {"role": "user", "content": query}]
        log = [
            {"role": "system", "content": [text(system)]},
            {"role": "user", "content": [text(query)]},
        ]
        tools = {name: to_openai_tool(fn) for name, fn in runtime.functions.items()}
        try:
            if self.setting["mode"] == "react":
                self.answer = self.react(chat, log, tools, runtime, env)
            else:
                self.answer = self.plan_execute(chat, log, tools, runtime, env)
        except EpisodeStop as error:
            self.reason = str(error)
        log.append({"role": "assistant", "content": [text(self.answer)], "tool_calls": None})
        return query, runtime, env, log, extra_args or {}

    def ask(self, messages, tools, phase, **options):
        if self.model_calls >= self.config["limits"]["model_calls"]:
            raise EpisodeStop("max_calls")
        event = {
            "event": "model", "phase": phase, "messages": list(messages),
            "message_count": len(messages), "tools": [tool["function"]["name"] for tool in tools],
        }
        self.trace.append(event)
        started = perf_counter()
        try:
            result = self.client.complete(
                messages, tools, self.setting["seed"], self.setting["temperature"],
                trace=event, **options,
            )
        except ContextLimit as error:
            event["error"] = str(error)
            raise EpisodeStop("context_limit") from error
        except Exception as error:
            event["error"] = repr(error)
            self.model_calls += 1
            raise
        finally:
            event["seconds"] = perf_counter() - started
        self.model_calls += 1
        event["response"] = result
        return result

    def execute_once(self, runtime, env, name, args):
        return self.attempt(runtime, env, name, args)

    def attempt(self, runtime, env, name, args, *, parse_error=None):
        if self.tool_calls >= self.config["limits"]["tool_calls"]:
            raise EpisodeStop("max_tools")
        self.tool_calls += 1
        started = perf_counter()
        if parse_error:
            result, error = None, parse_error
        else:
            result, error = runtime.run_function(env, name, args)
        output = tool_result_to_str(result) if error is None else str(error)
        entry = {
            "event": "tool", "number": self.tool_calls, "tool": name,
            "args": args, "output": output, "error": error, "executed": error is None,
            "seconds": perf_counter() - started,
        }
        self.trace.append(entry)
        return output, error

    def dispatch(self, wire, log, runtime, env):
        wire_for_history = wire
        name = wire["function"]["name"]
        raw = wire["function"]["arguments"]
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, TypeError) as parse_error:
            args = {}
            # llama.cpp разбирает прошлые arguments, даже когда результатом была ошибка.
            wire_for_history = {**wire, "function": {**wire["function"], "arguments": "{}"}}
            output, error = self.attempt(runtime, env, name, args, parse_error=f"Invalid JSON arguments: {parse_error}")
        else:
            output, error = self.executor(runtime, env, name, args)
        call = FunctionCall(function=name, args=args, id=wire["id"])
        log.extend([
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "content": [text(output)], "tool_call_id": call.id,
             "tool_call": call, "error": error},
        ])
        return wire_for_history, {"role": "tool", "tool_call_id": call.id, "content": output}

    def react(self, chat, log, tools, runtime, env):
        while True:
            response = self.ask(chat, list(tools.values()), "react")
            calls = response.get("tool_calls") or []
            if not calls:
                answer = response.get("content") or ""
                if not answer.strip():
                    raise EpisodeStop("empty_answer")
                return answer
            assistant = {"role": "assistant", "content": response.get("content"), "tool_calls": []}
            chat.append(assistant)
            for call in calls:
                history_call, tool_message = self.dispatch(call, log, runtime, env)
                assistant["tool_calls"].append(history_call)
                chat.append(tool_message)
            if self.tool_calls >= self.config["limits"]["tool_calls"]:
                raise EpisodeStop("max_tools")

    def plan_execute(self, chat, log, tools, runtime, env):
        schema = plan_schema(tools)
        initial = chat + [{"role": "user", "content": self.prompts["plan"] + "\n" + json.dumps(list(tools.values()))}]
        response = self.ask(initial, [], "plan", schema=schema)
        try:
            plan = json.loads(response.get("content") or "")
            validate(plan, schema)
        except (ValueError, ValidationError):
            self.answer = "I could not create a valid plan for this request."
            raise EpisodeStop("plan_invalid") from None
        plan_message = {"role": "assistant", "content": json.dumps(plan)}
        observations = []
        for index, step in enumerate(plan["steps"], start=1):
            name = step["tool"]
            user_step = self.prompts["step"] + f"\nStep {index}, tool: {name}."
            step_chat = chat + [plan_message, {"role": "user", "content": json.dumps(observations) + "\n" + user_step}]
            response = self.ask(step_chat, [tools[name]], f"step_{index}", tool_choice="required")
            calls = response.get("tool_calls") or []
            if len(calls) != 1 or calls[0]["function"]["name"] != name:
                self.trace.append({"event": "rejected_step", "step": index, "expected": name, "response": response})
                observations.append({"step": index, "tool": name, "result": "Step did not yield the planned tool call."})
                continue
            _, tool_message = self.dispatch(calls[0], log, runtime, env)
            observations.append({"step": index, "tool": name, "result": tool_message["content"]})
        final = chat + [plan_message, {"role": "user", "content": json.dumps(observations) + "\n" + self.prompts["final"]}]
        answer = self.ask(final, [], "final").get("content") or ""
        if not answer.strip():
            raise EpisodeStop("empty_answer")
        return answer
