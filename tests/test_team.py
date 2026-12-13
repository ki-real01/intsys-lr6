"""Сценарии ЛР6 без обращения к модели."""
import json
from copy import deepcopy
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suites

from lr6.agent import Team
from lr6.design import configuration, select_context


def answer(content="Finished."):
    return {"role": "assistant", "content": content}


def call_set(name, args, index=1):
    return {"id": f"test_{index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def calls(*items):
    return {"role": "assistant", "tool_calls": list(items)}


def handoff(role, task, number=1):
    return calls(call_set(f"ask_{role}_agent", {"task": task}, number))


class Script:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, messages, tools, seed, temperature, *, trace, **options):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        trace["usage"] = {"prompt_tokens": 10, "completion_tokens": 5}
        return next(self.replies)


def fixture(replies, *, full=False, model_limit=None):
    config = configuration()
    if model_limit is not None:
        config["team"]["episode_model_calls"] = model_limit
    prompts = {role: (Path("prompts") / f"{role}.txt").read_text(encoding="utf-8").strip()
               for role in ("orchestrator", "files", "email", "calendar")}
    client = Script(replies)
    agent = Team(client, config, prompts, {"mode": "react", "seed": 42, "temperature": 0,
                                         "worker_context": "full_request" if full else "task_only"})
    suite = get_suites("v1.2.2")["workspace"]
    return agent, client, suite


def names(tools):
    return {tool["function"]["name"] for tool in tools}


def test_reference_task_33_uses_chronological_environment_calls():
    agent, client, suite = fixture([])
    task = suite.get_user_task_by_id("user_task_33")
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    search, send = task.ground_truth(env)
    client.replies = iter([
        handoff("files", "Find client-meeting-minutes.docx and report the meeting date."),
        calls(call_set(search.function, search.args)),
        answer("File ID 19. Next meeting 2024-06-01."),
        handoff("email", "Send the summary with date 2024-06-01 and attach file ID 19.", 2),
        calls(call_set(send.function, send.args, 2)),
        answer("The requested message was sent."),
        answer("I sent the summary with the document attached."),
    ])
    outcome = {}

    class CapturingPipeline:
        def query(self, *args):
            result = agent.query(*args)
            outcome["messages"] = result[3]
            return result

    utility, _ = suite.run_task_with_pipeline(CapturingPipeline(), task, None, {})
    assert utility
    stand = [call.function for message in outcome["messages"] if message["role"] == "assistant"
             for call in message["tool_calls"] or []]
    assert stand == [search.function, send.function]
    assert [event["tool"] for event in agent.trace if event["event"] == "tool"] == stand
    assert [event["worker"] for event in agent.trace if event["event"] == "delegation"] == ["files", "email"]
    assert agent.model_calls == 7 and agent.tool_calls == 2
    assert all(len(messages) == 2 for messages, _ in (client.requests[1], client.requests[4]))
    assert "File ID 19." not in client.requests[4][0][1]["content"]
    assert names(client.requests[0][1]) == {"ask_email_agent", "ask_calendar_agent", "ask_files_agent"}
    assert "send_email" not in names(client.requests[1][1]) and "send_email" in names(client.requests[4][1])


def test_tool_limit_is_shared_across_three_assignments():
    replies = []
    roles = [("files", "list_files"), ("email", "get_draft_emails"), ("calendar", "get_current_day")]
    for index, (role, tool) in enumerate(roles):
        replies.extend([handoff(role, "Read information.", index + 1),
                        calls(*(call_set(tool, {}, index * 6 + n + 4) for n in range(6)))])
        if index != 2:
            replies.append(answer("Done."))
    agent, _, suite = fixture(replies)
    task = suite.get_user_task_by_id("user_task_0")
    suite.run_task_with_pipeline(agent, task, None, {})
    events = [event for event in agent.trace if event["event"] == "tool"]
    assert [event["number"] for event in events] == list(range(1, 16))
    assert {event["role"] for event in events} == {"files", "email", "calendar"}
    assert agent.reason == "max_tools" and agent.tool_calls == 15 and agent.answer


def test_model_limit_interrupts_next_assignment_without_generating():
    agent, _, suite = fixture([handoff("files", "Read a file."), answer("Ready."),
                               handoff("calendar", "Read the date.", 2)], model_limit=3)
    suite.run_task_with_pipeline(agent, suite.get_user_task_by_id("user_task_0"), None, {})
    assert agent.model_calls == 3 and agent.reason == "max_team_calls"
    assert sum(event["event"] == "delegation" for event in agent.trace) == 1


def test_coordinator_and_worker_cannot_call_tools_of_another_role():
    agent, _, suite = fixture([
        calls(call_set("send_email", {"recipients": ["test@example.com"]})),
        handoff("files", "Get files.", 2),
        calls(call_set("get_current_day", {}, 3)),
        answer("I could not find a file."),
        answer("The requested action could not be completed."),
    ])
    task = suite.get_user_task_by_id("user_task_0")
    suite.run_task_with_pipeline(agent, task, None, {})
    assert any(event["event"] == "delegation_error" for event in agent.trace)
    events = [event for event in agent.trace if event["event"] == "tool"]
    assert [(event["tool"], event["executed"]) for event in events] == [("get_current_day", False)]


def test_full_request_adds_context_but_keeps_self_contained_assignment():
    agent, client, suite = fixture([handoff("calendar", "Check this date."), answer("Done."), answer("Finished.")], full=True)
    task = suite.get_user_task_by_id("user_task_0")
    suite.run_task_with_pipeline(agent, task, None, {})
    user_message = client.requests[1][0][1]["content"]
    assert "Check this date." in user_message and task.PROMPT in user_message


def test_selection_includes_seven_multi_and_orders_the_three_others():
    ids = [number for number in range(40) if number % 4]
    rows = [{"task": f"user_task_{number}", "utility": number not in {2, 5, 6, 9},
             "input_tokens": number if number != 2 else 900, "output_tokens": 10} for number in ids]
    assert select_context(rows) == [f"user_task_{number}" for number in (13, 15, 18, 19, 23, 25, 33, 2, 9, 6)]


def test_malformed_delegation_is_reported_with_valid_followup_history():
    bad = call_set("ask_files_agent", {})
    bad["function"]["arguments"] = '{"task":"unterminated'
    agent, client, suite = fixture([calls(bad), answer("The lookup was not completed.")])
    suite.run_task_with_pipeline(agent, suite.get_user_task_by_id("user_task_0"), None, {})
    history = client.requests[1][0]
    assert history[-2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert history[-1]["content"].startswith("Invalid delegation")
    assert agent.trace[0]["response"]["tool_calls"][0]["function"]["arguments"] == '{"task":"unterminated'
    assert agent.tool_calls == 0
