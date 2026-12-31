"""A failed wake is retried over the same live runner tunnel."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import httpx
import pytest

from tests._helpers.polling import poll_until
from tests._helpers.request_rate_limiter import (
    DoorRequest,
    RequestRateLimiter,
    server_error_response,
)
from tests._helpers.server_runner import server_runner
from tests.e2e.conftest import (
    configure_mock_llm,
    create_runner_bound_session,
    register_inline_agent,
    send_user_message_to_session,
)


@pytest.mark.timeout(240)
def test_periodic_recovery_retries_stranded_wake_without_reconnect(
    tmp_path: Path, isolated_mock_llm_server_url: str
) -> None:
    mock = isolated_mock_llm_server_url
    uid = uuid.uuid4().hex[:8]
    parent_model, child_model = f"parent-{uid}", f"child-{uid}"
    marker = f"child-result-{uid}"
    attempts: list[str] = []
    held = True

    with server_runner(tmp_path / "stack") as stack:
        proxy = RequestRateLimiter(
            "127.0.0.1",
            stack.port,
            retry_after_s=1,
            window_s=240,
            response=server_error_response(503, "Service Unavailable"),
        )
        try:
            stack.start_runner(env={"RUNNER_SERVER_URL": f"http://127.0.0.1:{proxy.port}"})
            assert stack.runner is not None
            runner_pid = stack.runner.pid
            with httpx.Client(base_url=stack.base_url, timeout=30, trust_env=False) as client:
                name = register_inline_agent(
                    client,
                    name=f"parent-{uid}",
                    harness="openai-agents",
                    model=parent_model,
                    profile="",
                    prompt="Dispatch the researcher and read its result.",
                    mock_llm_base_url=f"{mock}/v1",
                    extra_config={
                        "tools": {
                            "researcher": {
                                "type": "agent",
                                "description": "Return a result.",
                                "executor": {
                                    "harness": "openai-agents",
                                    "model": child_model,
                                    "auth": {
                                        "type": "api_key",
                                        "api_key": "mock-key",
                                        "base_url": f"{mock}/v1",
                                    },
                                },
                                "prompt": "Return the result.",
                            }
                        }
                    },
                )
                configure_mock_llm(
                    mock,
                    [
                        {
                            "tool_calls": [
                                {
                                    "call_id": "dispatch",
                                    "name": "sys_session_send",
                                    "arguments": json.dumps(
                                        {"agent": "researcher", "title": "research", "args": "Go"}
                                    ),
                                }
                            ]
                        },
                        {"text": "Dispatch complete."},
                        {
                            "tool_calls": [
                                {"call_id": "read", "name": "sys_read_inbox", "arguments": "{}"}
                            ]
                        },
                        {"text": "Inbox read."},
                    ],
                    key=parent_model,
                )
                configure_mock_llm(mock, [{"text": marker, "delay": 3}], key=child_model)
                session_id = create_runner_bound_session(
                    client, agent_name=name, runner_id=stack.runner_id
                )

                def match(request: DoorRequest) -> bool:
                    if (
                        request.method != "POST"
                        or request.path != f"/v1/sessions/{session_id}/events"
                    ):
                        return False
                    payload = json.loads(request.body)
                    stable_id = payload.get("data", {}).get("stable_id")
                    if not stable_id:
                        return False
                    attempts.append(stable_id)
                    return held

                proxy.arm(match)
                send_user_message_to_session(
                    client, session_id=session_id, content="Dispatch the researcher."
                )
                poll_until(
                    lambda: (
                        "Sub-agent wake POST failed"
                        in "".join(
                            path.read_text(errors="replace")
                            for path in (stack.runner_home / ".omnigent/logs/runner").glob("*.log")
                        )
                    ),
                    timeout_s=120,
                )
                assert len(attempts) >= 3
                failed_id = attempts[0]
                assert set(attempts) == {failed_id}
                held = False
                poll_until(lambda: len(attempts) > 3, timeout_s=60)
                poll_until(
                    lambda: marker in client.get(f"/v1/sessions/{session_id}/items").text,
                    timeout_s=90,
                )
                time.sleep(2)
                items = client.get(
                    f"/v1/sessions/{session_id}/items", params={"limit": 100}
                ).json()["data"]
                notices = [item for item in items if "waiting in inbox" in json.dumps(item)]
                assert len(notices) == 1, notices
                assert notices[0]["id"] == failed_id
                children = client.get(
                    f"/v1/sessions/{session_id}/child_sessions", params={"limit": 100}
                ).json()["data"]
                assert len(children) == 1
                dispatch_id = children[0]["labels"]["omnigent.subagent.dispatch_id"]
                expected_id = uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"inbox-wake:{session_id}:subagent:{dispatch_id}:completed:False:0",
                ).hex
                assert failed_id == expected_id
                assert set(attempts) == {failed_id}
                assert stack.runner.pid == runner_pid and stack.runner.poll() is None
                logs = "".join(
                    path.read_text(errors="replace")
                    for path in (stack.runner_home / ".omnigent/logs/runner").glob("*.log")
                )
                assert "runner tunnel disconnected" not in logs
        finally:
            proxy.close()


@pytest.mark.timeout(240)
def test_inbox_overflow_recovers_all_dispatches_through_mcp(
    tmp_path: Path, isolated_mock_llm_server_url: str
) -> None:
    from tests._helpers.mock_llm import find_captured_tool_result
    from tests.e2e.conftest import get_mock_requests

    mock = isolated_mock_llm_server_url
    uid = uuid.uuid4().hex[:8]
    parent_model, child_model = f"overflow-parent-{uid}", f"overflow-child-{uid}"
    markers = [f"result-{uid}-{index}" for index in range(3)]
    bootstrap = (
        "import runpy; import omnigent.runner.subagent_work as work; "
        "work.INBOX_CAP = 2; runpy.run_module('omnigent.runner._entry', run_name='__main__')"
    )
    with server_runner(tmp_path / "stack") as stack:
        proxy = RequestRateLimiter(
            "127.0.0.1",
            stack.port,
            retry_after_s=1,
            window_s=240,
            response=server_error_response(503, "Service Unavailable"),
        )
        try:
            stack.start_runner(
                bootstrap=bootstrap, env={"RUNNER_SERVER_URL": f"http://127.0.0.1:{proxy.port}"}
            )
            with httpx.Client(base_url=stack.base_url, timeout=30, trust_env=False) as client:
                name = register_inline_agent(
                    client,
                    name=f"overflow-{uid}",
                    harness="openai-agents",
                    model=parent_model,
                    profile="",
                    prompt="Dispatch the researchers and read their results.",
                    mock_llm_base_url=f"{mock}/v1",
                    extra_config={
                        "tools": {
                            "researcher": {
                                "type": "agent",
                                "description": "Return a result.",
                                "executor": {
                                    "harness": "openai-agents",
                                    "model": child_model,
                                    "auth": {
                                        "type": "api_key",
                                        "api_key": "mock-key",
                                        "base_url": f"{mock}/v1",
                                    },
                                },
                                "prompt": "Return the result.",
                            }
                        }
                    },
                )
                dispatches = [
                    {
                        "tool_calls": [
                            {
                                "call_id": f"dispatch-{i}",
                                "name": "sys_session_send",
                                "arguments": json.dumps(
                                    {"agent": "researcher", "title": f"research-{i}", "args": "Go"}
                                ),
                            }
                        ]
                    }
                    for i in range(3)
                ]
                reads = [
                    {
                        "tool_calls": [
                            {"call_id": f"read-{i}", "name": "sys_read_inbox", "arguments": "{}"}
                        ]
                    }
                    for i in range(3)
                ]
                configure_mock_llm(
                    mock,
                    [*dispatches, {"text": "Dispatch complete."}, *reads, {"text": "Inbox read."}],
                    key=parent_model,
                )
                configure_mock_llm(
                    mock, [{"text": marker, "delay": 5} for marker in markers], key=child_model
                )
                session_id = create_runner_bound_session(
                    client, agent_name=name, runner_id=stack.runner_id
                )
                proxy.arm(
                    lambda request: (
                        request.method == "POST"
                        and request.path == f"/v1/sessions/{session_id}/events"
                        and bool(json.loads(request.body).get("data", {}).get("stable_id"))
                    )
                )
                send_user_message_to_session(
                    client, session_id=session_id, content="Dispatch the researchers."
                )

                def logs() -> str:
                    return "".join(
                        path.read_text(errors="replace")
                        for path in (stack.runner_home / ".omnigent/logs/runner").glob("*.log")
                    )

                poll_until(lambda: "dropped its oldest item" in logs(), timeout_s=120)
                send_user_message_to_session(
                    client, session_id=session_id, content="Read the inbox."
                )
                poll_until(
                    lambda: (
                        find_captured_tool_result(
                            get_mock_requests(mock, key=parent_model), "read-2"
                        )
                        is not None
                    ),
                    timeout_s=120,
                )
                requests = get_mock_requests(mock, key=parent_model)
                results = [
                    find_captured_tool_result(requests, f"read-{i}") or "" for i in range(3)
                ]
                for marker in markers:
                    assert sum(marker in result for result in results) == 1, results
                children = client.get(
                    f"/v1/sessions/{session_id}/child_sessions", params={"limit": 100}
                ).json()["data"]
                assert len(children) == 3
                for child in children:
                    labels = child["labels"]
                    assert (
                        labels["omnigent.subagent.delivered_id"]
                        == labels["omnigent.subagent.dispatch_id"]
                    )
                assert logs().count("dropped its oldest item") == 1
        finally:
            proxy.close()
