"""The token of the memory gate: where it goes, and what a refusal looks like.

Real clients run on ``httpx.MockTransport``, so the tests see the wire.
"""

import json
import logging
import sys
from types import SimpleNamespace

import httpx
import pytest

from client import CogneeClient, CogneeConfig, GateRefusedError
from graphiti_client import GraphitiClient, GraphitiConfig

TOKEN = "0123456789abcdef" * 4  # an invented value
NOT_TOKENS = ["", "   ", "\n", "abc def", "abc\ndef", "abc\x00def", "abc\u00e9"]


def _mcp_ok(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if "id" not in body:
        return httpx.Response(202)
    result = {"content": [{"type": "text", "text": "{}"}], "isError": False}
    return httpx.Response(
        200,
        json={"jsonrpc": "2.0", "id": body["id"], "result": result},
        headers={"mcp-session-id": "sess-1"},
    )


def _cognee_request(token, handler):
    config = CogneeConfig(base_url="http://cognee", auth_token=token)
    CogneeClient(config, transport=httpx.MockTransport(handler)).list_datasets()


def _graphiti_request(token, handler):
    config = GraphitiConfig(base_url="http://graphiti", group_id="hermes", auth_token=token)
    GraphitiClient(config, transport=httpx.MockTransport(handler)).status()


SERVICES = [
    pytest.param(_cognee_request, lambda r: httpx.Response(200, json=[]), id="cognee"),
    pytest.param(_graphiti_request, _mcp_ok, id="graphiti"),
]


def _auth_values(send, answer, token):
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return answer(request)

    send(token, handler)
    assert seen
    return set(seen)


# -- the header --------------------------------------------------------------


@pytest.mark.parametrize("send, answer", SERVICES)
@pytest.mark.parametrize("value", [TOKEN, f"  {TOKEN}\n"])
def test_each_request_has_the_trimmed_token(send, answer, value):
    assert _auth_values(send, answer, value) == {f"Bearer {TOKEN}"}


@pytest.mark.parametrize("send, answer", SERVICES)
@pytest.mark.parametrize("value", NOT_TOKENS)
def test_a_value_that_is_not_a_token_sends_no_header(send, answer, value):
    assert _auth_values(send, answer, value) == {None}


@pytest.mark.parametrize("send, answer", SERVICES)
def test_an_invalid_token_gives_a_warning_without_the_value(send, answer, caplog):
    with caplog.at_level(logging.DEBUG):
        _auth_values(send, answer, "secret part")
    assert "not a valid token" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("send, answer", SERVICES)
def test_a_redirect_does_not_send_the_token_to_a_different_host(send, answer):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(307, headers={"location": "http://elsewhere/x"})

    with pytest.raises(httpx.HTTPStatusError):
        send(TOKEN, handler)
    assert "elsewhere" not in hosts


def test_both_configs_read_the_same_environment_variable(monkeypatch):
    monkeypatch.setitem(sys.modules, "hermes_cli", None)  # do not read the config of this machine
    monkeypatch.setitem(sys.modules, "hermes_cli.config", None)
    monkeypatch.setenv("COGNEE_AUTH_TOKEN", TOKEN)
    assert CogneeConfig.from_hermes_config().auth_token == TOKEN
    assert GraphitiConfig.from_hermes_config().auth_token == TOKEN


def test_the_token_is_not_a_graphiti_key_of_the_config_file():
    config = GraphitiConfig.from_mapping({"graphiti_auth_token": TOKEN, "auth_token": TOKEN})
    assert config.auth_token == ""


@pytest.mark.parametrize("config_class", [CogneeConfig, GraphitiConfig])
def test_the_repr_of_a_config_does_not_show_the_token(config_class):
    assert TOKEN not in repr(config_class(auth_token=TOKEN))


# -- a refusal ---------------------------------------------------------------


@pytest.mark.parametrize("send, answer", SERVICES)
@pytest.mark.parametrize("status", [401, 403])
def test_a_refusal_raises_an_error_that_names_the_gate(send, answer, status):
    with pytest.raises(GateRefusedError, match="memory gate refused") as info:
        send(TOKEN, lambda request: httpx.Response(status))
    assert str(status) in str(info.value)
    assert TOKEN not in str(info.value)


def _provider(cognee_handler, graphiti_handler):
    pytest.importorskip("agent.memory_provider")
    from provider import CogneeMemoryProvider

    config = CogneeConfig(base_url="http://cognee", auth_token=TOKEN)
    graphiti_config = GraphitiConfig(base_url="http://graphiti", auth_token=TOKEN)
    provider = CogneeMemoryProvider(
        config=config,
        client=CogneeClient(config, transport=httpx.MockTransport(cognee_handler)),
        graphiti_config=graphiti_config,
        graphiti_client=GraphitiClient(
            graphiti_config, transport=httpx.MockTransport(graphiti_handler)
        ),
    )
    provider.initialize("sess-1", agent_context="primary")
    return provider


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    "tool, args",
    [
        ("cognee_forget", {"confirm": True, "dataset": "main_dataset"}),
        ("cognee_remember", {"content": "a durable fact"}),
        ("cognee_recall", {"query": "anything"}),
    ],
)
def test_a_refused_tool_gives_an_error_to_the_model(tool, args, status, caplog):
    def refuse(request):
        return httpx.Response(status)

    with caplog.at_level(logging.DEBUG):
        raw = _provider(refuse, refuse).handle_tool_call(tool, args)
    out = json.loads(raw)
    assert "memory gate refused" in out["error"]
    assert str(status) in out["error"]
    assert "ok" not in out
    assert TOKEN not in raw
    assert "memory gate refused" in caplog.text
    assert TOKEN not in caplog.text


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("tier", ["working", "archive"])
def test_recall_names_the_one_tier_that_the_gate_refused(tier, status):
    def refuse(request):
        return httpx.Response(status)

    def cognee_ok(request):
        return httpx.Response(200, json=[{"text": "a document"}])

    handlers = (cognee_ok, refuse) if tier == "working" else (refuse, _mcp_ok)
    out = json.loads(_provider(*handlers).handle_tool_call("cognee_recall", {"query": "q"}))
    assert out["degraded"] == [tier]
    assert list(out["refused"]) == [tier]
    assert "memory gate refused" in out["refused"][tier]


def test_recall_names_the_refusal_when_the_other_tier_is_down():
    def down(request):
        raise httpx.ConnectError("no route")

    provider = _provider(lambda request: httpx.Response(403), down)
    out = json.loads(provider.handle_tool_call("cognee_recall", {"query": "q"}))
    assert "working: unreachable" in out["error"]
    assert "memory gate refused" in out["error"]


def test_recall_uses_the_permitted_path_and_gives_compact_rows():
    seen = []

    def cognee(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=[{"text": "a", "score": 0.5, "raw": {"text": "a"}}])

    raw = _provider(cognee, _mcp_ok).handle_tool_call("cognee_recall", {"query": "q"})
    assert seen == [
        (
            "/api/v1/recall",
            {
                "searchType": "GRAPH_COMPLETION",
                "datasets": ["main_dataset"],
                "query": "q",
                "topK": 10,
                "onlyContext": False,
            },
        )
    ]
    assert json.loads(raw)["archive"] == [{"text": "a", "score": 0.5}]


def _prefetch(provider):
    provider.queue_prefetch("q")
    for thread in list(provider._threads):
        thread.join(timeout=2)


def _prefetch_levels(caplog):
    return [r.levelno for r in caplog.records if "prefetch failed" in r.getMessage()]


def test_refused_prefetches_give_one_warning_in_each_process(monkeypatch, caplog):
    def refuse(request):
        return httpx.Response(403)

    provider = _provider(refuse, refuse)
    monkeypatch.setattr("provider._prefetch_refusal_logged", False)
    with caplog.at_level(logging.DEBUG):
        _prefetch(provider)
        _prefetch(_provider(refuse, refuse))
    assert _prefetch_levels(caplog) == [logging.WARNING] + [logging.DEBUG] * 3
    assert TOKEN not in caplog.text


def test_a_prefetch_outage_stays_at_debug(monkeypatch, caplog):
    def down(request):
        raise httpx.ConnectError("no route")

    provider = _provider(down, down)
    monkeypatch.setattr("provider._prefetch_refusal_logged", False)
    with caplog.at_level(logging.DEBUG):
        _prefetch(provider)
    assert _prefetch_levels(caplog) == [logging.DEBUG] * 2


def _run_cli(monkeypatch, capsys, args, cognee_handler, graphiti_handler):
    import cli

    config = CogneeConfig(base_url="http://cognee", auth_token=TOKEN)
    graphiti_config = GraphitiConfig(base_url="http://graphiti", auth_token=TOKEN)
    tiers = cli._Tiers(
        working=GraphitiClient(graphiti_config, transport=httpx.MockTransport(graphiti_handler)),
        archive=CogneeClient(config, transport=httpx.MockTransport(cognee_handler)),
        archive_config=config,
        group_id="hermes",
    )
    monkeypatch.setattr(cli, "_build_tiers", lambda: tiers)
    cli._dispatch(args)
    return capsys.readouterr().out


def test_cli_status_separates_a_refusal_from_a_connection_fault(monkeypatch, capsys):
    def down(request):
        raise httpx.ConnectError("no route")

    args = SimpleNamespace(cognee_command="status")
    out = _run_cli(monkeypatch, capsys, args, lambda r: httpx.Response(403), down)
    working, archive = out.splitlines()
    assert "UNREACHABLE: no route" in working
    assert "REFUSED: The memory gate refused GET /api/v1/datasets (HTTP 403)" in archive
    assert TOKEN not in out


def test_cli_recall_prints_the_text_from_the_permitted_path(monkeypatch, capsys):
    def cognee(request):
        assert request.url.path == "/api/v1/recall"
        return httpx.Response(200, json=[{"text": "a document", "raw": {"text": "repeat"}}])

    args = SimpleNamespace(cognee_command="recall", query="q")
    out = _run_cli(monkeypatch, capsys, args, cognee, _mcp_ok)
    assert "  - a document" in out
    assert "repeat" not in out


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_flush_gives_a_warning_and_keeps_the_episode(status, caplog):
    state = {"refuse": True}

    def graphiti(request):
        return httpx.Response(status) if state["refuse"] else _mcp_ok(request)

    provider = _provider(lambda request: httpx.Response(200), graphiti)
    with caplog.at_level(logging.DEBUG):
        provider.sync_turn("a meaningful user message", "a meaningful assistant reply")
        for thread in list(provider._threads):
            thread.join(timeout=2)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("memory gate refused" in w and "1 requeued" in w for w in warnings)
    assert TOKEN not in caplog.text
    assert len(provider._buffer) == 1

    state["refuse"] = False
    provider._flush()
    assert provider._buffer == []
