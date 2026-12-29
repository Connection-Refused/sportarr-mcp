"""Offline unit tests for sportarr-mcp using httpx.MockTransport and FastMCP Client."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastmcp import Client
from fastmcp.exceptions import ToolError

import sportarr_mcp


class Recorder:
    """Captures outgoing HTTP requests and replays configurable responses."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.method: str | None = None
        self.url: httpx.URL | None = None
        self.headers: httpx.Headers | None = None
        self.params: httpx.QueryParams | None = None
        self.json_body: Any = None
        self.response: httpx.Response = httpx.Response(200, json={"ok": True})
        self.exc: Exception | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        self.method = request.method
        self.url = request.url
        self.headers = request.headers
        self.params = request.url.params
        self.json_body = json.loads(request.content) if request.content else None
        if self.exc is not None:
            raise self.exc
        return self.response


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest_asyncio.fixture
async def server(recorder: Recorder, monkeypatch: pytest.MonkeyPatch):
    transport = httpx.MockTransport(recorder.handler)
    cfg = sportarr_mcp.ServerConfig(
        base_url="http://sportarr.example.com:1867",
        api_key="super-secret-api-key-12345",
        timeout=15.0,
        allow_write=True,
        allow_destructive=True,
    )
    client = sportarr_mcp.build_client(
        cfg.base_url,
        cfg.api_key,
        timeout=cfg.timeout,
        transport=transport,
    )
    monkeypatch.setattr(sportarr_mcp, "_config", cfg)
    monkeypatch.setattr(sportarr_mcp, "_client", client)
    yield sportarr_mcp.mcp
    await client.aclose()


_OP_GROUP = {op: group for group, ops in sportarr_mcp._GROUPS.items() for op in ops}


async def call_op(server_instance: Any, op_name: str, **kwargs: Any):
    async with Client(server_instance) as client:
        return await client.call_tool(
            _OP_GROUP[op_name],
            {"operation": op_name, "arguments": kwargs},
        )


def _sample_args_for_spec(spec: sportarr_mcp.EndpointSpec) -> dict[str, Any]:
    args: dict[str, Any] = {}
    for pp in spec.path_params:
        args[pp.name] = "test-item" if pp.kind == "str" else 42
    for qp in spec.query_params:
        if not qp.omit_empty and qp.default in ("", None):
            args[qp.name] = "sample-value"
    if spec.body_kind == "dict":
        args["body"] = {"sample": True}
    elif spec.body_kind == "list":
        args["body"] = [1, 2]
    return args


def _expected_path_for_spec(spec: sportarr_mcp.EndpointSpec) -> str:
    path = spec.path
    for pp in spec.path_params:
        replacement = "test-item" if pp.kind == "str" else "42"
        path = path.replace("{" + pp.wire + "}", replacement)
    return path


# ---------------------------------------------------------------------------
# Configuration validation tests
# ---------------------------------------------------------------------------


def test_load_config_valid_and_normalizes_trailing_slash():
    cfg = sportarr_mcp.load_config_from_env(
        {
            "SPORTARR_URL": "  http://localhost:1867///  ",
            "SPORTARR_API_KEY": "  my-key  ",
            "SPORTARR_TIMEOUT": "45.5",
            "SPORTARR_ALLOW_WRITE": "false",
            "SPORTARR_ALLOW_DESTRUCTIVE": "0",
        }
    )
    assert cfg.base_url == "http://localhost:1867"
    assert cfg.api_key == "my-key"
    assert cfg.timeout == 45.5
    assert cfg.allow_write is False
    assert cfg.allow_destructive is False


def test_load_config_defaults():
    cfg = sportarr_mcp.load_config_from_env({"SPORTARR_URL": "https://sportarr.local/sub"})
    assert cfg.base_url == "https://sportarr.local/sub"
    assert cfg.api_key is None
    assert cfg.timeout == 30.0
    assert cfg.allow_write is True
    assert cfg.allow_destructive is True


@pytest.mark.parametrize(
    "bad_env,match",
    [
        ({}, "SPORTARR_URL environment variable is required"),
        ({"SPORTARR_URL": "   "}, "SPORTARR_URL environment variable is required"),
        ({"SPORTARR_URL": "ftp://localhost:1867"}, "http:// or https://"),
        ({"SPORTARR_URL": "localhost:1867"}, "http:// or https://"),
        ({"SPORTARR_URL": "http://localhost:1867?foo=1"}, "query parameters or fragments"),
        ({"SPORTARR_URL": "http://user:pass@localhost:1867"}, "embed credentials"),
        ({"SPORTARR_URL": "http://localhost:1867", "SPORTARR_TIMEOUT": "0"}, "positive"),
        ({"SPORTARR_URL": "http://localhost:1867", "SPORTARR_TIMEOUT": "-5"}, "positive"),
        ({"SPORTARR_URL": "http://localhost:1867", "SPORTARR_TIMEOUT": "abc"}, "positive"),
        ({"SPORTARR_URL": "http://localhost:1867", "SPORTARR_TIMEOUT": "nan"}, "finite"),
        ({"SPORTARR_URL": "http://localhost:1867", "SPORTARR_ALLOW_WRITE": "maybe"}, "boolean"),
        (
            {"SPORTARR_URL": "http://localhost:1867", "SPORTARR_ALLOW_DESTRUCTIVE": "nope"},
            "boolean",
        ),
    ],
)
def test_load_config_rejects_invalid_values(bad_env: dict[str, str], match: str):
    with pytest.raises(ValueError, match=match):
        sportarr_mcp.load_config_from_env(bad_env)


def test_main_exits_nonzero_without_sportarr_url(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv("SPORTARR_URL", raising=False)
    with pytest.raises(SystemExit) as exc_info:
        sportarr_mcp.main()
    assert exc_info.value.code == 1
    assert "SPORTARR_URL" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Registry integrity & MCP tool registration tests
# ---------------------------------------------------------------------------


def test_registry_names_unique_and_fully_grouped():
    registry_names = [s.name for s in sportarr_mcp._TOOL_REGISTRY]
    assert len(registry_names) == len(set(registry_names))

    grouped_names = [n for names in sportarr_mcp._GROUPS.values() for n in names]
    assert len(grouped_names) == len(set(grouped_names))
    assert sorted(grouped_names) == sorted(registry_names)


async def test_registered_mcp_tools_match_groups_plus_escape_hatch(server):
    async with Client(server) as client:
        tools = await client.list_tools()
    tool_by_name = {t.name: t for t in tools}
    expected = set(sportarr_mcp._GROUPS) | {"sportarr_api_request"}
    assert set(tool_by_name) == expected

    # Calendar is all-GET and must carry readOnlyHint / read_only_hint=True; mixed groups must not.
    cal_ann = tool_by_name["sportarr_calendar"].annotations
    assert cal_ann is not None
    read_only = (
        cal_ann.read_only_hint
        if hasattr(cal_ann, "read_only_hint")
        else cal_ann.readOnlyHint
    )
    assert read_only is True
    assert tool_by_name["sportarr_leagues"].annotations is None

    # Escape hatch can issue DELETE / destructive POSTs and declares destructive annotation.
    req_ann = tool_by_name["sportarr_api_request"].annotations
    assert req_ann is not None
    req_read_only = (
        req_ann.read_only_hint
        if hasattr(req_ann, "read_only_hint")
        else req_ann.readOnlyHint
    )
    req_destructive = (
        req_ann.destructive_hint
        if hasattr(req_ann, "destructive_hint")
        else req_ann.destructiveHint
    )
    assert req_read_only is False
    assert req_destructive is True


async def test_unknown_operation_rejected_by_literal_schema(server):
    with pytest.raises(ToolError, match="validation error"):
        async with Client(server) as client:
            await client.call_tool("sportarr_leagues", {"operation": "not_a_real_op"})


@pytest.mark.parametrize(
    "spec",
    sportarr_mcp._TOOL_REGISTRY,
    ids=[s.name for s in sportarr_mcp._TOOL_REGISTRY],
)
async def test_every_registered_endpoint_maps_method_and_path(
    server, recorder: Recorder, spec: sportarr_mcp.EndpointSpec
):
    await call_op(server, spec.name, **_sample_args_for_spec(spec))
    assert recorder.method == spec.method
    assert recorder.url is not None
    assert recorder.url.path == _expected_path_for_spec(spec)


# ---------------------------------------------------------------------------
# Header injection, subpath proxy support, and response normalization
# ---------------------------------------------------------------------------


async def test_x_api_key_header_injected(server, recorder: Recorder):
    await call_op(server, "sportarr_get_system_status")
    assert recorder.headers is not None
    assert recorder.headers["x-api-key"] == "super-secret-api-key-12345"


async def test_missing_api_key_omits_header(recorder: Recorder, monkeypatch: pytest.MonkeyPatch):
    transport = httpx.MockTransport(recorder.handler)
    cfg = sportarr_mcp.ServerConfig(base_url="http://sportarr.example.com", api_key=None)
    client = sportarr_mcp.build_client(cfg.base_url, None, transport=transport)
    monkeypatch.setattr(sportarr_mcp, "_config", cfg)
    monkeypatch.setattr(sportarr_mcp, "_client", client)
    try:
        await call_op(sportarr_mcp.mcp, "sportarr_list_tags")
        assert recorder.headers is not None
        assert "x-api-key" not in recorder.headers
    finally:
        await client.aclose()


async def test_subpath_reverse_proxy_base_url_preserved(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
):
    transport = httpx.MockTransport(recorder.handler)
    cfg = sportarr_mcp.ServerConfig(
        base_url="https://media.example.com/sportarr/",
        api_key="proxy-key",
    )
    client = sportarr_mcp.build_client(cfg.base_url, cfg.api_key, transport=transport)
    monkeypatch.setattr(sportarr_mcp, "_config", cfg)
    monkeypatch.setattr(sportarr_mcp, "_client", client)
    try:
        await call_op(sportarr_mcp.mcp, "sportarr_get_system_status")
        assert recorder.url is not None
        assert recorder.url.path == "/sportarr/api/system/status"
    finally:
        await client.aclose()


async def test_ping_primitive_json_string_wrapped_cleanly(server, recorder: Recorder):
    recorder.response = httpx.Response(200, json="pong")
    result = await call_op(server, "sportarr_ping")
    assert recorder.url is not None
    assert recorder.url.path == "/ping"
    assert result.data == {"result": "pong"}


async def test_empty_204_response_returns_empty_dict(server, recorder: Recorder):
    recorder.response = httpx.Response(204)
    result = await call_op(server, "sportarr_delete_tag", id=7)
    assert result.data == {}


async def test_lifespan_closes_internally_created_client(monkeypatch: pytest.MonkeyPatch):
    closed = {"flag": False}

    class DummyClient:
        async def aclose(self) -> None:
            closed["flag"] = True

    monkeypatch.setattr(
        sportarr_mcp,
        "_config",
        sportarr_mcp.ServerConfig(base_url="http://localhost:1867", api_key="k"),
    )
    monkeypatch.setattr(sportarr_mcp, "_client", None)
    monkeypatch.setattr(sportarr_mcp, "build_client", lambda *a, **kw: DummyClient())

    async with sportarr_mcp._lifespan(sportarr_mcp.mcp):
        assert sportarr_mcp._client is not None

    assert closed["flag"] is True
    assert sportarr_mcp._client is None


# ---------------------------------------------------------------------------
# Read tool query params & defaults
# ---------------------------------------------------------------------------


async def test_read_tool_query_param_mapping_and_omission(server, recorder: Recorder):
    await call_op(
        server,
        "sportarr_list_league_events",
        id=9,
        page=2,
        page_size=25,
        season="2026",
        show_all=True,
    )
    assert recorder.url is not None
    assert recorder.url.path == "/api/leagues/9/events"
    assert recorder.params is not None
    assert recorder.params["page"] == "2"
    assert recorder.params["pageSize"] == "25"
    assert recorder.params["season"] == "2026"
    assert recorder.params["showAll"] == "true"
    assert "includeMissing" not in recorder.params


async def test_required_sportarr_minimal_api_defaults_sent(server, recorder: Recorder):
    await call_op(server, "sportarr_list_wanted_missing")
    assert recorder.params is not None
    assert recorder.params["page"] == "1"
    assert recorder.params["pageSize"] == "20"

    await call_op(server, "sportarr_delete_league", id=5)
    assert recorder.params is not None
    assert recorder.params["deleteFiles"] == "false"

    await call_op(server, "sportarr_delete_queue_item", id=11)
    assert recorder.params is not None
    assert recorder.params["removalMethod"] == "ignoreDownload"
    assert recorder.params["blocklistAction"] == "none"


async def test_unknown_and_missing_arguments_rejected(server, recorder: Recorder):
    with pytest.raises(ToolError, match="Unknown argument"):
        await call_op(server, "sportarr_list_leagues", bogus="x")
    assert len(recorder.calls) == 0

    with pytest.raises(ToolError, match="Missing required path parameter"):
        await call_op(server, "sportarr_get_league")
    assert len(recorder.calls) == 0

    with pytest.raises(ToolError, match="is required"):
        await call_op(server, "sportarr_get_log_file_content")
    assert len(recorder.calls) == 0


async def test_openapi_spec_404_gives_helpful_message(server, recorder: Recorder):
    recorder.response = httpx.Response(404, text="Not Found")
    with pytest.raises(ToolError, match="Swagger UI is typically enabled only in Development"):
        await call_op(server, "sportarr_get_openapi_spec")


# ---------------------------------------------------------------------------
# Key redaction on HTTP and transport errors
# ---------------------------------------------------------------------------


async def test_api_key_redacted_in_http_error_messages(server, recorder: Recorder):
    secret = "super-secret-api-key-12345"
    recorder.response = httpx.Response(
        401,
        json={"error": f"Invalid key {secret} at /api/system/status?apikey=inline-leak-999"},
    )
    with pytest.raises(ToolError) as exc_info:
        await call_op(server, "sportarr_get_system_status")
    msg = str(exc_info.value)
    assert "401" in msg
    assert secret not in msg
    assert "inline-leak-999" not in msg
    assert "[REDACTED]" in msg


async def test_api_key_redacted_on_network_and_timeout_errors(server, recorder: Recorder):
    secret = "super-secret-api-key-12345"
    recorder.exc = httpx.ConnectError(f"Failed connecting with key={secret}&apikey=raw999")
    with pytest.raises(ToolError) as exc_info:
        await call_op(server, "sportarr_list_leagues")
    msg = str(exc_info.value)
    assert secret not in msg
    assert "raw999" not in msg
    assert "[REDACTED]" in msg

    recorder.exc = httpx.ReadTimeout(f"Timeout carrying {secret}")
    with pytest.raises(ToolError) as exc_info:
        await call_op(server, "sportarr_list_leagues")
    msg = str(exc_info.value)
    assert "timeout" in msg.lower()
    assert secret not in msg
    assert "[REDACTED]" in msg


# ---------------------------------------------------------------------------
# Write & destructive guardrails
# ---------------------------------------------------------------------------


async def test_write_and_destructive_blocked_when_allow_write_false(
    server, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        sportarr_mcp,
        "_config",
        sportarr_mcp.ServerConfig(
            base_url="http://sportarr.example.com:1867",
            api_key="super-secret-api-key-12345",
            allow_write=False,
            allow_destructive=True,
        ),
    )

    # Reads still succeed
    await call_op(server, "sportarr_list_leagues")
    assert len(recorder.calls) == 1

    # Writes are blocked before sending any HTTP request
    with pytest.raises(ToolError, match="SPORTARR_ALLOW_WRITE is false"):
        await call_op(server, "sportarr_create_tag", body={"label": "f1"})

    # Destructive ops are also blocked when allow_write is false
    with pytest.raises(ToolError, match="SPORTARR_ALLOW_WRITE is false"):
        await call_op(server, "sportarr_delete_tag", id=1)

    # Escape hatch enforces the same rule
    async with Client(server) as client:
        with pytest.raises(ToolError, match="SPORTARR_ALLOW_WRITE is false"):
            await client.call_tool(
                "sportarr_api_request",
                {"method": "POST", "path": "/api/dvr/schedule-upcoming"},
            )
        with pytest.raises(ToolError, match="SPORTARR_ALLOW_WRITE is false"):
            await client.call_tool(
                "sportarr_api_request",
                {"method": "DELETE", "path": "/api/dvr/recordings/1"},
            )

    assert len(recorder.calls) == 1


async def test_destructive_blocked_while_writes_allowed_when_allow_destructive_false(
    server, recorder: Recorder, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        sportarr_mcp,
        "_config",
        sportarr_mcp.ServerConfig(
            base_url="http://sportarr.example.com:1867",
            api_key="super-secret-api-key-12345",
            allow_write=True,
            allow_destructive=False,
        ),
    )

    # Non-destructive write succeeds
    await call_op(server, "sportarr_create_tag", body={"label": "motorsport"})
    assert recorder.method == "POST"
    assert recorder.json_body == {"label": "motorsport"}

    # Non-destructive scheduled task succeeds
    await call_op(server, "sportarr_trigger_scheduled_task", task_id="rss-sync")
    assert recorder.url is not None
    assert recorder.url.path == "/api/task/scheduled/rss-sync/trigger"

    # Destructive scheduled task (prunes files/logs) is blocked
    with pytest.raises(ToolError, match="SPORTARR_ALLOW_DESTRUCTIVE is false"):
        await call_op(server, "sportarr_trigger_scheduled_task", task_id="event-retention")

    # Destructive DELETE and destructive POST (clear blocklist / regenerate key) are blocked
    with pytest.raises(ToolError, match="SPORTARR_ALLOW_DESTRUCTIVE is false"):
        await call_op(server, "sportarr_delete_tag", id=1)
    with pytest.raises(ToolError, match="SPORTARR_ALLOW_DESTRUCTIVE is false"):
        await call_op(server, "sportarr_clear_blocklist")
    with pytest.raises(ToolError, match="SPORTARR_ALLOW_DESTRUCTIVE is false"):
        await call_op(server, "sportarr_regenerate_api_key")

    # Escape hatch allows non-destructive POSTs (including clearratelimits) but blocks DELETE
    # and destructive POST routes (registry matches, destructive tasks, and destructive patterns).
    async with Client(server) as client:
        await client.call_tool(
            "sportarr_api_request",
            {"method": "POST", "path": "/api/dvr/schedule-upcoming"},
        )
        await client.call_tool(
            "sportarr_api_request",
            {"method": "POST", "path": "/api/indexer/clearratelimits"},
        )
        calls_before_blocked = len(recorder.calls)
        destructive_requests = [
            ("DELETE", "/api/dvr/recordings/9"),
            ("POST", "/api/system/backup/restore/backup-2026.zip"),
            ("POST", "/api/system/backup/restore/backup-2026.zip/"),
            ("POST", "/api/settings/apikey/regenerate"),
            ("POST", "/api/settings/apikey/%72egenerate"),
            ("POST", "/api/blocklist/clear"),
            ("POST", "/api/blocklist/bulk/delete"),
            ("POST", "/api/indexer/bulk/delete"),
            ("POST", "/api/task/cleanup"),
            ("POST", "/api/task/scheduled/event-retention/trigger"),
            ("POST", "/api/task/scheduled/housekeeping/trigger"),
            ("POST", "/api/iptv/sources/bulk-delete"),
        ]
        for method, path in destructive_requests:
            with pytest.raises(ToolError, match="SPORTARR_ALLOW_DESTRUCTIVE is false"):
                await client.call_tool(
                    "sportarr_api_request",
                    {"method": method, "path": path},
                )
        assert len(recorder.calls) == calls_before_blocked


async def test_api_request_allows_destructive_post_routes_when_enabled(
    server, recorder: Recorder
):
    async with Client(server) as client:
        await client.call_tool(
            "sportarr_api_request",
            {"method": "POST", "path": "/api/system/backup/restore/backup-2026.zip", "body": {}},
        )
        assert recorder.method == "POST"
        assert recorder.url is not None
        assert recorder.url.path == "/api/system/backup/restore/backup-2026.zip"

        await client.call_tool(
            "sportarr_api_request",
            {"method": "POST", "path": "/api/settings/apikey/regenerate"},
        )
        assert recorder.method == "POST"
        assert recorder.url is not None
        assert recorder.url.path == "/api/settings/apikey/regenerate"


# ---------------------------------------------------------------------------
# Escape-hatch & path traversal / URL injection validation
# ---------------------------------------------------------------------------


async def test_api_request_helper_valid_calls(server, recorder: Recorder):
    async with Client(server) as client:
        await client.call_tool(
            "sportarr_api_request",
            {
                "method": "GET",
                "path": "/api/dvr/recordings",
                "params": {"status": "scheduled", "unused": None},
            },
        )
    assert recorder.method == "GET"
    assert recorder.url is not None
    assert recorder.url.path == "/api/dvr/recordings"
    assert recorder.params is not None
    assert recorder.params["status"] == "scheduled"
    assert "unused" not in recorder.params


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/",
        "/ping",
        "/etc/passwd",
        "api/system/status",
        "http://evil.example/api/system/status",
        "https://evil.example/api/system/status",
        "//evil.example/api/system/status",
        "/api/../etc/passwd",
        "/api/leagues/../../secret",
        "/api/leagues/%2e%2e/secret",
        "/api/leagues/%252e%252e/secret",
        "/api/leagues/%2f..%2fsecret",
        "/api/leagues/..\\secret",
        "/api/leagues//double-slash",
        "/api/leagues?foo=bar",
        "/api/leagues#frag",
        "/api/leagues@evil.example",
        "/api/leagues\r\nX-Injected: 1",
        "/api/leagues with spaces",
    ],
)
async def test_api_request_helper_rejects_unsafe_paths(
    server, recorder: Recorder, bad_path: str
):
    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool(
                "sportarr_api_request",
                {"method": "GET", "path": bad_path},
            )
    assert len(recorder.calls) == 0


async def test_api_request_rejects_get_with_body(server, recorder: Recorder):
    async with Client(server) as client:
        with pytest.raises(ToolError, match="GET requests must not include"):
            await client.call_tool(
                "sportarr_api_request",
                {"method": "GET", "path": "/api/dvr/stats", "body": {"a": 1}},
            )
    assert len(recorder.calls) == 0


@pytest.mark.parametrize("bad_segment", ["..", "../secret", "a/b", "a\\b", "%2e%2e", "  ", "foo\nbar"])
async def test_typed_string_path_param_rejects_traversal(
    server, recorder: Recorder, bad_segment: str
):
    with pytest.raises(ToolError):
        await call_op(server, "sportarr_search_leagues", query=bad_segment)
    assert len(recorder.calls) == 0


async def test_typed_int_path_param_rejects_bool_and_str(server, recorder: Recorder):
    with pytest.raises(ToolError, match="must be an integer"):
        await call_op(server, "sportarr_get_league", id=True)
    with pytest.raises(ToolError, match="must be an integer"):
        await call_op(server, "sportarr_get_league", id="123")
    assert len(recorder.calls) == 0
