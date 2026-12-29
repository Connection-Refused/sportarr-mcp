"""MCP server exposing Sportarr's REST API (v4.x ASP.NET Core backend) as tools.

Endpoints are verified against Sportarr/Sportarr v4.1.18 (ASP.NET Core Minimal
APIs under `/api/...` plus `GET /ping`). Following the portmanteau convention
used across similar `*arr` MCP servers, operations are grouped into 14
resource-scoped MCP tools plus a validated `sportarr_api_request` escape hatch
for custom or version-dependent `/api/...` routes (such as DVR, IPTV, EPG, or
TRaSH Guides endpoints).

Auth uses the `X-Api-Key` header (configured via `SPORTARR_API_KEY`).
Read/write/destructive operations are documented per operation and can be
restricted at runtime with `SPORTARR_ALLOW_WRITE` and
`SPORTARR_ALLOW_DESTRUCTIVE`.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote, unquote, urlsplit

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool
from mcp.types import ToolAnnotations

def _tool_annotations(
    *, read_only: bool, destructive: bool | None = None
) -> ToolAnnotations:
    """Build ToolAnnotations compatible with both MCP SDK v1 (camelCase) and v2 (snake_case)."""
    if "read_only_hint" in ToolAnnotations.model_fields:
        kwargs: dict[str, Any] = {"read_only_hint": read_only}
        if destructive is not None:
            kwargs["destructive_hint"] = destructive
        return ToolAnnotations(**kwargs)
    kwargs = {"readOnlyHint": read_only}
    if destructive is not None:
        kwargs["destructiveHint"] = destructive
    return ToolAnnotations(**kwargs)


READONLY = _tool_annotations(read_only=True)
WRITE = _tool_annotations(read_only=False, destructive=False)
DESTRUCTIVE = _tool_annotations(read_only=False, destructive=True)

# Concrete return schema so FastMCP always builds structured content cleanly.
JSONObj = dict[str, Any]
JSONVal = JSONObj | list[Any]

RiskLevel = Literal["read", "write", "destructive"]
HTTPMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]

DEFAULT_TIMEOUT_SECONDS = 30.0

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}
_APIKEY_QUERY_RE = re.compile(r"(?i)([?&]apikey=)[^&\s\"']+")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ServerConfig:
    """Validated runtime configuration for the Sportarr client and guards."""

    base_url: str
    api_key: str | None = None
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    allow_write: bool = True
    allow_destructive: bool = True


@dataclass(frozen=True)
class PathParam:
    """Path template parameter specification."""

    name: str
    wire: str
    kind: Literal["int", "str"] = "int"


@dataclass(frozen=True)
class QueryParam:
    """Query string parameter specification."""

    name: str
    wire: str
    kind: Literal["int", "str", "bool", "list"] = "str"
    default: Any = None
    omit_empty: bool = True


@dataclass(frozen=True)
class EndpointSpec:
    """Declarative metadata for a single verified Sportarr API operation."""

    name: str
    method: HTTPMethod
    path: str
    doc: str
    risk: RiskLevel
    path_params: tuple[PathParam, ...] = ()
    query_params: tuple[QueryParam, ...] = ()
    body_kind: Literal["none", "dict", "list"] = "none"


def normalize_base_url(raw_url: str) -> str:
    """Validate and normalize SPORTARR_URL (strip whitespace and trailing slashes)."""
    url = raw_url.strip().rstrip("/")
    if not url:
        raise ValueError("SPORTARR_URL must not be empty.")
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            "SPORTARR_URL must be a valid http:// or https:// URL "
            "(e.g. http://localhost:1867)."
        )
    if parsed.query or parsed.fragment:
        raise ValueError("SPORTARR_URL must not contain query parameters or fragments.")
    if parsed.username or parsed.password:
        raise ValueError("SPORTARR_URL must not embed credentials; use SPORTARR_API_KEY.")
    return url


def parse_timeout(raw_timeout: str | None) -> float:
    """Parse SPORTARR_TIMEOUT into a positive float (default 30.0s)."""
    if raw_timeout is None or not raw_timeout.strip():
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw_timeout.strip())
    except ValueError as exc:
        raise ValueError("SPORTARR_TIMEOUT must be a positive number of seconds.") from exc
    if value <= 0 or value != value or value == float("inf"):
        raise ValueError("SPORTARR_TIMEOUT must be a finite positive number of seconds.")
    return value


def parse_bool_env(name: str, raw_value: str | None, default: bool = True) -> bool:
    """Parse a boolean environment variable with strict error reporting."""
    if raw_value is None or not raw_value.strip():
        return default
    normalized = raw_value.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    raise ValueError(
        f"{name} must be a boolean value (true/false, 1/0, yes/no, on/off)."
    )


def load_config_from_env(environ: Mapping[str, str] | None = None) -> ServerConfig:
    """Load and validate Sportarr configuration from environment variables."""
    env = os.environ if environ is None else environ
    raw_url = env.get("SPORTARR_URL")
    if not raw_url or not raw_url.strip():
        raise ValueError(
            "SPORTARR_URL environment variable is required "
            "(e.g. http://localhost:1867)."
        )
    base_url = normalize_base_url(raw_url)
    raw_key = env.get("SPORTARR_API_KEY")
    api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    timeout = parse_timeout(env.get("SPORTARR_TIMEOUT"))
    allow_write = parse_bool_env(
        "SPORTARR_ALLOW_WRITE", env.get("SPORTARR_ALLOW_WRITE"), default=True
    )
    allow_destructive = parse_bool_env(
        "SPORTARR_ALLOW_DESTRUCTIVE",
        env.get("SPORTARR_ALLOW_DESTRUCTIVE"),
        default=True,
    )
    return ServerConfig(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        allow_write=allow_write,
        allow_destructive=allow_destructive,
    )


def build_client(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create an async httpx client pinned to the normalized Sportarr base URL.

    A single trailing slash is kept on `base_url` and requests drop their single
    leading slash so both root deployments (`http://localhost:1867`) and
    subpath reverse proxies (`https://host.example/sportarr`) resolve cleanly.
    """
    normalized = normalize_base_url(base_url)
    cleaned_key = api_key.strip() if api_key and api_key.strip() else None
    headers = {"X-Api-Key": cleaned_key} if cleaned_key else {}
    return httpx.AsyncClient(
        base_url=f"{normalized}/",
        headers=headers,
        timeout=httpx.Timeout(timeout),
        transport=transport,
    )


_config: ServerConfig | None = None
_client: httpx.AsyncClient | None = None


def configure_runtime(
    config: ServerConfig,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Set runtime configuration and optional externally managed HTTP client."""
    global _config, _client
    _config = config
    _client = client


def _get_active_api_key() -> str | None:
    if _config and _config.api_key:
        return _config.api_key
    if _client is not None:
        key = _client.headers.get("X-Api-Key")
        if key:
            return key
    return None


def _redact_secret(text: str, secret: str | None = None) -> str:
    """Scrub API keys (raw, URL-encoded, or query-param form) from any string."""
    redacted = _APIKEY_QUERY_RE.sub(r"\1[REDACTED]", text)
    key = secret if secret is not None else _get_active_api_key()
    if key:
        redacted = redacted.replace(key, "[REDACTED]")
        encoded = quote(key, safe="")
        if encoded and encoded != key:
            redacted = redacted.replace(encoded, "[REDACTED]")
    return redacted


def _enforce_risk_guard(risk: RiskLevel, action_label: str) -> None:
    """Enforce SPORTARR_ALLOW_WRITE and SPORTARR_ALLOW_DESTRUCTIVE guards."""
    cfg = _config
    allow_write = True if cfg is None else cfg.allow_write
    allow_destructive = True if cfg is None else cfg.allow_destructive

    if risk == "write" and not allow_write:
        raise ToolError(
            f"Operation {action_label!r} is disabled: SPORTARR_ALLOW_WRITE is false."
        )
    if risk == "destructive":
        if not allow_write:
            raise ToolError(
                f"Operation {action_label!r} is disabled: SPORTARR_ALLOW_WRITE is false."
            )
        if not allow_destructive:
            raise ToolError(
                f"Operation {action_label!r} is disabled: SPORTARR_ALLOW_DESTRUCTIVE is false."
            )


def validate_api_path(path: str) -> str:
    """Validate that a dynamic request helper path is a safe relative `/api/...` path.

    Prevents SSRF / host injection, scheme smuggling, embedded query/fragments,
    control characters, backslashes, and raw or percent-encoded path traversal.
    """
    if not isinstance(path, str) or not path:
        raise ToolError("Path must be a non-empty relative path starting with '/api/'.")
    if _CONTROL_CHAR_RE.search(path) or any(ch.isspace() for ch in path):
        raise ToolError("Path must not contain whitespace or control characters.")
    if not path.startswith("/api/"):
        raise ToolError(
            "Path must be a relative path starting with '/api/' (e.g. '/api/system/status')."
        )
    if path.startswith("//") or "://" in path or "@" in path or "\\" in path:
        raise ToolError("Path must be a relative '/api/...' path without host or scheme.")
    if "?" in path or "#" in path:
        raise ToolError("Pass query parameters via `params`, not embedded in `path`.")

    # Inspect raw, single-decoded, and double-decoded forms to block encoded traversal.
    candidates = [path]
    once = unquote(path)
    twice = unquote(once)
    candidates.extend([once, twice])

    for candidate in candidates:
        if _CONTROL_CHAR_RE.search(candidate) or "\\" in candidate or "//" in candidate:
            raise ToolError(f"Unsafe path rejected: {path!r}")
        if "://" in candidate or "?" in candidate or "#" in candidate:
            raise ToolError(f"Unsafe path rejected: {path!r}")
        if not candidate.startswith("/api/"):
            raise ToolError(f"Unsafe path rejected: {path!r}")
        segments = candidate.split("/")
        if any(seg in {".", ".."} for seg in segments):
            raise ToolError(f"Path traversal is not allowed: {path!r}")

    return path


def _encode_path_segment(name: str, value: Any, kind: Literal["int", "str"]) -> str:
    """Validate and URL-encode a single path parameter segment."""
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolError(f"Parameter {name!r} must be an integer.")
        return str(value)

    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"Parameter {name!r} must be a non-empty string.")
    if _CONTROL_CHAR_RE.search(value):
        raise ToolError(f"Parameter {name!r} contains invalid control characters.")
    decoded = unquote(unquote(value))
    for candidate in (value, decoded):
        if (
            candidate in {".", ".."}
            or "/" in candidate
            or "\\" in candidate
            or ".." in candidate
        ):
            raise ToolError(f"Parameter {name!r} contains unsafe path characters.")
    return quote(value, safe="")


def _extract_error_message(response: httpx.Response) -> str:
    """Extract a concise, redacted error message from a Sportarr HTTP error response."""
    raw_msg = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        for key in ("message", "error", "detail", "title"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                raw_msg = val.strip()
                break
        if not raw_msg:
            raw_msg = response.text.strip()
    elif isinstance(payload, str) and payload.strip():
        raw_msg = payload.strip()
    else:
        raw_msg = response.text.strip()

    if not raw_msg:
        raw_msg = response.reason_phrase or "Request failed"
    return _redact_secret(raw_msg)


def _normalize_response_payload(response: httpx.Response) -> JSONVal:
    """Normalize HTTP 2xx responses into a FastMCP-compatible JSONObj or list."""
    if not response.content or not response.text.strip():
        return {}
    try:
        data = response.json()
    except ValueError:
        return {"text": response.text}
    if isinstance(data, (dict, list)):
        return data
    return {"result": data}


async def _req(
    method: HTTPMethod,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: JSONVal | None = None,
) -> JSONVal:
    """Execute a request against Sportarr with sanitized error handling."""
    if _client is None:
        raise ToolError("Sportarr HTTP client is not initialized.")
    request_path = path[1:] if path.startswith("/") else path
    try:
        response = await _client.request(
            method,
            request_path,
            params=params or None,
            json=json_body,
        )
    except httpx.TimeoutException as exc:
        raise ToolError(
            f"Sportarr API timeout on {method} {path}: {_redact_secret(str(exc))}"
        ) from None
    except httpx.HTTPError as exc:
        raise ToolError(
            f"Sportarr API request failed on {method} {path}: {_redact_secret(str(exc))}"
        ) from None

    if response.status_code >= 400:
        msg = _extract_error_message(response)
        raise ToolError(f"Sportarr API {response.status_code}: {msg}")

    return _normalize_response_payload(response)


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncIterator[None]:
    """Manage httpx.AsyncClient creation and teardown for MCP server sessions."""
    global _client, _config
    created_client = False
    if _client is None:
        if _config is None:
            _config = load_config_from_env()
        _client = build_client(
            _config.base_url,
            _config.api_key,
            timeout=_config.timeout,
        )
        created_client = True
    try:
        yield
    finally:
        if created_client and _client is not None:
            client = _client
            _client = None
            await client.aclose()


mcp = FastMCP("sportarr-mcp", lifespan=_lifespan)


# ---------------------------------------------------------------------------
# Verified Sportarr v4.x endpoint registry (Sportarr/Sportarr v4.1.18)
# ---------------------------------------------------------------------------
# Note on version-dependent endpoints:
# - All core `/api/...` routes below are verified against Sportarr v4.1.18
#   ASP.NET Core Minimal APIs (`src/Program.cs`, `src/Endpoints/*.cs`).
# - `sportarr_get_openapi_spec` hits `/swagger/v1/swagger.json`, which is only
#   exposed when Swagger is enabled on the target instance (typically dev mode).
# - Additional domain routes (DVR `/api/dvr/...`, IPTV `/api/iptv/...`,
#   EPG `/api/epg/...`, TRaSH Guides `/api/trash/...`, or newer v4.x routes)
#   are reachable via the validated `sportarr_api_request` escape-hatch tool.

_TOOL_REGISTRY: tuple[EndpointSpec, ...] = (
    # --- System, Health, Stats, Backups, Updates, Logs ----------------------
    EndpointSpec(
        name="sportarr_ping",
        method="GET",
        path="/ping",
        risk="read",
        doc="Ping Sportarr (`GET /ping`) to verify reachability.",
    ),
    EndpointSpec(
        name="sportarr_get_system_status",
        method="GET",
        path="/api/system/status",
        risk="read",
        doc="Get Sportarr system status, version, branch, database, and runtime info.",
    ),
    EndpointSpec(
        name="sportarr_get_stats",
        method="GET",
        path="/api/stats",
        risk="read",
        doc="Get overall Sportarr dashboard statistics (leagues, events, wanted, files).",
    ),
    EndpointSpec(
        name="sportarr_get_library_stats",
        method="GET",
        path="/api/stats/library",
        risk="read",
        doc="Get per-league library storage and file statistics.",
    ),
    EndpointSpec(
        name="sportarr_get_system_health",
        method="GET",
        path="/api/system/health",
        risk="read",
        query_params=(QueryParam("recheck", "recheck", "bool", None),),
        doc="List system health check issues. Set `recheck=true` to force re-evaluation.",
    ),
    EndpointSpec(
        name="sportarr_dismiss_health_check",
        method="POST",
        path="/api/system/health/dismiss",
        risk="write",
        body_kind="dict",
        doc="Dismiss a health check warning (`body`: `{\"type\": \"...\"}`). WRITE: modifies Sportarr state.",
    ),
    EndpointSpec(
        name="sportarr_get_orphaned_events",
        method="GET",
        path="/api/system/health/orphaned-events",
        risk="read",
        query_params=(QueryParam("missing", "missing", "bool", None),),
        doc="List events with orphaned/missing file records (`missing=true` for missing files).",
    ),
    EndpointSpec(
        name="sportarr_fix_orphaned_events",
        method="POST",
        path="/api/system/health/orphaned-events/fix",
        risk="write",
        doc="Repair orphaned event file flags in the database. WRITE: modifies Sportarr state.",
    ),
    EndpointSpec(
        name="sportarr_list_system_backups",
        method="GET",
        path="/api/system/backup",
        risk="read",
        doc="List available Sportarr database/config backups.",
    ),
    EndpointSpec(
        name="sportarr_create_system_backup",
        method="POST",
        path="/api/system/backup",
        risk="write",
        query_params=(QueryParam("note", "note", "str", ""),),
        doc="Create a new Sportarr backup with an optional `note`. WRITE: writes backup to disk.",
    ),
    EndpointSpec(
        name="sportarr_preview_system_backup",
        method="GET",
        path="/api/system/backup/preview/{backup_name}",
        risk="read",
        path_params=(PathParam("backup_name", "backup_name", "str"),),
        doc="Read the manifest/preview of a named backup archive.",
    ),
    EndpointSpec(
        name="sportarr_delete_system_backup",
        method="DELETE",
        path="/api/system/backup/{backup_name}",
        risk="destructive",
        path_params=(PathParam("backup_name", "backup_name", "str"),),
        doc="Delete a named backup archive. DESTRUCTIVE: permanently deletes backup file.",
    ),
    EndpointSpec(
        name="sportarr_restore_system_backup",
        method="POST",
        path="/api/system/backup/restore/{backup_name}",
        risk="destructive",
        path_params=(PathParam("backup_name", "backup_name", "str"),),
        body_kind="dict",
        doc="Restore Sportarr from a named backup. DESTRUCTIVE: replaces active database/config.",
    ),
    EndpointSpec(
        name="sportarr_list_updates",
        method="GET",
        path="/api/system/updates",
        risk="read",
        doc="List Sportarr release history and available updates.",
    ),
    EndpointSpec(
        name="sportarr_get_update_status",
        method="GET",
        path="/api/update/status",
        risk="read",
        query_params=(QueryParam("refresh", "refresh", "bool", None),),
        doc="Check current Sportarr updater status (`refresh=true` forces a remote check).",
    ),
    EndpointSpec(
        name="sportarr_list_log_files",
        method="GET",
        path="/api/log/file",
        risk="read",
        doc="List available Sportarr log files.",
    ),
    EndpointSpec(
        name="sportarr_get_log_file_content",
        method="GET",
        path="/api/log/file/content",
        risk="read",
        query_params=(QueryParam("filename", "filename", "str", "", omit_empty=False),),
        doc="Read the contents of a specific Sportarr log file (`filename` query param).",
    ),
    EndpointSpec(
        name="sportarr_get_openapi_spec",
        method="GET",
        path="/swagger/v1/swagger.json",
        risk="read",
        doc=(
            "Discover live OpenAPI/Swagger JSON from `/swagger/v1/swagger.json` "
            "(version/environment-dependent: only available when Swagger is enabled on the instance)."
        ),
    ),
    # --- Leagues ------------------------------------------------------------
    EndpointSpec(
        name="sportarr_list_leagues",
        method="GET",
        path="/api/leagues",
        risk="read",
        query_params=(QueryParam("sport", "sport", "str", ""),),
        doc="List tracked leagues, optionally filtered by `sport`.",
    ),
    EndpointSpec(
        name="sportarr_get_league",
        method="GET",
        path="/api/leagues/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single league by numeric `id`.",
    ),
    EndpointSpec(
        name="sportarr_search_leagues",
        method="GET",
        path="/api/leagues/search/{query}",
        risk="read",
        path_params=(PathParam("query", "query", "str"),),
        doc="Search Sportarr's upstream metadata catalog for leagues matching `query`.",
    ),
    EndpointSpec(
        name="sportarr_list_all_catalog_leagues",
        method="GET",
        path="/api/leagues/all",
        risk="read",
        doc="List all available leagues from Sportarr's upstream catalog.",
    ),
    EndpointSpec(
        name="sportarr_add_league",
        method="POST",
        path="/api/leagues",
        risk="write",
        body_kind="dict",
        doc="Add a league to Sportarr (`body` JSON payload). WRITE: modifies your Sportarr library.",
    ),
    EndpointSpec(
        name="sportarr_update_league",
        method="PUT",
        path="/api/leagues/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a league's settings/monitoring by `id`. WRITE: modifies your Sportarr library.",
    ),
    EndpointSpec(
        name="sportarr_delete_league",
        method="DELETE",
        path="/api/leagues/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("delete_files", "deleteFiles", "bool", False, omit_empty=False),),
        doc="Delete a league by `id` (`delete_files=false` by default). DESTRUCTIVE: deletes league data.",
    ),
    EndpointSpec(
        name="sportarr_list_league_seasons",
        method="GET",
        path="/api/leagues/{id}/seasons",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("show_all", "showAll", "bool", None),),
        doc="List seasons for a league (`show_all=true` includes unmonitored/filtered seasons).",
    ),
    EndpointSpec(
        name="sportarr_list_league_events",
        method="GET",
        path="/api/leagues/{id}/events",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(
            QueryParam("page", "page", "int", None),
            QueryParam("page_size", "pageSize", "int", None),
            QueryParam("show_all", "showAll", "bool", None),
            QueryParam("season", "season", "str", ""),
            QueryParam("include_missing", "includeMissing", "bool", None),
        ),
        doc="List events in a league with optional pagination and `season`/`show_all` filters.",
    ),
    EndpointSpec(
        name="sportarr_list_league_files",
        method="GET",
        path="/api/leagues/{id}/files",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="List all tracked media files for a league.",
    ),
    EndpointSpec(
        name="sportarr_list_league_download_history",
        method="GET",
        path="/api/leagues/{id}/download-history",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("include_superseded", "includeSuperseded", "bool", None),),
        doc="List download history for a league.",
    ),
    EndpointSpec(
        name="sportarr_list_league_teams",
        method="GET",
        path="/api/leagues/{id}/teams",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="List teams associated with a tracked league.",
    ),
    EndpointSpec(
        name="sportarr_update_league_teams",
        method="PUT",
        path="/api/leagues/{id}/teams",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update monitored teams for a league. WRITE: modifies league team monitoring.",
    ),
    EndpointSpec(
        name="sportarr_scan_league",
        method="POST",
        path="/api/leagues/{id}/scan",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Scan a league's disk folder for files. WRITE: updates file tracking.",
    ),
    EndpointSpec(
        name="sportarr_refresh_league_events",
        method="POST",
        path="/api/leagues/{id}/refresh-events",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Refresh/sync events for a league from metadata upstream (5-minute cooldown). WRITE: updates events.",
    ),
    EndpointSpec(
        name="sportarr_preview_league_rename",
        method="GET",
        path="/api/leagues/{id}/rename-preview",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Preview file renames for a league without modifying files.",
    ),
    EndpointSpec(
        name="sportarr_rename_league_files",
        method="POST",
        path="/api/leagues/{id}/rename",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Execute file renaming for a league. WRITE: renames files on disk.",
    ),
    EndpointSpec(
        name="sportarr_move_league",
        method="PUT",
        path="/api/leagues/{id}/move",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Move a league to another root folder. WRITE: moves files on disk.",
    ),
    # --- Events & Event Files -----------------------------------------------
    EndpointSpec(
        name="sportarr_list_events",
        method="GET",
        path="/api/events",
        risk="read",
        doc="List all events in Sportarr.",
    ),
    EndpointSpec(
        name="sportarr_search_events",
        method="GET",
        path="/api/events/search",
        risk="read",
        query_params=(
            QueryParam("q", "q", "str", ""),
            QueryParam("limit", "limit", "int", None),
            QueryParam("exclude_event_id", "excludeEventId", "int", None),
        ),
        doc="Lightweight search across local events by title or league name.",
    ),
    EndpointSpec(
        name="sportarr_get_event",
        method="GET",
        path="/api/events/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("include_missing", "includeMissing", "bool", None),),
        doc="Fetch a single event by `id`.",
    ),
    EndpointSpec(
        name="sportarr_create_event",
        method="POST",
        path="/api/events",
        risk="write",
        body_kind="dict",
        doc="Create a new event. WRITE: adds an event to Sportarr.",
    ),
    EndpointSpec(
        name="sportarr_update_event",
        method="PUT",
        path="/api/events/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update an event (e.g. monitored flag, metadata). WRITE: modifies event state.",
    ),
    EndpointSpec(
        name="sportarr_delete_event",
        method="DELETE",
        path="/api/events/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete an event by `id`. DESTRUCTIVE: removes event from database.",
    ),
    EndpointSpec(
        name="sportarr_list_event_files",
        method="GET",
        path="/api/events/{id}/files",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="List media files linked to an event.",
    ),
    EndpointSpec(
        name="sportarr_delete_event_file",
        method="DELETE",
        path="/api/events/{event_id}/files/{file_id}",
        risk="destructive",
        path_params=(
            PathParam("event_id", "event_id", "int"),
            PathParam("file_id", "file_id", "int"),
        ),
        query_params=(QueryParam("blocklist_action", "blocklistAction", "str", ""),),
        doc="Delete a single event file by `event_id` and `file_id`. DESTRUCTIVE: deletes media file.",
    ),
    EndpointSpec(
        name="sportarr_delete_all_event_files",
        method="DELETE",
        path="/api/events/{id}/files",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("blocklist_action", "blocklistAction", "str", ""),),
        doc="Delete all media files for an event. DESTRUCTIVE: deletes media files.",
    ),
    EndpointSpec(
        name="sportarr_reassign_event_file",
        method="POST",
        path="/api/events/{event_id}/files/{file_id}/reassign",
        risk="write",
        path_params=(
            PathParam("event_id", "event_id", "int"),
            PathParam("file_id", "file_id", "int"),
        ),
        body_kind="dict",
        doc="Reassign an event file to another event or part. WRITE: modifies file linkage.",
    ),
    EndpointSpec(
        name="sportarr_edit_event_file",
        method="PUT",
        path="/api/event-files/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Edit quality/part metadata on an event file by `id`. WRITE: modifies file metadata.",
    ),
    EndpointSpec(
        name="sportarr_get_known_qualities",
        method="GET",
        path="/api/event-files/known-qualities",
        risk="read",
        query_params=(
            QueryParam("league_id", "leagueId", "int", None),
            QueryParam("event_id", "eventId", "int", None),
        ),
        doc="List canonical quality names known to Sportarr.",
    ),
    EndpointSpec(
        name="sportarr_get_event_parts",
        method="GET",
        path="/api/event/{event_id}/parts",
        risk="read",
        path_params=(PathParam("event_id", "event_id", "int"),),
        doc="Get multi-part segment definitions for an event.",
    ),
    EndpointSpec(
        name="sportarr_update_event_parts",
        method="PUT",
        path="/api/events/{id}/parts",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update monitored parts for an event. WRITE: modifies event part monitoring.",
    ),
    EndpointSpec(
        name="sportarr_toggle_league_season",
        method="PUT",
        path="/api/leagues/{league_id}/seasons/{season}/toggle",
        risk="write",
        path_params=(
            PathParam("league_id", "league_id", "int"),
            PathParam("season", "season", "str"),
        ),
        body_kind="dict",
        doc="Toggle monitoring for all events in a league season. WRITE: modifies event monitoring.",
    ),
    EndpointSpec(
        name="sportarr_get_tv_schedule",
        method="GET",
        path="/api/events/tv-schedule",
        risk="read",
        query_params=(
            QueryParam("date", "date", "str", ""),
            QueryParam("sport", "sport", "str", ""),
        ),
        doc="Fetch broadcast TV schedule for events (`date` YYYY-MM-DD, optional `sport`).",
    ),
    EndpointSpec(
        name="sportarr_get_livescore",
        method="GET",
        path="/api/events/livescore",
        risk="read",
        query_params=(QueryParam("sport", "sport", "str", "", omit_empty=False),),
        doc="Fetch live scores for a given `sport`.",
    ),
    EndpointSpec(
        name="sportarr_get_event_search_history",
        method="GET",
        path="/api/events/{id}/search-history",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Get recent indexer search history for an event.",
    ),
    # --- Search & Releases --------------------------------------------------
    EndpointSpec(
        name="sportarr_search_event_releases",
        method="POST",
        path="/api/event/{event_id}/search",
        risk="write",
        path_params=(PathParam("event_id", "event_id", "int"),),
        body_kind="dict",
        doc="Run an interactive/manual indexer search for an event. WRITE: queries indexers.",
    ),
    EndpointSpec(
        name="sportarr_search_event_pack",
        method="POST",
        path="/api/event/{event_id}/search-pack",
        risk="write",
        path_params=(PathParam("event_id", "event_id", "int"),),
        body_kind="dict",
        doc="Run a pack release search for an event. WRITE: queries indexers.",
    ),
    EndpointSpec(
        name="sportarr_search_releases",
        method="POST",
        path="/api/release/search",
        risk="write",
        body_kind="dict",
        doc="Search all enabled indexers with a `ReleaseSearchRequest` body. WRITE: queries indexers.",
    ),
    EndpointSpec(
        name="sportarr_grab_release",
        method="POST",
        path="/api/release/grab",
        risk="write",
        body_kind="dict",
        doc="Send a release to a download client (`body` release payload). WRITE: starts a download.",
    ),
    EndpointSpec(
        name="sportarr_auto_search_event",
        method="POST",
        path="/api/event/{event_id}/automatic-search",
        risk="write",
        path_params=(PathParam("event_id", "event_id", "int"),),
        query_params=(QueryParam("quality_profile_id", "qualityProfileId", "int", None),),
        body_kind="dict",
        doc="Trigger automatic search & grab for an event. WRITE: searches indexers and may grab releases.",
    ),
    EndpointSpec(
        name="sportarr_auto_search_league",
        method="POST",
        path="/api/league/{league_id}/automatic-search",
        risk="write",
        path_params=(PathParam("league_id", "league_id", "int"),),
        doc="Trigger automatic search for monitored events in a league. WRITE: searches and may grab releases.",
    ),
    EndpointSpec(
        name="sportarr_auto_search_season",
        method="POST",
        path="/api/leagues/{league_id}/seasons/{season}/automatic-search",
        risk="write",
        path_params=(
            PathParam("league_id", "league_id", "int"),
            PathParam("season", "season", "str"),
        ),
        doc="Trigger automatic search for a league season. WRITE: searches and may grab releases.",
    ),
    EndpointSpec(
        name="sportarr_auto_search_all",
        method="POST",
        path="/api/automatic-search/all",
        risk="write",
        doc="Trigger automatic search across all monitored events. WRITE: searches and may grab releases.",
    ),
    EndpointSpec(
        name="sportarr_get_search_queue",
        method="GET",
        path="/api/search/queue",
        risk="read",
        doc="Get the current search queue status.",
    ),
    EndpointSpec(
        name="sportarr_get_active_search",
        method="GET",
        path="/api/search/active",
        risk="read",
        doc="Get the currently active indexer search status.",
    ),
    EndpointSpec(
        name="sportarr_enqueue_search",
        method="POST",
        path="/api/search/queue",
        risk="write",
        body_kind="dict",
        doc="Queue an event search (`body` JSON payload). WRITE: enqueues a search.",
    ),
    EndpointSpec(
        name="sportarr_get_search_queue_item",
        method="GET",
        path="/api/search/queue/{queue_id}",
        risk="read",
        path_params=(PathParam("queue_id", "queue_id", "str"),),
        doc="Get status of a single search queue item by `queue_id`.",
    ),
    EndpointSpec(
        name="sportarr_cancel_search_queue_item",
        method="DELETE",
        path="/api/search/queue/{queue_id}",
        risk="destructive",
        path_params=(PathParam("queue_id", "queue_id", "str"),),
        doc="Cancel a queued search by `queue_id`. DESTRUCTIVE: removes queued search.",
    ),
    EndpointSpec(
        name="sportarr_clear_search_queue",
        method="DELETE",
        path="/api/search/queue",
        risk="destructive",
        doc="Clear all pending searches from the search queue. DESTRUCTIVE: cancels all queued searches.",
    ),
    # --- Calendar (read-only group) -----------------------------------------
    EndpointSpec(
        name="sportarr_list_calendar",
        method="GET",
        path="/api/calendar",
        risk="read",
        query_params=(
            QueryParam("start", "start", "str", ""),
            QueryParam("end", "end", "str", ""),
            QueryParam("unmonitored", "unmonitored", "bool", None),
        ),
        doc="List sports events in a date range (`start`, `end` ISO-8601 dates, `unmonitored`).",
    ),
    # --- Queue & Pending Imports --------------------------------------------
    EndpointSpec(
        name="sportarr_list_queue",
        method="GET",
        path="/api/queue",
        risk="read",
        doc="List active download queue items.",
    ),
    EndpointSpec(
        name="sportarr_get_activity_counts",
        method="GET",
        path="/api/activity/counts",
        risk="read",
        doc="Get badge counts for active queue items and pending imports.",
    ),
    EndpointSpec(
        name="sportarr_get_queue_item",
        method="GET",
        path="/api/queue/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single download queue item by `id`.",
    ),
    EndpointSpec(
        name="sportarr_delete_queue_item",
        method="DELETE",
        path="/api/queue/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(
            QueryParam(
                "removal_method",
                "removalMethod",
                "str",
                "ignoreDownload",
                omit_empty=False,
            ),
            QueryParam(
                "blocklist_action",
                "blocklistAction",
                "str",
                "none",
                omit_empty=False,
            ),
        ),
        doc=(
            "Remove a queue item (`removal_method`: removeFromClient|changeCategory|ignoreDownload; "
            "`blocklist_action`: blocklistAndSearch|blocklistOnly|none). DESTRUCTIVE: removes download/queue entry."
        ),
    ),
    EndpointSpec(
        name="sportarr_pause_queue_item",
        method="POST",
        path="/api/queue/{id}/pause",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Pause a download queue item. WRITE: modifies download client state.",
    ),
    EndpointSpec(
        name="sportarr_resume_queue_item",
        method="POST",
        path="/api/queue/{id}/resume",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Resume a paused download queue item. WRITE: modifies download client state.",
    ),
    EndpointSpec(
        name="sportarr_import_queue_item",
        method="POST",
        path="/api/queue/{id}/import",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Manually trigger import of a completed queue item. WRITE: imports files into library.",
    ),
    EndpointSpec(
        name="sportarr_retry_queue_item",
        method="POST",
        path="/api/queue/{id}/retry",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Retry a failed queue item. WRITE: retries download/import.",
    ),
    EndpointSpec(
        name="sportarr_list_ignored_queue",
        method="GET",
        path="/api/queue/ignored",
        risk="read",
        doc="List ignored downloads held out of the active queue.",
    ),
    EndpointSpec(
        name="sportarr_clear_ignored_queue",
        method="POST",
        path="/api/queue/ignored/clear",
        risk="write",
        doc="Resume/clear all ignored downloads. WRITE: modifies queue state.",
    ),
    EndpointSpec(
        name="sportarr_resume_ignored_queue_item",
        method="POST",
        path="/api/queue/ignored/{id}/resume",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Resume a single ignored download by `id`. WRITE: modifies queue state.",
    ),
    EndpointSpec(
        name="sportarr_list_pending_imports",
        method="GET",
        path="/api/pending-imports",
        risk="read",
        doc="List pending manual imports awaiting review.",
    ),
    EndpointSpec(
        name="sportarr_get_pending_import",
        method="GET",
        path="/api/pending-imports/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single pending import by `id`.",
    ),
    EndpointSpec(
        name="sportarr_get_pending_import_matches",
        method="GET",
        path="/api/pending-imports/{id}/matches",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Get candidate event matches for a pending import.",
    ),
    EndpointSpec(
        name="sportarr_accept_pending_import",
        method="POST",
        path="/api/pending-imports/{id}/accept",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Accept and import a pending import (`body` optional override payload). WRITE: imports files.",
    ),
    EndpointSpec(
        name="sportarr_reject_pending_import",
        method="POST",
        path="/api/pending-imports/{id}/reject",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Reject a pending import. WRITE: updates pending import status.",
    ),
    EndpointSpec(
        name="sportarr_delete_pending_import",
        method="DELETE",
        path="/api/pending-imports/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("delete_file", "deleteFile", "bool", None),),
        doc="Delete a pending import (`delete_file=true` also deletes file). DESTRUCTIVE: deletes data.",
    ),
    # --- History, Grab History, Blocklist, Wanted ---------------------------
    EndpointSpec(
        name="sportarr_list_history",
        method="GET",
        path="/api/history",
        risk="read",
        query_params=(
            QueryParam("page", "page", "int", 1, omit_empty=False),
            QueryParam("page_size", "pageSize", "int", 50, omit_empty=False),
        ),
        doc="List paginated import history (`page`, `page_size` up to 500).",
    ),
    EndpointSpec(
        name="sportarr_get_history_item",
        method="GET",
        path="/api/history/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single import history record by `id`.",
    ),
    EndpointSpec(
        name="sportarr_delete_history_item",
        method="DELETE",
        path="/api/history/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(
            QueryParam("blocklist_action", "blocklistAction", "str", "none", omit_empty=False),
        ),
        doc=(
            "Delete an import history item (`blocklist_action`: none|blocklistOnly|blocklistAndSearch). "
            "DESTRUCTIVE: deletes history record."
        ),
    ),
    EndpointSpec(
        name="sportarr_get_event_history",
        method="GET",
        path="/api/event/{event_id}/history",
        risk="read",
        path_params=(PathParam("event_id", "event_id", "int"),),
        query_params=(QueryParam("part", "part", "str", ""),),
        doc="Get import/grab history for a single event (optionally filtered by `part`).",
    ),
    EndpointSpec(
        name="sportarr_get_season_history",
        method="GET",
        path="/api/leagues/{league_id}/seasons/{season}/history",
        risk="read",
        path_params=(
            PathParam("league_id", "league_id", "int"),
            PathParam("season", "season", "str"),
        ),
        doc="Get history for a league season.",
    ),
    EndpointSpec(
        name="sportarr_list_grab_history",
        method="GET",
        path="/api/grab-history",
        risk="read",
        query_params=(
            QueryParam("page", "page", "int", 1, omit_empty=False),
            QueryParam("page_size", "pageSize", "int", 50, omit_empty=False),
            QueryParam("missing_only", "missingOnly", "bool", None),
            QueryParam("include_superseded", "includeSuperseded", "bool", None),
        ),
        doc="List paginated release grab history.",
    ),
    EndpointSpec(
        name="sportarr_get_grab_history_item",
        method="GET",
        path="/api/grab-history/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single grab history record by `id`.",
    ),
    EndpointSpec(
        name="sportarr_regrab_history_item",
        method="POST",
        path="/api/grab-history/{id}/regrab",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Re-grab a previously grabbed release by grab history `id`. WRITE: sends download to client.",
    ),
    EndpointSpec(
        name="sportarr_delete_grab_history_item",
        method="DELETE",
        path="/api/grab-history/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a grab history record by `id`. DESTRUCTIVE: deletes history record.",
    ),
    EndpointSpec(
        name="sportarr_list_blocklist",
        method="GET",
        path="/api/blocklist",
        risk="read",
        query_params=(
            QueryParam("page", "page", "int", 1, omit_empty=False),
            QueryParam("page_size", "pageSize", "int", 50, omit_empty=False),
        ),
        doc="List paginated blocklisted releases.",
    ),
    EndpointSpec(
        name="sportarr_get_blocklist_item",
        method="GET",
        path="/api/blocklist/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single blocklist entry by `id`.",
    ),
    EndpointSpec(
        name="sportarr_add_blocklist_item",
        method="POST",
        path="/api/blocklist",
        risk="write",
        body_kind="dict",
        doc="Add a release to the blocklist. WRITE: modifies blocklist.",
    ),
    EndpointSpec(
        name="sportarr_delete_blocklist_item",
        method="DELETE",
        path="/api/blocklist/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Remove a single entry from the blocklist. DESTRUCTIVE: deletes blocklist entry.",
    ),
    EndpointSpec(
        name="sportarr_bulk_delete_blocklist",
        method="POST",
        path="/api/blocklist/bulk/delete",
        risk="destructive",
        body_kind="dict",
        doc="Bulk delete blocklist entries (`body`: `{\"ids\": [...]}`). DESTRUCTIVE: deletes blocklist entries.",
    ),
    EndpointSpec(
        name="sportarr_clear_blocklist",
        method="POST",
        path="/api/blocklist/clear",
        risk="destructive",
        doc="Clear all entries from the blocklist. DESTRUCTIVE: deletes entire blocklist.",
    ),
    EndpointSpec(
        name="sportarr_list_wanted_missing",
        method="GET",
        path="/api/wanted/missing",
        risk="read",
        query_params=(
            QueryParam("page", "page", "int", 1, omit_empty=False),
            QueryParam("page_size", "pageSize", "int", 20, omit_empty=False),
        ),
        doc="List monitored past events missing a file (`page`, `page_size`).",
    ),
    EndpointSpec(
        name="sportarr_list_wanted_cutoff_unmet",
        method="GET",
        path="/api/wanted/cutoff-unmet",
        risk="read",
        query_params=(
            QueryParam("page", "page", "int", 1, omit_empty=False),
            QueryParam("page_size", "pageSize", "int", 20, omit_empty=False),
        ),
        doc="List monitored events whose files have not met their quality cutoff (`page`, `page_size`).",
    ),
    EndpointSpec(
        name="sportarr_search_all_missing",
        method="POST",
        path="/api/wanted/missing/search-all",
        risk="write",
        doc="Queue searches for all wanted missing events. WRITE: triggers indexer searches.",
    ),
    EndpointSpec(
        name="sportarr_search_all_cutoff_unmet",
        method="POST",
        path="/api/wanted/cutoff-unmet/search-all",
        risk="write",
        doc="Queue searches for all cutoff-unmet events. WRITE: triggers indexer searches.",
    ),
    # --- Download Clients & Remote Path Mappings ----------------------------
    EndpointSpec(
        name="sportarr_list_download_clients",
        method="GET",
        path="/api/downloadclient",
        risk="read",
        doc="List configured download clients.",
    ),
    EndpointSpec(
        name="sportarr_get_download_client",
        method="GET",
        path="/api/downloadclient/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single download client by `id`.",
    ),
    EndpointSpec(
        name="sportarr_create_download_client",
        method="POST",
        path="/api/downloadclient",
        risk="write",
        body_kind="dict",
        doc="Create a download client. WRITE: modifies Sportarr configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_download_client",
        method="PUT",
        path="/api/downloadclient/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a download client by `id`. WRITE: modifies Sportarr configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_download_client",
        method="DELETE",
        path="/api/downloadclient/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a download client by `id`. DESTRUCTIVE: removes download client.",
    ),
    EndpointSpec(
        name="sportarr_test_download_client",
        method="POST",
        path="/api/downloadclient/test",
        risk="write",
        body_kind="dict",
        doc="Test a download client configuration (`body` client config). WRITE: connects to download client.",
    ),
    EndpointSpec(
        name="sportarr_list_remote_path_mappings",
        method="GET",
        path="/api/remotepathmapping",
        risk="read",
        doc="List remote path mappings.",
    ),
    EndpointSpec(
        name="sportarr_get_remote_path_mapping",
        method="GET",
        path="/api/remotepathmapping/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single remote path mapping by `id`.",
    ),
    EndpointSpec(
        name="sportarr_create_remote_path_mapping",
        method="POST",
        path="/api/remotepathmapping",
        risk="write",
        body_kind="dict",
        doc="Create a remote path mapping. WRITE: modifies Sportarr configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_remote_path_mapping",
        method="PUT",
        path="/api/remotepathmapping/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a remote path mapping by `id`. WRITE: modifies Sportarr configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_remote_path_mapping",
        method="DELETE",
        path="/api/remotepathmapping/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a remote path mapping by `id`. DESTRUCTIVE: removes path mapping.",
    ),
    # --- Indexers -----------------------------------------------------------
    EndpointSpec(
        name="sportarr_list_indexers",
        method="GET",
        path="/api/indexer",
        risk="read",
        doc="List configured Newznab/Torznab indexers.",
    ),
    EndpointSpec(
        name="sportarr_get_indexer",
        method="GET",
        path="/api/indexer/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single indexer by `id`.",
    ),
    EndpointSpec(
        name="sportarr_get_indexer_schema",
        method="GET",
        path="/api/indexer/schema",
        risk="read",
        doc="Get available indexer schema templates (Newznab/Torznab).",
    ),
    EndpointSpec(
        name="sportarr_create_indexer",
        method="POST",
        path="/api/indexer",
        risk="write",
        body_kind="dict",
        doc="Create an indexer. WRITE: modifies Sportarr configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_indexer",
        method="PUT",
        path="/api/indexer/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update an indexer by `id`. WRITE: modifies Sportarr configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_indexer",
        method="DELETE",
        path="/api/indexer/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete an indexer by `id`. DESTRUCTIVE: removes indexer.",
    ),
    EndpointSpec(
        name="sportarr_bulk_delete_indexers",
        method="POST",
        path="/api/indexer/bulk/delete",
        risk="destructive",
        body_kind="dict",
        doc="Bulk delete indexers. DESTRUCTIVE: removes indexers.",
    ),
    EndpointSpec(
        name="sportarr_clear_indexer_rate_limits",
        method="POST",
        path="/api/indexer/clearratelimits",
        risk="write",
        doc="Clear active rate-limit backoffs on all indexers. WRITE: resets indexer backoff state.",
    ),
    EndpointSpec(
        name="sportarr_test_indexer",
        method="POST",
        path="/api/indexer/test",
        risk="write",
        body_kind="dict",
        doc="Test an indexer configuration (`body` indexer payload). WRITE: queries indexer.",
    ),
    EndpointSpec(
        name="sportarr_test_indexer_by_id",
        method="POST",
        path="/api/indexer/{id}/test",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Test an existing indexer by `id`. WRITE: queries indexer.",
    ),
    EndpointSpec(
        name="sportarr_get_indexer_caps",
        method="POST",
        path="/api/indexer/caps",
        risk="write",
        body_kind="dict",
        doc="Query Newznab/Torznab capabilities for an indexer config. WRITE: contacts remote indexer.",
    ),
    # --- Storage, Root Folders, Filesystem & Library ------------------------
    EndpointSpec(
        name="sportarr_list_root_folders",
        method="GET",
        path="/api/rootfolder",
        risk="read",
        doc="List configured root folders with live free/total disk space.",
    ),
    EndpointSpec(
        name="sportarr_create_root_folder",
        method="POST",
        path="/api/rootfolder",
        risk="write",
        body_kind="dict",
        doc="Add a root folder (`body`: `{\"path\": \"...\"}`). WRITE: modifies storage configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_root_folder",
        method="PUT",
        path="/api/rootfolder/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a root folder by `id`. WRITE: modifies storage configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_root_folder",
        method="DELETE",
        path="/api/rootfolder/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        query_params=(QueryParam("force", "force", "bool", None),),
        doc="Delete a root folder by `id` (optional `force=true`). DESTRUCTIVE: removes root folder.",
    ),
    EndpointSpec(
        name="sportarr_list_unmapped_folders",
        method="GET",
        path="/api/rootfolder/{id}/unmappedfolders",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="List unmapped subdirectories inside a root folder.",
    ),
    EndpointSpec(
        name="sportarr_browse_filesystem",
        method="GET",
        path="/api/filesystem",
        risk="read",
        query_params=(
            QueryParam("path", "path", "str", ""),
            QueryParam("include_files", "includeFiles", "bool", None),
        ),
        doc="Browse server directories/files at `path`.",
    ),
    EndpointSpec(
        name="sportarr_trigger_disk_scan",
        method="POST",
        path="/api/system/disk-scan",
        risk="write",
        doc="Run a system-wide library disk scan. WRITE: scans filesystem and updates file records.",
    ),
    EndpointSpec(
        name="sportarr_scan_library_folder",
        method="POST",
        path="/api/library/scan",
        risk="write",
        query_params=(
            QueryParam("folder_path", "folderPath", "str", "", omit_empty=False),
            QueryParam("include_subfolders", "includeSubfolders", "bool", True, omit_empty=False),
        ),
        doc="Queue a library import scan on `folder_path`. WRITE: queues a scan task.",
    ),
    EndpointSpec(
        name="sportarr_rescan_library",
        method="POST",
        path="/api/library/rescan",
        risk="write",
        doc="Rescan all library root folders and reconcile files. WRITE: updates file tracking.",
    ),
    EndpointSpec(
        name="sportarr_preview_library_import",
        method="GET",
        path="/api/library/preview",
        risk="read",
        query_params=(
            QueryParam("event_id", "eventId", "int", None),
            QueryParam("file_name", "fileName", "str", ""),
            QueryParam("part_name", "partName", "str", ""),
            QueryParam("part_number", "partNumber", "int", None),
        ),
        doc="Preview destination path for importing a file into an event.",
    ),
    EndpointSpec(
        name="sportarr_search_library_catalog",
        method="GET",
        path="/api/library/search",
        risk="read",
        query_params=(
            QueryParam("query", "query", "str", "", omit_empty=False),
            QueryParam("sport", "sport", "str", ""),
            QueryParam("organization", "organization", "str", ""),
        ),
        doc="Search library/upstream events for manual library import matching.",
    ),
    # --- Quality/Delay/Release Profiles & Custom Formats --------------------
    EndpointSpec(
        name="sportarr_list_quality_profiles",
        method="GET",
        path="/api/qualityprofile",
        risk="read",
        doc="List all quality profiles.",
    ),
    EndpointSpec(
        name="sportarr_get_quality_profile",
        method="GET",
        path="/api/qualityprofile/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single quality profile by `id`.",
    ),
    EndpointSpec(
        name="sportarr_preview_quality_profile",
        method="GET",
        path="/api/qualityprofile/{id}/preview",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Preview release evaluation ranking for a quality profile.",
    ),
    EndpointSpec(
        name="sportarr_set_default_quality_profile",
        method="POST",
        path="/api/qualityprofile/{id}/set-default",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Mark a quality profile as the default profile. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_create_quality_profile",
        method="POST",
        path="/api/qualityprofile",
        risk="write",
        body_kind="dict",
        doc="Create a quality profile. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_quality_profile",
        method="PUT",
        path="/api/qualityprofile/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a quality profile by `id`. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_quality_profile",
        method="DELETE",
        path="/api/qualityprofile/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a quality profile by `id`. DESTRUCTIVE: removes quality profile.",
    ),
    EndpointSpec(
        name="sportarr_list_delay_profiles",
        method="GET",
        path="/api/delayprofile",
        risk="read",
        doc="List all delay profiles.",
    ),
    EndpointSpec(
        name="sportarr_get_delay_profile",
        method="GET",
        path="/api/delayprofile/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a delay profile by `id`.",
    ),
    EndpointSpec(
        name="sportarr_create_delay_profile",
        method="POST",
        path="/api/delayprofile",
        risk="write",
        body_kind="dict",
        doc="Create a delay profile. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_delay_profile",
        method="PUT",
        path="/api/delayprofile/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a delay profile by `id`. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_delay_profile",
        method="DELETE",
        path="/api/delayprofile/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a delay profile by `id`. DESTRUCTIVE: removes delay profile.",
    ),
    EndpointSpec(
        name="sportarr_reorder_delay_profiles",
        method="PUT",
        path="/api/delayprofile/reorder",
        risk="write",
        body_kind="list",
        doc="Reorder delay profiles (`body`: list of profile IDs in order). WRITE: modifies profile order.",
    ),
    EndpointSpec(
        name="sportarr_list_release_profiles",
        method="GET",
        path="/api/releaseprofile",
        risk="read",
        doc="List all release profiles.",
    ),
    EndpointSpec(
        name="sportarr_get_release_profile",
        method="GET",
        path="/api/releaseprofile/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a release profile by `id`.",
    ),
    EndpointSpec(
        name="sportarr_create_release_profile",
        method="POST",
        path="/api/releaseprofile",
        risk="write",
        body_kind="dict",
        doc="Create a release profile. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_release_profile",
        method="PUT",
        path="/api/releaseprofile/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a release profile by `id`. WRITE: modifies profile configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_release_profile",
        method="DELETE",
        path="/api/releaseprofile/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a release profile by `id`. DESTRUCTIVE: removes release profile.",
    ),
    EndpointSpec(
        name="sportarr_list_quality_definitions",
        method="GET",
        path="/api/qualitydefinition",
        risk="read",
        doc="List quality size definitions.",
    ),
    EndpointSpec(
        name="sportarr_update_quality_definition",
        method="PUT",
        path="/api/qualitydefinition/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a quality size definition by `id`. WRITE: modifies quality definitions.",
    ),
    EndpointSpec(
        name="sportarr_list_custom_formats",
        method="GET",
        path="/api/customformat",
        risk="read",
        doc="List custom formats.",
    ),
    EndpointSpec(
        name="sportarr_get_custom_format",
        method="GET",
        path="/api/customformat/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a custom format by `id`.",
    ),
    EndpointSpec(
        name="sportarr_create_custom_format",
        method="POST",
        path="/api/customformat",
        risk="write",
        body_kind="dict",
        doc="Create a custom format. WRITE: modifies custom formats.",
    ),
    EndpointSpec(
        name="sportarr_update_custom_format",
        method="PUT",
        path="/api/customformat/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a custom format by `id`. WRITE: modifies custom formats.",
    ),
    EndpointSpec(
        name="sportarr_delete_custom_format",
        method="DELETE",
        path="/api/customformat/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a custom format by `id`. DESTRUCTIVE: removes custom format.",
    ),
    EndpointSpec(
        name="sportarr_import_custom_format",
        method="POST",
        path="/api/customformat/import",
        risk="write",
        body_kind="dict",
        doc="Import a custom format from JSON. WRITE: creates/imports a custom format.",
    ),
    # --- Tags, Notifications, Import Lists, Metadata ------------------------
    EndpointSpec(
        name="sportarr_list_tags",
        method="GET",
        path="/api/tag",
        risk="read",
        doc="List all tags.",
    ),
    EndpointSpec(
        name="sportarr_list_tag_details",
        method="GET",
        path="/api/tag/detail",
        risk="read",
        doc="List all tags with usage counts across leagues, profiles, and indexers.",
    ),
    EndpointSpec(
        name="sportarr_create_tag",
        method="POST",
        path="/api/tag",
        risk="write",
        body_kind="dict",
        doc="Create a tag (`body`: `{\"label\": \"...\"}`). WRITE: adds tag.",
    ),
    EndpointSpec(
        name="sportarr_update_tag",
        method="PUT",
        path="/api/tag/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Rename/update a tag by `id`. WRITE: modifies tag.",
    ),
    EndpointSpec(
        name="sportarr_delete_tag",
        method="DELETE",
        path="/api/tag/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a tag by `id`. DESTRUCTIVE: deletes tag.",
    ),
    EndpointSpec(
        name="sportarr_list_notifications",
        method="GET",
        path="/api/notification",
        risk="read",
        doc="List configured notification connections.",
    ),
    EndpointSpec(
        name="sportarr_create_notification",
        method="POST",
        path="/api/notification",
        risk="write",
        body_kind="dict",
        doc="Create a notification connection. WRITE: modifies configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_notification",
        method="PUT",
        path="/api/notification/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a notification connection by `id`. WRITE: modifies configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_notification",
        method="DELETE",
        path="/api/notification/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a notification connection by `id`. DESTRUCTIVE: deletes notification.",
    ),
    EndpointSpec(
        name="sportarr_test_notification_by_id",
        method="POST",
        path="/api/notification/{id}/test",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Send a test notification for a saved connection by `id`. WRITE: triggers external notification.",
    ),
    EndpointSpec(
        name="sportarr_test_notification",
        method="POST",
        path="/api/notification/test",
        risk="write",
        body_kind="dict",
        doc="Send a test notification for an unsaved config payload. WRITE: triggers external notification.",
    ),
    EndpointSpec(
        name="sportarr_list_import_lists",
        method="GET",
        path="/api/importlist",
        risk="read",
        doc="List configured import lists.",
    ),
    EndpointSpec(
        name="sportarr_create_import_list",
        method="POST",
        path="/api/importlist",
        risk="write",
        body_kind="dict",
        doc="Create an import list. WRITE: modifies configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_import_list",
        method="PUT",
        path="/api/importlist/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update an import list by `id`. WRITE: modifies configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_import_list",
        method="DELETE",
        path="/api/importlist/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete an import list by `id`. DESTRUCTIVE: removes import list.",
    ),
    EndpointSpec(
        name="sportarr_sync_import_list",
        method="POST",
        path="/api/importlist/{id}/sync",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        doc="Sync an import list immediately by `id`. WRITE: imports events/leagues.",
    ),
    EndpointSpec(
        name="sportarr_list_metadata_providers",
        method="GET",
        path="/api/metadata",
        risk="read",
        doc="List metadata providers (NFO/artwork writers).",
    ),
    EndpointSpec(
        name="sportarr_create_metadata_provider",
        method="POST",
        path="/api/metadata",
        risk="write",
        body_kind="dict",
        doc="Create a metadata provider. WRITE: modifies configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_metadata_provider",
        method="PUT",
        path="/api/metadata/{id}",
        risk="write",
        path_params=(PathParam("id", "id", "int"),),
        body_kind="dict",
        doc="Update a metadata provider by `id`. WRITE: modifies configuration.",
    ),
    EndpointSpec(
        name="sportarr_delete_metadata_provider",
        method="DELETE",
        path="/api/metadata/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Delete a metadata provider by `id`. DESTRUCTIVE: removes metadata provider.",
    ),
    # --- Teams & Athletes ---------------------------------------------------
    EndpointSpec(
        name="sportarr_list_followed_teams",
        method="GET",
        path="/api/followed-teams",
        risk="read",
        doc="List followed teams.",
    ),
    EndpointSpec(
        name="sportarr_list_followed_team_sports",
        method="GET",
        path="/api/followed-teams/supported-sports",
        risk="read",
        doc="List sports supported for team following.",
    ),
    EndpointSpec(
        name="sportarr_follow_team",
        method="POST",
        path="/api/followed-teams",
        risk="write",
        body_kind="dict",
        doc="Follow a team (`body` team payload). WRITE: adds followed team.",
    ),
    EndpointSpec(
        name="sportarr_unfollow_team",
        method="DELETE",
        path="/api/followed-teams/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Unfollow a team by `id`. DESTRUCTIVE: removes followed team.",
    ),
    EndpointSpec(
        name="sportarr_list_teams",
        method="GET",
        path="/api/teams",
        risk="read",
        query_params=(
            QueryParam("league_id", "leagueId", "int", None),
            QueryParam("sport", "sport", "str", ""),
            QueryParam("external_id", "externalId", "str", ""),
        ),
        doc="List teams in Sportarr's database with optional `league_id`/`sport`/`external_id` filters.",
    ),
    EndpointSpec(
        name="sportarr_get_team",
        method="GET",
        path="/api/teams/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single team by `id`.",
    ),
    EndpointSpec(
        name="sportarr_search_teams",
        method="GET",
        path="/api/teams/search/{query}",
        risk="read",
        path_params=(PathParam("query", "query", "str"),),
        doc="Search upstream catalog for teams matching `query`.",
    ),
    EndpointSpec(
        name="sportarr_list_followed_athletes",
        method="GET",
        path="/api/followed-athletes",
        risk="read",
        doc="List followed athletes.",
    ),
    EndpointSpec(
        name="sportarr_follow_athlete",
        method="POST",
        path="/api/followed-athletes",
        risk="write",
        body_kind="dict",
        doc="Follow an athlete (`body` athlete payload). WRITE: adds followed athlete.",
    ),
    EndpointSpec(
        name="sportarr_unfollow_athlete",
        method="DELETE",
        path="/api/followed-athletes/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Unfollow an athlete by `id`. DESTRUCTIVE: removes followed athlete.",
    ),
    EndpointSpec(
        name="sportarr_search_athletes",
        method="GET",
        path="/api/athletes/search/{query}",
        risk="read",
        path_params=(PathParam("query", "query", "str"),),
        doc="Search upstream catalog for athletes matching `query`.",
    ),
    # --- Tasks / Commands & Settings ----------------------------------------
    EndpointSpec(
        name="sportarr_list_scheduled_tasks",
        method="GET",
        path="/api/task/scheduled",
        risk="read",
        doc="List recurring scheduled tasks (rss-sync, disk-scan, backlog-search, etc.).",
    ),
    EndpointSpec(
        name="sportarr_trigger_scheduled_task",
        method="POST",
        path="/api/task/scheduled/{task_id}/trigger",
        risk="write",
        path_params=(PathParam("task_id", "task_id", "str"),),
        doc=(
            "Trigger a recurring scheduled task immediately by `task_id` "
            "(e.g. rss-sync, refresh-downloads, disk-scan, backlog-search). "
            "WRITE: executes background job (note: housekeeping/event-retention may prune old data)."
        ),
    ),
    EndpointSpec(
        name="sportarr_list_tasks",
        method="GET",
        path="/api/task",
        risk="read",
        query_params=(QueryParam("page_size", "pageSize", "int", None),),
        doc="List recent/active command tasks (`page_size` optional limit).",
    ),
    EndpointSpec(
        name="sportarr_get_task",
        method="GET",
        path="/api/task/{id}",
        risk="read",
        path_params=(PathParam("id", "id", "int"),),
        doc="Fetch a single task by `id`.",
    ),
    EndpointSpec(
        name="sportarr_queue_task",
        method="POST",
        path="/api/task",
        risk="write",
        body_kind="dict",
        doc="Queue a new command task (`body`: `{\"name\": ..., \"commandName\": ..., \"priority\": 0, \"body\": ...}`). WRITE: runs command.",
    ),
    EndpointSpec(
        name="sportarr_cancel_task",
        method="DELETE",
        path="/api/task/{id}",
        risk="destructive",
        path_params=(PathParam("id", "id", "int"),),
        doc="Cancel a queued/running task by `id`. DESTRUCTIVE: cancels task.",
    ),
    EndpointSpec(
        name="sportarr_cleanup_tasks",
        method="POST",
        path="/api/task/cleanup",
        risk="destructive",
        query_params=(QueryParam("keep_count", "keepCount", "int", None),),
        doc="Purge old completed task records (optional `keep_count`). DESTRUCTIVE: deletes task history.",
    ),
    EndpointSpec(
        name="sportarr_get_config",
        method="GET",
        path="/api/config",
        risk="read",
        doc="Get core Sportarr feature flags (e.g. `enableMultiPartEpisodes`).",
    ),
    EndpointSpec(
        name="sportarr_get_settings",
        method="GET",
        path="/api/settings",
        risk="read",
        doc="Get Sportarr application settings.",
    ),
    EndpointSpec(
        name="sportarr_update_settings",
        method="PUT",
        path="/api/settings",
        risk="write",
        body_kind="dict",
        doc="Update Sportarr application settings. WRITE: modifies instance configuration.",
    ),
    EndpointSpec(
        name="sportarr_update_ui_settings",
        method="PUT",
        path="/api/settings/ui",
        risk="write",
        body_kind="dict",
        doc="Update Sportarr UI settings. WRITE: modifies UI configuration.",
    ),
    EndpointSpec(
        name="sportarr_get_connection_peer",
        method="GET",
        path="/api/settings/connection-peer",
        risk="read",
        doc="Inspect the peer IP address seen by Sportarr (useful for reverse-proxy/trusted-proxy checks).",
    ),
    EndpointSpec(
        name="sportarr_regenerate_api_key",
        method="POST",
        path="/api/settings/apikey/regenerate",
        risk="destructive",
        doc="Regenerate Sportarr's API key. DESTRUCTIVE: invalidates the current SPORTARR_API_KEY immediately.",
    ),
)

_SPEC_BY_NAME: dict[str, EndpointSpec] = {spec.name: spec for spec in _TOOL_REGISTRY}

# Portmanteau groups: every _TOOL_REGISTRY entry appears in exactly one group.
_GROUPS: dict[str, tuple[str, ...]] = {
    "sportarr_system": (
        "sportarr_ping",
        "sportarr_get_system_status",
        "sportarr_get_stats",
        "sportarr_get_library_stats",
        "sportarr_get_system_health",
        "sportarr_dismiss_health_check",
        "sportarr_get_orphaned_events",
        "sportarr_fix_orphaned_events",
        "sportarr_list_system_backups",
        "sportarr_create_system_backup",
        "sportarr_preview_system_backup",
        "sportarr_delete_system_backup",
        "sportarr_restore_system_backup",
        "sportarr_list_updates",
        "sportarr_get_update_status",
        "sportarr_list_log_files",
        "sportarr_get_log_file_content",
        "sportarr_get_openapi_spec",
    ),
    "sportarr_leagues": (
        "sportarr_list_leagues",
        "sportarr_get_league",
        "sportarr_search_leagues",
        "sportarr_list_all_catalog_leagues",
        "sportarr_add_league",
        "sportarr_update_league",
        "sportarr_delete_league",
        "sportarr_list_league_seasons",
        "sportarr_list_league_events",
        "sportarr_list_league_files",
        "sportarr_list_league_download_history",
        "sportarr_list_league_teams",
        "sportarr_update_league_teams",
        "sportarr_scan_league",
        "sportarr_refresh_league_events",
        "sportarr_preview_league_rename",
        "sportarr_rename_league_files",
        "sportarr_move_league",
    ),
    "sportarr_events": (
        "sportarr_list_events",
        "sportarr_search_events",
        "sportarr_get_event",
        "sportarr_create_event",
        "sportarr_update_event",
        "sportarr_delete_event",
        "sportarr_list_event_files",
        "sportarr_delete_event_file",
        "sportarr_delete_all_event_files",
        "sportarr_reassign_event_file",
        "sportarr_edit_event_file",
        "sportarr_get_known_qualities",
        "sportarr_get_event_parts",
        "sportarr_update_event_parts",
        "sportarr_toggle_league_season",
        "sportarr_get_tv_schedule",
        "sportarr_get_livescore",
        "sportarr_get_event_search_history",
    ),
    "sportarr_search": (
        "sportarr_search_event_releases",
        "sportarr_search_event_pack",
        "sportarr_search_releases",
        "sportarr_grab_release",
        "sportarr_auto_search_event",
        "sportarr_auto_search_league",
        "sportarr_auto_search_season",
        "sportarr_auto_search_all",
        "sportarr_get_search_queue",
        "sportarr_get_active_search",
        "sportarr_enqueue_search",
        "sportarr_get_search_queue_item",
        "sportarr_cancel_search_queue_item",
        "sportarr_clear_search_queue",
    ),
    "sportarr_calendar": ("sportarr_list_calendar",),
    "sportarr_queue": (
        "sportarr_list_queue",
        "sportarr_get_activity_counts",
        "sportarr_get_queue_item",
        "sportarr_delete_queue_item",
        "sportarr_pause_queue_item",
        "sportarr_resume_queue_item",
        "sportarr_import_queue_item",
        "sportarr_retry_queue_item",
        "sportarr_list_ignored_queue",
        "sportarr_clear_ignored_queue",
        "sportarr_resume_ignored_queue_item",
        "sportarr_list_pending_imports",
        "sportarr_get_pending_import",
        "sportarr_get_pending_import_matches",
        "sportarr_accept_pending_import",
        "sportarr_reject_pending_import",
        "sportarr_delete_pending_import",
    ),
    "sportarr_history_blocklist": (
        "sportarr_list_history",
        "sportarr_get_history_item",
        "sportarr_delete_history_item",
        "sportarr_get_event_history",
        "sportarr_get_season_history",
        "sportarr_list_grab_history",
        "sportarr_get_grab_history_item",
        "sportarr_regrab_history_item",
        "sportarr_delete_grab_history_item",
        "sportarr_list_blocklist",
        "sportarr_get_blocklist_item",
        "sportarr_add_blocklist_item",
        "sportarr_delete_blocklist_item",
        "sportarr_bulk_delete_blocklist",
        "sportarr_clear_blocklist",
        "sportarr_list_wanted_missing",
        "sportarr_list_wanted_cutoff_unmet",
        "sportarr_search_all_missing",
        "sportarr_search_all_cutoff_unmet",
    ),
    "sportarr_download_clients": (
        "sportarr_list_download_clients",
        "sportarr_get_download_client",
        "sportarr_create_download_client",
        "sportarr_update_download_client",
        "sportarr_delete_download_client",
        "sportarr_test_download_client",
        "sportarr_list_remote_path_mappings",
        "sportarr_get_remote_path_mapping",
        "sportarr_create_remote_path_mapping",
        "sportarr_update_remote_path_mapping",
        "sportarr_delete_remote_path_mapping",
    ),
    "sportarr_indexers": (
        "sportarr_list_indexers",
        "sportarr_get_indexer",
        "sportarr_get_indexer_schema",
        "sportarr_create_indexer",
        "sportarr_update_indexer",
        "sportarr_delete_indexer",
        "sportarr_bulk_delete_indexers",
        "sportarr_clear_indexer_rate_limits",
        "sportarr_test_indexer",
        "sportarr_test_indexer_by_id",
        "sportarr_get_indexer_caps",
    ),
    "sportarr_storage": (
        "sportarr_list_root_folders",
        "sportarr_create_root_folder",
        "sportarr_update_root_folder",
        "sportarr_delete_root_folder",
        "sportarr_list_unmapped_folders",
        "sportarr_browse_filesystem",
        "sportarr_trigger_disk_scan",
        "sportarr_scan_library_folder",
        "sportarr_rescan_library",
        "sportarr_preview_library_import",
        "sportarr_search_library_catalog",
    ),
    "sportarr_profiles": (
        "sportarr_list_quality_profiles",
        "sportarr_get_quality_profile",
        "sportarr_preview_quality_profile",
        "sportarr_set_default_quality_profile",
        "sportarr_create_quality_profile",
        "sportarr_update_quality_profile",
        "sportarr_delete_quality_profile",
        "sportarr_list_delay_profiles",
        "sportarr_get_delay_profile",
        "sportarr_create_delay_profile",
        "sportarr_update_delay_profile",
        "sportarr_delete_delay_profile",
        "sportarr_reorder_delay_profiles",
        "sportarr_list_release_profiles",
        "sportarr_get_release_profile",
        "sportarr_create_release_profile",
        "sportarr_update_release_profile",
        "sportarr_delete_release_profile",
        "sportarr_list_quality_definitions",
        "sportarr_update_quality_definition",
        "sportarr_list_custom_formats",
        "sportarr_get_custom_format",
        "sportarr_create_custom_format",
        "sportarr_update_custom_format",
        "sportarr_delete_custom_format",
        "sportarr_import_custom_format",
    ),
    "sportarr_tags_integrations": (
        "sportarr_list_tags",
        "sportarr_list_tag_details",
        "sportarr_create_tag",
        "sportarr_update_tag",
        "sportarr_delete_tag",
        "sportarr_list_notifications",
        "sportarr_create_notification",
        "sportarr_update_notification",
        "sportarr_delete_notification",
        "sportarr_test_notification_by_id",
        "sportarr_test_notification",
        "sportarr_list_import_lists",
        "sportarr_create_import_list",
        "sportarr_update_import_list",
        "sportarr_delete_import_list",
        "sportarr_sync_import_list",
        "sportarr_list_metadata_providers",
        "sportarr_create_metadata_provider",
        "sportarr_update_metadata_provider",
        "sportarr_delete_metadata_provider",
    ),
    "sportarr_teams_athletes": (
        "sportarr_list_followed_teams",
        "sportarr_list_followed_team_sports",
        "sportarr_follow_team",
        "sportarr_unfollow_team",
        "sportarr_list_teams",
        "sportarr_get_team",
        "sportarr_search_teams",
        "sportarr_list_followed_athletes",
        "sportarr_follow_athlete",
        "sportarr_unfollow_athlete",
        "sportarr_search_athletes",
    ),
    "sportarr_tasks_settings": (
        "sportarr_list_scheduled_tasks",
        "sportarr_trigger_scheduled_task",
        "sportarr_list_tasks",
        "sportarr_get_task",
        "sportarr_queue_task",
        "sportarr_cancel_task",
        "sportarr_cleanup_tasks",
        "sportarr_get_config",
        "sportarr_get_settings",
        "sportarr_update_settings",
        "sportarr_update_ui_settings",
        "sportarr_get_connection_peer",
        "sportarr_regenerate_api_key",
    ),
}


def _spec_signature_line(spec: EndpointSpec) -> str:
    """Format one human-readable operation signature + doc line for MCP tool descriptions."""
    parts: list[str] = [p.name for p in spec.path_params]
    for qp in spec.query_params:
        if not qp.omit_empty and qp.default in ("", None):
            parts.append(qp.name)
        else:
            parts.append(f"{qp.name}={qp.default!r}")
    if spec.body_kind == "dict":
        parts.append("body={}")
    elif spec.body_kind == "list":
        parts.append("body=[]")
    return f"- {spec.name}({', '.join(parts)}) — {spec.doc}"


_DESTRUCTIVE_SCHEDULED_TASKS = frozenset({"housekeeping", "event-retention"})


async def _execute_spec(spec: EndpointSpec, raw_args: JSONObj | None) -> JSONVal:
    """Validate arguments, enforce risk guards, and execute one EndpointSpec."""
    args = dict(raw_args or {})
    effective_risk = spec.risk
    if (
        spec.name == "sportarr_trigger_scheduled_task"
        and isinstance(args.get("task_id"), str)
        and args["task_id"].strip().lower() in _DESTRUCTIVE_SCHEDULED_TASKS
    ):
        effective_risk = "destructive"
    _enforce_risk_guard(effective_risk, spec.name)
    allowed_keys = (
        {p.name for p in spec.path_params}
        | {q.name for q in spec.query_params}
        | ({"body"} if spec.body_kind != "none" else set())
    )
    unknown = sorted(set(args) - allowed_keys)
    if unknown:
        valid = ", ".join(sorted(allowed_keys)) or "(none)"
        raise ToolError(
            f"Unknown argument(s) for {spec.name}: {', '.join(unknown)}. Valid: {valid}"
        )

    # Resolve path parameters
    path_values: dict[str, str] = {}
    for pp in spec.path_params:
        if pp.name not in args:
            raise ToolError(f"Missing required path parameter {pp.name!r} for {spec.name}.")
        path_values[pp.wire] = _encode_path_segment(pp.name, args[pp.name], pp.kind)
    resolved_path = spec.path.format(**path_values) if path_values else spec.path

    # Resolve query parameters
    query_dict: dict[str, Any] = {}
    for qp in spec.query_params:
        value = args.get(qp.name, qp.default)
        if qp.omit_empty and value in ("", None):
            continue
        if not qp.omit_empty and value in ("", None):
            raise ToolError(f"Parameter {qp.name!r} is required for {spec.name}.")
        if qp.kind == "bool" and not isinstance(value, bool):
            raise ToolError(f"Parameter {qp.name!r} must be a boolean.")
        if qp.kind == "int" and (isinstance(value, bool) or not isinstance(value, int)):
            raise ToolError(f"Parameter {qp.name!r} must be an integer.")
        query_dict[qp.wire] = value

    # Resolve JSON body
    json_body: JSONVal | None = None
    if spec.body_kind == "dict":
        body = args.get("body")
        if body is not None:
            if not isinstance(body, dict):
                raise ToolError(f"Parameter 'body' for {spec.name} must be a JSON object.")
            json_body = body
    elif spec.body_kind == "list":
        body = args.get("body")
        if body is not None:
            if not isinstance(body, list):
                raise ToolError(f"Parameter 'body' for {spec.name} must be a JSON array.")
            json_body = body

    if spec.name == "sportarr_get_openapi_spec":
        try:
            return await _req(spec.method, resolved_path)
        except ToolError as exc:
            if "Sportarr API 404:" in str(exc):
                raise ToolError(
                    "OpenAPI spec is not exposed at /swagger/v1/swagger.json on this "
                    "Sportarr instance (Swagger UI is typically enabled only in Development mode)."
                ) from None
            raise

    return await _req(
        spec.method,
        resolved_path,
        params=query_dict or None,
        json_body=json_body,
    )


def _register_group(group: str, names: tuple[str, ...]) -> None:
    """Register one portmanteau MCP tool dispatching to a resource's EndpointSpecs."""
    specs = {name: _SPEC_BY_NAME[name] for name in names}

    async def dispatch(operation: str, arguments: JSONObj | None = None) -> JSONVal:
        spec = specs.get(operation)
        if spec is None:
            raise ToolError(
                f"Unknown operation {operation!r} for {group}. Valid: {', '.join(specs)}"
            )
        return await _execute_spec(spec, arguments)

    dispatch.__annotations__["operation"] = Literal[names]
    all_readonly = all(spec.risk == "read" for spec in specs.values())
    annotations = READONLY if all_readonly else None

    mcp.add_tool(
        Tool.from_function(
            dispatch,
            name=group,
            description=(
                f"{group.replace('_', ' ')} operations on Sportarr. Pass `operation` "
                f"and an optional `arguments` dict matching that operation's parameters.\n\n"
                + "\n".join(_spec_signature_line(spec) for spec in specs.values())
            ),
            annotations=annotations,
        )
    )


_PATH_PARAM_PLACEHOLDER_RE = re.compile(r"\{[^/]+\}")
_DESTRUCTIVE_ROUTE_SEGMENT_RE = re.compile(
    r"(?i)(?:/bulk/delete|/bulk-delete|/clear|/restore|/regenerate|/cleanup)(?:/|$)"
)
_SCHEDULED_TASK_TRIGGER_RE = re.compile(r"(?i)^/api/task/scheduled/([^/]+)/trigger$")


def _compile_spec_path_regex(template: str) -> re.Pattern[str]:
    """Compile an EndpointSpec path template with `{param}` wildcards into a regex."""
    parts = _PATH_PARAM_PLACEHOLDER_RE.split(template.rstrip("/"))
    pattern = "[^/]+".join(re.escape(part) for part in parts)
    return re.compile(rf"(?i)^{pattern}$")


_DESTRUCTIVE_REGISTRY_MATCHERS: tuple[tuple[HTTPMethod, re.Pattern[str]], ...] = tuple(
    (spec.method, _compile_spec_path_regex(spec.path))
    for spec in _TOOL_REGISTRY
    if spec.risk == "destructive"
)


def _classify_api_request_risk(method: HTTPMethod, safe_path: str) -> RiskLevel:
    """Classify risk for `sportarr_api_request` using HTTP method, registry specs, and path heuristics."""
    if method == "GET":
        return "read"
    if method == "DELETE":
        return "destructive"

    normalized = unquote(unquote(safe_path)).rstrip("/")
    for spec_method, path_re in _DESTRUCTIVE_REGISTRY_MATCHERS:
        if spec_method == method and path_re.match(normalized):
            return "destructive"

    if method == "POST":
        task_match = _SCHEDULED_TASK_TRIGGER_RE.match(normalized)
        if task_match and task_match.group(1).lower() in _DESTRUCTIVE_SCHEDULED_TASKS:
            return "destructive"

    if _DESTRUCTIVE_ROUTE_SEGMENT_RE.search(normalized):
        return "destructive"

    return "write"


@mcp.tool(
    name="sportarr_api_request",
    description=(
        "Escape-hatch helper for any relative Sportarr `/api/...` route not covered by the "
        "grouped tools (e.g. DVR `/api/dvr/...`, IPTV `/api/iptv/...`, EPG `/api/epg/...`, "
        "TRaSH Guides `/api/trash/...`, or version-dependent v4.x endpoints). "
        "Restricts `path` to relative `/api/...` paths and enforces SPORTARR_ALLOW_WRITE / "
        "SPORTARR_ALLOW_DESTRUCTIVE guards: GET=read, DELETE=destructive, known destructive "
        "routes from the endpoint registry (e.g. restore, regenerate API key, clear/bulk-delete, "
        "cleanup, and destructive scheduled tasks) or destructive path patterns are classified as "
        "destructive, and other POST/PUT/PATCH requests as write."
    ),
    annotations=DESTRUCTIVE,
)
async def sportarr_api_request(
    method: HTTPMethod,
    path: str,
    params: JSONObj | None = None,
    body: JSONVal | None = None,
) -> JSONVal:
    """Execute a validated request against any relative `/api/...` Sportarr endpoint."""
    safe_path = validate_api_path(path)
    risk = _classify_api_request_risk(method, safe_path)
    _enforce_risk_guard(risk, f"sportarr_api_request({method} {safe_path})")
    if method == "GET" and body is not None:
        raise ToolError("GET requests must not include a JSON request body.")
    cleaned_params = (
        {k: v for k, v in params.items() if v is not None} if params is not None else None
    )
    return await _req(method, safe_path, params=cleaned_params, json_body=body)


def register_tools() -> None:
    """Register all resource-scoped portmanteau tools on the FastMCP server."""
    for group, names in _GROUPS.items():
        _register_group(group, names)


register_tools()


def main() -> None:
    """CLI entrypoint for `sportarr-mcp`."""
    try:
        config = load_config_from_env()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None
    configure_runtime(config, client=None)
    mcp.run()


if __name__ == "__main__":
    main()
