# sportarr-mcp

MCP server exposing [Sportarr](https://github.com/Sportarr/Sportarr)'s REST API
(v4.x ASP.NET Core backend) as tools, so an LLM can read and manage a Sportarr
instance: leagues, events, event files, indexer searches, calendar, download
queue, pending imports, history, blocklist, wanted events, download clients,
indexers, root folders, quality/delay/release profiles, custom formats, tags,
notifications, import lists, teams/athletes, scheduled tasks, and settings.

Built with [FastMCP](https://gofastmcp.com) and `httpx`, following the
resource-scoped portmanteau convention used across similar `*arr` MCP servers.

## Getting an API key

Copy or generate your API key in Sportarr **Settings > General > Security**.
Authentication uses the `X-Api-Key` HTTP header.

## Install

### From source (recommended during development)

```bash
uv sync
cp .env.example .env   # fill in SPORTARR_URL and SPORTARR_API_KEY
```

Register with Claude Code (or any stdio MCP client):

```bash
claude mcp add sportarr \
  --env SPORTARR_URL=http://localhost:1867 \
  --env SPORTARR_API_KEY=<key> \
  -- uv run --directory /path/to/sportarr-mcp sportarr-mcp
```

### As an installed `uv` tool

```bash
uv tool install .
```

This exposes `sportarr-mcp` on your PATH:

```bash
claude mcp add sportarr \
  --env SPORTARR_URL=http://localhost:1867 \
  --env SPORTARR_API_KEY=<key> \
  -- sportarr-mcp
```

## Configuration

| Env var | Required | Default | Description |
|---|---|---|---|
| `SPORTARR_URL` | yes | - | Base URL of your Sportarr instance (e.g. `http://localhost:1867` or `https://media.example.com/sportarr`; trailing `/` is normalized). |
| `SPORTARR_API_KEY` | yes* | none | Sent via the `X-Api-Key` header. Never logged or included in error messages. |
| `SPORTARR_TIMEOUT` | no | `30` | HTTP request timeout in seconds (positive number). |
| `SPORTARR_ALLOW_WRITE` | no | `true` | Set to `false` for strict read-only mode (blocks all `WRITE` and `DESTRUCTIVE` operations). |
| `SPORTARR_ALLOW_DESTRUCTIVE` | no | `true` | Set to `false` to block `DESTRUCTIVE` operations (deletes, clears, restores, key regeneration, pruning tasks) while still allowing non-destructive writes. |

\* Every authenticated API endpoint requires a key; the server still starts if
unset so API auth errors surface cleanly instead of crashing at import time.

## Tools

**15 MCP tools**: **14 resource-scoped portmanteau tools** covering verified
Sportarr v4.x `/api/...` routes (plus `/ping`), and **1 validated escape-hatch
tool** (`sportarr_api_request`) for custom or version-dependent `/api/...`
routes.

Call any grouped tool with `operation` set to one of its listed operations and
an optional `arguments` dict matching that operation's parameters. Every
mutating operation is marked `WRITE:` or `DESTRUCTIVE:` in its description and
checked against `SPORTARR_ALLOW_WRITE` / `SPORTARR_ALLOW_DESTRUCTIVE`.

| Tool | Operations | Kind |
|---|---|---|
| `sportarr_system` | 18 | reads + writes + destructive |
| `sportarr_leagues` | 18 | reads + writes + destructive |
| `sportarr_events` | 18 | reads + writes + destructive |
| `sportarr_search` | 14 | reads + writes + destructive |
| `sportarr_calendar` | 1 | read-only (`readOnlyHint=True`) |
| `sportarr_queue` | 17 | reads + writes + destructive |
| `sportarr_history_blocklist` | 19 | reads + writes + destructive |
| `sportarr_download_clients` | 11 | reads + writes + destructive |
| `sportarr_indexers` | 11 | reads + writes + destructive |
| `sportarr_storage` | 11 | reads + writes + destructive |
| `sportarr_profiles` | 26 | reads + writes + destructive |
| `sportarr_tags_integrations` | 20 | reads + writes + destructive |
| `sportarr_teams_athletes` | 11 | reads + writes + destructive |
| `sportarr_tasks_settings` | 13 | reads + writes + destructive |
| `sportarr_api_request` | escape hatch | validated relative `/api/...` helper |

Example calls:

- `sportarr_system(operation="sportarr_get_system_status")`
- `sportarr_leagues(operation="sportarr_list_leagues", arguments={"sport": "Motorsport"})`
- `sportarr_queue(operation="sportarr_delete_queue_item", arguments={"id": 42, "removal_method": "ignoreDownload", "blocklist_action": "none"})`
- `sportarr_api_request(method="GET", path="/api/dvr/recordings")`

## API compatibility notes

- **Verified routes**: All grouped operations target Sportarr's native `/api/...`
  REST endpoints verified against `Sportarr/Sportarr` **v4.1.18** (ASP.NET Core
  Minimal APIs — Sportarr uses `/api/...`, not `/api/v3/...`, for its native API).
- **Version / environment-dependent endpoints**:
  - `sportarr_get_openapi_spec` (`GET /swagger/v1/swagger.json`) only returns a
    spec when Swagger is enabled on the target instance (typically Development
    mode; Production builds normally return 404, which the tool explains clearly).
  - Domain-specific or newer routes not in the grouped registry (such as DVR
    `/api/dvr/...`, IPTV `/api/iptv/...`, EPG `/api/epg/...`, and TRaSH Guides
    `/api/trash/...`) can be called via `sportarr_api_request`. Paths are
    strictly restricted to relative `/api/...` routes with path-traversal and
    host-injection checks, and known destructive routes are classified against
    the endpoint registry (plus destructive path patterns such as `/restore`,
    `/clear`, `/bulk/delete`, `/bulk-delete`, `/regenerate`, and `/cleanup`) so
    `SPORTARR_ALLOW_DESTRUCTIVE=false` cannot be bypassed via POST.

## Development & Testing

```bash
uv sync
uv run pytest
uv build
```

Offline tests mock all HTTP traffic using `httpx.MockTransport` and FastMCP's
in-memory `Client` (no running Sportarr instance required).
