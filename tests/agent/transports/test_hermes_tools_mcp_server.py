"""Tests for the hermes-tools MCP schema and local stdio transport."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
from pathlib import Path

import pytest

from agent.transports.hermes_tools_mcp_server import (
    _signature_from_schema,
)


class TestSignatureFromSchema:
    """Test the JSON Schema -> Python signature conversion."""

    def test_simple_required_string_param(self):
        """A required string param becomes str with no default."""
        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        sig, annots = _signature_from_schema(schema)

        assert len(sig.parameters) == 1
        param = sig.parameters["query"]
        assert param.name == "query"
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
        assert annots["query"] == str
        assert param.default is inspect.Parameter.empty


    def test_skip_private_params(self):
        """Params starting with '_' are excluded from the signature."""
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "_internal": {"type": "string"},
            },
            "required": ["query", "_internal"],
        }
        sig, annots = _signature_from_schema(schema)

        assert "_internal" not in sig.parameters
        assert "_internal" not in annots
        assert "query" in sig.parameters

    def test_all_json_types(self):
        """All JSON schema types map to correct Python types."""
        schema = {
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "n": {"type": "number"},
                "b": {"type": "boolean"},
                "a": {"type": "array"},
                "o": {"type": "object"},
            },
            "required": ["s", "i", "n", "b", "a", "o"],
        }
        _sig, annots = _signature_from_schema(schema)

        assert annots["s"] == str
        assert annots["i"] == int
        assert annots["n"] == float
        assert annots["b"] == bool
        assert annots["a"] == list
        assert annots["o"] == dict


class TestAdvertisedParameters:
    """What a Codex model reads about a parameter comes from the schema this server lists."""

    def test_listed_schema_keeps_each_parameter_description_and_limit(self):
        import asyncio

        from mcp.server import MCPServer

        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search for."},
                "limit": {"type": "integer", "description": "Rows to return.", "default": 5, "minimum": 1, "maximum": 100},
                "urls": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                "mode": {"type": "string", "enum": ["fast", "deep"]},
            },
            "required": ["query"],
        }
        sig, annots = _signature_from_schema(schema)

        def search(**arguments):
            return "{}"

        search.__signature__ = sig
        search.__annotations__ = {**annots, "return": str}
        server = MCPServer("probe")
        server.add_tool(search, name="search", description="Search.")
        listed = asyncio.run(server.list_tools())[0].model_dump()
        advertised = next(value for key, value in listed.items() if key.lower().startswith("input"))["properties"]

        assert advertised["query"]["description"] == "Text to search for."
        assert {key: advertised["limit"][key] for key in ("description", "default", "minimum", "maximum")} == {
            "description": "Rows to return.", "default": 5, "minimum": 1, "maximum": 100}
        assert advertised["urls"]["items"] == {"type": "string"} and advertised["urls"]["maxItems"] == 5
        assert advertised["mode"]["enum"] == ["fast", "deep"]

    def test_value_past_an_advertised_limit_still_reaches_the_tool(self):
        """Hermes's own handler cuts or refuses past a limit; the SDK must not refuse first."""
        import asyncio

        from mcp.server import MCPServer

        sig, annots = _signature_from_schema({
            "type": "object", "properties": {"limit": {"type": "integer", "maximum": 100}}, "required": ["limit"]})
        received = []

        def search(**arguments):
            received.append(arguments)
            return "{}"

        search.__signature__ = sig
        search.__annotations__ = {**annots, "return": str}
        server = MCPServer("probe")
        server.add_tool(search, name="search", description="Search.")
        asyncio.run(server.call_tool("search", {"limit": 500}))

        assert received == [{"limit": 500}]


class TestModuleSurface:

    def test_exposed_tools_are_safe_subset(self):
        """We MUST NOT expose tools codex already has, because codex'
        own builtins are better-integrated with its sandbox + approvals.
        Specifically: no terminal/shell, no read_file/write_file, no
        patch — those are codex's built-in tools."""
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
        forbidden = {
            "terminal", "shell", "read_file", "write_file", "patch",
            "search_files", "process",
        }
        leaked = forbidden & set(EXPOSED_TOOLS)
        assert not leaked, (
            f"these tools must NOT be exposed via the codex callback "
            f"because codex has built-in equivalents: {leaked}"
        )


    def test_every_exposed_tool_is_a_core_registered_tool(self):
        """Each exposed name must dispatch through handle_function_call in a plain Hermes process:
        a name only a plugin registers (the camofox plugin's browser_navigate & co.) is not core."""
        from tools import schemas as tool_schemas
        from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
        missing = set(EXPOSED_TOOLS) - set(tool_schemas.get_all_tool_names())
        assert not missing, f"EXPOSED_TOOLS names no core tool registers: {sorted(missing)}"


@pytest.mark.parametrize("caller, worker_env", [
    ("coordinator", {}),
    ("worker", {"HERMES_KANBAN_TASK": "t_worker", "HERMES_KANBAN_RUN_ID": "8"}),
    ("run_only", {"HERMES_KANBAN_RUN_ID": "8"}),
    ("delegated_child", {"HERMES_DELEGATED_CHILD_CONTEXT": "1"}),
    ("not_opted_in", {}),
])
def test_existing_pr_authorization_over_stdio(tmp_path, monkeypatch, caller, worker_env):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    if caller != "not_opted_in":
        (home / "config.yaml").write_text("platform_toolsets:\n  cli: [kanban]\n")
    kb.init_db()
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="Not yet published", assignee="implementer")
        card = kb.create_task(conn, title="Qualify existing PR", assignee="tester", parents=[parent])

    server = StdioServerParameters(
        command=sys.executable, args=["-P", "-m", "agent.transports.hermes_tools_mcp_server"],
        env={
            "HERMES_HOME": str(home), "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "HERMES_SESSION_ID": "test-session", **worker_env,
        },
    )
    name = "kanban_authorize_existing_pr"
    args = {"task_id": card, "pr_url": "https://github.com/example/repo/pull/42", "operation": "qualification"}

    async def exercise_transport():
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = {tool.name: tool for tool in (await session.list_tools()).tools}
                if caller != "coordinator":
                    assert name not in tools
                    assert (await session.call_tool(name, args)).is_error
                    return
                schema = tools[name].input_schema
                assert set(schema["required"]) == {"task_id", "pr_url", "operation"}
                assert "qualification" in schema["properties"]["operation"]["enum"]
                refused = await session.call_tool(name, {**args, "operation": "review"})
                assert "eligible role" in json.loads(refused.content[0].text)["error"]
                result = await session.call_tool(name, args)
                assert not result.is_error
                assert json.loads(result.content[0].text) == {"ok": True, **args}

    asyncio.run(asyncio.wait_for(exercise_transport(), timeout=45))
    with kbc.connect_closing() as conn:
        events = [event for event in kb.list_events(conn, card) if event.kind == "existing_pr_authorized"]
        assert len(events) == (1 if caller == "coordinator" else 0)
        assert kb.get_task(conn, card).status == "todo"


class TestMain:
    def test_main_returns_2_when_mcp_unavailable(self, monkeypatch):
        """When the mcp package isn't installed, main() should exit
        cleanly with code 2 and an install hint, not crash."""
        import agent.transports.hermes_tools_mcp_server as m

        def boom_build(*a, **kw):
            raise ImportError("mcp not installed")

        monkeypatch.setattr(m, "_build_server", boom_build)
        rc = m.main(["--verbose"])
        assert rc == 2

    def test_main_handles_keyboard_interrupt(self, monkeypatch):
        import agent.transports.hermes_tools_mcp_server as m

        class FakeServer:
            def run(self):
                raise KeyboardInterrupt()

        monkeypatch.setattr(m, "_build_server", lambda: FakeServer())
        rc = m.main([])
        assert rc == 0

    def test_main_returns_1_on_runtime_error(self, monkeypatch):
        import agent.transports.hermes_tools_mcp_server as m

        class CrashingServer:
            def run(self):
                raise RuntimeError("boom")

        monkeypatch.setattr(m, "_build_server", lambda: CrashingServer())
        rc = m.main([])
        assert rc == 1
