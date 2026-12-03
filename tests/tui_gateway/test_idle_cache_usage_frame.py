"""A keep-alive between turns moves the Desktop / dashboard-chat cache indicator.

``tui_gateway`` sessions (Desktop, the dashboard's ``/chat``) publish ``session.usage`` from a ticker that
runs only while a turn does. A keep-alive renews the prompt cache between turns, so it has to publish the
renewed deadline itself: otherwise the status bar shows "Cache cold" at the old deadline over a cache the
keep-alive just kept warm. The canonical owner's twin is ``gateway/session_usage.py::idle_usage_publisher``.
"""

from __future__ import annotations

import types

import pytest

from tui_gateway import server

SID = "sess-idle"


@pytest.fixture
def idle_agent(monkeypatch):
    """``SID``'s idle agent, built by ``server._make_agent``, whose 5m cache entry was read at t=1000."""
    import agent.prompt_cache_clock as clock
    from agent.usage_pricing import normalize_usage

    def fake_agent(**_kwargs):
        return types.SimpleNamespace(
            model="claude-sonnet-4-6", provider="anthropic", base_url="https://api.anthropic.com",
            api_mode="anthropic_messages", session_id=SID, _cache_ttl="5m", _use_prompt_caching=True,
            _session_db=None)

    monkeypatch.setattr("run_agent.AIAgent", fake_agent)
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_resolve_agent_model_runtime", lambda *_a: ("claude-sonnet-4-6", {}))
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_agent_cbs", lambda sid: {})
    built = server._make_agent(SID, "session-key")
    request = {"messages": [{"role": "system", "content": [
        {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]}]}
    monkeypatch.setattr(clock.time, "time", lambda: 1_000.0)
    clock.record_attempt_sent(built, request)
    clock.record_cache_response(
        built, normalize_usage({"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 4096},
                               provider="anthropic", api_mode="anthropic_messages"),
        model=built.model, provider=built.provider, base_url=built.base_url, api_mode=built.api_mode)
    monkeypatch.setitem(server._sessions, SID, {"agent": built, "session_key": "session-key", "running": False})
    return built


@pytest.fixture
def events(monkeypatch):
    seen: list[tuple[str, str, dict]] = []
    monkeypatch.setattr(server, "_emit", lambda event_type, sid, payload: seen.append((event_type, sid, payload)))
    return seen


def _keep_alive_reply_folded(agent) -> None:
    from agent.prompt_cache_lifecycle.warmer import get_prompt_cache_warmer

    get_prompt_cache_warmer(agent)._announce()


def test_a_keep_alive_between_turns_publishes_the_renewed_cache_deadline(idle_agent, events):
    _keep_alive_reply_folded(idle_agent)

    assert [(event_type, sid) for event_type, sid, _payload in events] == [("session.usage", SID)]
    assert events[0][2]["usage"]["cache_warm_until"] == 1_300.0


def test_a_keep_alive_publishes_nothing_while_a_turn_runs_or_for_a_replaced_agent(idle_agent, events, monkeypatch):
    """A running turn's ticker and ``message.complete`` carry the usage, and an agent ``/model`` or ``/new``
    replaced while its refresh was on the wire no longer speaks for the session."""
    session = server._sessions[SID]

    session["running"] = True
    _keep_alive_reply_folded(idle_agent)
    session["running"] = False
    session["agent"] = object()
    _keep_alive_reply_folded(idle_agent)
    monkeypatch.delitem(server._sessions, SID)
    _keep_alive_reply_folded(idle_agent)

    assert events == []
