"""CLI smoke tests: the subcommands run end-to-end in mock mode."""

from __future__ import annotations

from route_arena.cli import main


def test_cli_route_smoke(capsys):
    rc = main(["route", "Write a python function to reverse a linked list."])
    out = capsys.readouterr().out
    assert rc == 0
    assert "cost_optimal" in out
    assert "quality_first" in out
    assert "balanced" in out


def test_cli_route_single_strategy(capsys):
    rc = main(["route", "Summarize this text.", "--strategy", "cost_optimal"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "cost_optimal" in out


def test_cli_bench_smoke(capsys):
    rc = main(["bench"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "leaderboard" in out.lower()
    # every model should appear in the leaderboard
    for model in ("gpt-4o", "claude-sonnet", "llama-3-70b"):
        assert model in out


def test_cli_arena_smoke(capsys):
    rc = main(["arena", "write a python function to reverse a linked list"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Verdict" in out
    assert "Side A" in out and "Side B" in out


def test_cli_arena_custom_strategies(capsys):
    rc = main(["arena", "Summarize the report.", "--a", "balanced", "--b", "cost_optimal"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "balanced" in out


def test_literal_markup_in_prompt(capsys, monkeypatch):
    from route_arena import cli

    prompt = "explain [bold]this[/bold] [/unknown] :heart:"
    for console in (cli._console, None):
        monkeypatch.setattr(cli, "_console", console)
        for cmd in ("route", "arena"):
            assert main([cmd, prompt]) == 0
            assert prompt in capsys.readouterr().out


def test_arena_previews_mock_body(capsys):
    assert main(["arena", "Write a haiku"]) == 0
    assert "Offline mock:" in capsys.readouterr().out


def test_key_does_not_imply_live_completion(monkeypatch):
    from route_arena import providers
    from route_arena.arena import run_arena

    def unavailable(*args):
        raise TimeoutError("provider unavailable")

    monkeypatch.setattr(providers, "_complete_live", unavailable)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test")
    result = run_arena("hello", "balanced", "balanced")
    assert result.mode == "mock"
    assert "tie" in result.verdict.lower()


def test_mixed_completion_sources(monkeypatch):
    from route_arena import arena
    from route_arena.providers import Completion

    modes = iter(("live", "mock"))

    def complete(model, *args, **kwargs):
        return Completion(model, "sample", 100, next(modes))

    monkeypatch.setattr(arena, "complete", complete)
    result = arena.run_arena("hello")
    assert result.mode == "mixed"
