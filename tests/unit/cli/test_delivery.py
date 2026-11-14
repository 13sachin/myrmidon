"""Explicit measured client limits reach the MCP delivery boundary."""

from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from myrmidon.cli import app


@pytest.mark.parametrize('limit,unit', [(20480, 'bytes'), (19660, 'characters')])
def test_serve_passes_explicit_measured_units_to_the_server(ws_ctx, monkeypatch, limit, unit):
    from myrmidon.cli import setup
    from myrmidon.server import mcp_server

    seen = []
    monkeypatch.setattr(setup, 'serve_context', lambda **kwargs: ws_ctx)
    def build(**kwargs):
        seen.append(kwargs['delivery_budget'])
        return SimpleNamespace(run=lambda: None)
    monkeypatch.setattr(mcp_server, 'build_server', build)
    result = CliRunner().invoke(app, ['serve', '--delivery-limit', str(limit),
                                     '--delivery-unit', unit])
    assert result.exit_code == 0, result.output
    assert seen[0].limit == limit and seen[0].unit == unit


@pytest.mark.parametrize('args', [['--delivery-limit', '20000'],
                                  ['--delivery-unit', 'bytes'],
                                  ['--delivery-limit', '0', '--delivery-unit', 'bytes']])
def test_partial_or_invalid_delivery_budget_is_rejected_before_startup(monkeypatch, args):
    from myrmidon.cli import setup

    def unexpected(**kwargs):
        raise AssertionError('invalid budget must not start discovery')
    monkeypatch.setattr(setup, 'serve_context', unexpected)
    result = CliRunner().invoke(app, ['serve', *args])
    assert result.exit_code == 2
    assert 'delivery' in result.output.lower()
