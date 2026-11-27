"""Explicit measured client limits reach the MCP delivery boundary."""


import pytest
from typer.testing import CliRunner

from myrmidon.cli import app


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
