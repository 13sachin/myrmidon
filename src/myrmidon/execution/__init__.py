"""Recorded single-step execution. Loading it loads every engine's adapter, so what an engine
registers when it loads — the collectors of its jobs, the roles of its files — is in place
for a Python caller as for a tool's."""

from myrmidon.engines.registry import adapters

adapters()
