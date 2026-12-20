"""Run the installed client's offline conformance checks from a source checkout."""

import argparse
import sys
from pathlib import Path

import pytest

from myrmidon.client_registry import REGISTRY

ATTACHMENT = "test_pi_rpc_tool_and_terminal_outcomes"
PROBES = {
    "pi": {
        ATTACHMENT: "MCP discovery, tool call and terminal result",
        "test_pi_cannot_use_builtin_tools_or_bypass_the_assignment": "exclusive access",
        "test_pi_rejects_an_unqualified_route_before_inference": "version and endpoint admission",
        "test_pi_changes_only_the_model_and_holds_the_full_window": "bounded inference and images",
        "test_isolated_process_and_descendants": "supervisor decision, crash and timeout handling",
        "test_stop_reaps_a_hung_conversation": "supervisor cancellation and descendant cleanup",
        "test_pi_workflow_matches_recorded_study": (
            "unattended roles, relay usage, transcript, approval stop and fresh resume"),
    },
}


class Evidence:
    def __init__(self):
        self.passed = set()
        self.missing = set()

    def pytest_runtest_logreport(self, report):
        test = report.nodeid.split("::")[-1].split("[")[0]
        if not report.passed:
            self.missing.add(test)
        elif report.when == "call":
            self.passed.add(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=sorted(REGISTRY))
    client = parser.parse_args().client
    probes = PROBES.get(client)
    if not probes:
        print(f"{client} unverified. No installed-client probes for this client.")
        return 1
    suite = Path(__file__).resolve().parents[1] / "tests/workflow/test_supervised.py"
    evidence = Evidence()
    status = pytest.main(["-q", "-rs", *(f"{suite}::{name}" for name in probes)],
                         plugins=[evidence])
    passed = evidence.passed - evidence.missing
    for name, fact in probes.items():
        print(f"  {'pass' if name in passed else 'unverified'}  {fact}")
    level = "unverified"
    if ATTACHMENT in passed:
        level = "attached"
    if not status and passed == probes.keys():
        level = "conducted"
    print(f"{client} {level}. Benchmark evidence for retries, compaction and live usage is absent.")
    return int(level != "conducted")


if __name__ == "__main__":
    sys.exit(main())
