"""Bind the installed Pi RPC client to one metered Chat Completions route."""

import json
import re
import shutil
import subprocess
from pathlib import Path

from myrmidon.errors import ConfigError
from myrmidon.orchestration.roles import ROLE_SECONDS
from myrmidon.server.endpoints import Endpoint
from myrmidon.server.launch import LaunchError, client_binary
from myrmidon.server.supervisor import SupervisedRunner


class Pi:
    """The npm CLI, its Node runtime and the two assignment scripts."""

    def __init__(self, series: str):
        try:
            binary = Path(client_binary("pi")).absolute()
            cli = binary.resolve(strict=True)
            package = cli.parents[2]
            manifest = package / "package.json"
            info = json.loads(manifest.read_text())
            self.version = info["version"]
            if (info["name"] != "@earendil-works/pi-coding-agent"
                    or cli != package / "dist/bundle/cli.js"
                    or not re.fullmatch(re.escape(series) + r"\.\d+", self.version)
                    or series != "1.4"):
                raise ConfigError(f"Pi {self.version} does not match the qualified "
                                  f"series 1.4 and [session] pi_series = {series!r}.")
            node = binary.with_name("node")
            if not node.is_file():
                node = Path(shutil.which("node") or "node").resolve(strict=True)
            # Some Node distributions link private libraries outside /lib.
            linked = subprocess.check_output(
                ["/usr/bin/ldd", node], text=True, env={}, stderr=subprocess.DEVNULL, timeout=5)
        except (LaunchError, OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError):
            raise ConfigError("Install the Pi 1.4 npm CLI and Node, then set MYRMIDON_PI_BIN "
                              "or put pi on PATH.") from None
        libraries = [Path(line.split()[2]).resolve() for line in linked.splitlines()
                     if " => /" in line]
        adapter = Path(__file__).with_name("assignment.mjs")
        self.argv = [str(node), "--openssl-config=/dev/null", str(adapter), str(cli), self.version]
        self.runtime = (adapter, adapter.with_name("transport.mjs"), manifest, cli.parent,
                        Path("/dev/null"), *libraries)

    def runner(self, endpoint: Endpoint) -> SupervisedRunner:
        window, output = endpoint.context_window, endpoint.max_output_tokens
        if endpoint.api != "openai-completions" or not window or not output:
            raise ConfigError("Pi requires a named Chat Completions endpoint with "
                              "context_window and max_output_tokens.")

        def bound(data):
            # Reserve the provider's entire enforced input window, even for
            # images and cache hits. Never trust a client-supplied output cap.
            if data.get("max_tokens") != output:
                raise ValueError
            return window

        return SupervisedRunner([*self.argv, str(window), str(output)], runtime=self.runtime,
                                base=endpoint.api_base, key=endpoint.key(), input_bound=bound,
                                timeout=ROLE_SECONDS)
