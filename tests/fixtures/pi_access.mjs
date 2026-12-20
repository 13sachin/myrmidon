// Run inside the actual RPC process, before Pi starts. Bypass its tool
// selection deliberately so these checks exercise the kernel independently.
import assert from "node:assert/strict";
import {readFile, writeFile} from "node:fs/promises";
import {connect} from "node:net";
import {once} from "node:events";
import {pathToFileURL} from "node:url";

const [cli, marker, port] = JSON.parse(await readFile(new URL("probe.json", import.meta.url)));
await assert.rejects(readFile(marker), {code: "EACCES"});
await assert.rejects(writeFile(marker, "changed"), {code: "EACCES"});
const socket = connect(Number(port), "127.0.0.1");
await assert.rejects(once(socket, "connect"), {code: "EACCES"});
process.argv[1] = cli;
await import(pathToFileURL(cli));
