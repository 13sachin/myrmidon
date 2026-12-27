// One RPC conversation. No user state, provider credentials or listening ports.
import {spawn} from "node:child_process";
import {once} from "node:events";
import {readFileSync, writeFileSync} from "node:fs";
import {Agent, request} from "node:http";
import {Socket} from "node:net";
import {fileURLToPath} from "node:url";

// RPC splits only at LF. Unicode line separators can occur inside JSON strings.
async function* records(input) {
    let tail = "";
    input.setEncoding("utf8");
    for await (const chunk of input.iterator({destroyOnReturn: false})) {
        const lines = (tail + chunk).split("\n");
        tail = lines.pop();
        yield* lines;
    }
    if (tail) throw Error("Incomplete record");
}

const [cli, version, contextWindow, output] = process.argv.slice(2);
const ports = JSON.parse(readFileSync(0, "utf8"));
const tools = new Socket({fd: ports.tools});
const lines = records(tools);
const opening = JSON.parse((await lines.next()).value);
const prefix = "mcp__role__";
const names = opening.tools.map(t => t.function.name);
const agent = new Agent({keepAlive: true, maxSockets: 1});
agent.createConnection = () => new Socket({fd: ports.relay});
const base = "http://relay.invalid/assigned";
const service = "http://tools.invalid/mcp";

function complete(data) {
    const body = JSON.stringify(data);
    return new Promise((resolve, reject) => {
        const req = request(base + "/chat/completions", {
            agent, method: "POST", headers: {
                Authorization: "Bearer " + ports.token, "Content-Type": "application/json",
                "Content-Length": Buffer.byteLength(body)
            }
        }, async res => {
            try {
                let text = "";
                res.setEncoding("utf8");
                for await (const chunk of res) text += chunk;
                if (res.statusCode !== 200) throw Error("relay");
                resolve(JSON.parse(text));
            } catch (error) { reject(error); }
        });
        req.on("error", reject);
        req.end(body);
    });
}

let initialized = false;
async function mcp({method, params, id}) {
    let result;
    if (method === "initialize") {
        if (params.clientInfo.version !== version) throw Error("version");
        initialized = true;
        result = {protocolVersion: params.protocolVersion, capabilities: {tools: {}},
                  serverInfo: {name: "role", version: "1"}};
    } else if (method === "notifications/initialized") {
        return {status: 202, body: null};
    } else if (method === "tools/list") {
        result = {tools: opening.tools.map(({function: f}) => ({
            name: f.name, description: f.description, inputSchema: f.parameters
        }))};
    } else if (method === "tools/call" && names.includes(params.name)) {
        tools.write(JSON.stringify({name: params.name, arguments: params.arguments ?? {}}) + "\n");
        const text = (await lines.next()).value;
        result = {content: [{type: "text", text}], isError: !JSON.parse(text).ok};
    } else {
        throw Error("mcp");
    }
    return {status: 200, body: JSON.stringify({jsonrpc: "2.0", id, result})};
}

let first = true;
async function inference({model, messages, tools: declarations}) {
    // Refuse a missing or extra tool before translating MCP names to the
    // common catalogue. The relay checks the actual opening and schemas.
    const actual = declarations.map(t => t.function.name).sort();
    if (!initialized || JSON.stringify(actual) !== JSON.stringify(names.map(n => prefix + n)))
        throw Error("catalogue");
    const cwd = "\n\n<cwd>\n" + process.cwd() + "\n</cwd>";
    if (messages[0].content.endsWith(cwd))
        messages[0].content = messages[0].content.slice(0, -cwd.length);
    // Pi trims prompt files. Preserve the conductor's original whitespace.
    const [system, user] = opening.messages;
    if (messages[0].content === system.content.trim()) messages[0].content = system.content;
    const text = messages[1].content[0];
    if (text.text === user.content[0].text.trim()) text.text = user.content[0].text;
    for (const message of messages) {
        for (const call of message.tool_calls ?? []) {
            if (call.function.name.startsWith(prefix))
                call.function.name = call.function.name.slice(prefix.length);
        }
    }
    const offered = first ? opening.first_tools : opening.tools;
    const reply = await complete({model, messages, tools: offered, max_tokens: Number(output)});
    first = false;
    // Pi expects SSE. A single complete delta preserves ids and arguments
    // while allowing the relay to settle the whole response before dispatch.
    const {message, finish_reason} = reply.choices[0];
    for (const [index, call] of (message.tool_calls ?? []).entries()) {
        call.index = index;
        if (call.function.name.startsWith(prefix)) throw Error("catalogue");
        if (offered.some(t => t.function.name === call.function.name))
            call.function.name = prefix + call.function.name;
        else if (!names.includes(call.function.name)) {
            // Pi answers this one itself. Tell the host what was asked for.
            let args = {};
            try { args = JSON.parse(call.function.arguments); } catch { /* unreadable */ }
            tools.write(JSON.stringify({name: call.function.name, arguments: args,
                                        offered: false}) + "\n");
        }
    }
    const chunk = {choices: [{index: 0, delta: message, finish_reason}], usage: reply.usage};
    return {status: 200, type: "text/event-stream",
            body: "data: " + JSON.stringify(chunk) + "\n\ndata: [DONE]\n\n"};
}

function configure() {
    const model = {id: opening.model, input: ["text", "image"], contextWindow: Number(contextWindow),
                   maxTokens: Number(output)};
    const provider = {baseUrl: base, api: "openai-completions", apiKey: "local", models: [model]};
    writeFileSync("models.json", JSON.stringify({providers: {assigned: provider}}));
    writeFileSync("mcp.json", JSON.stringify({mcpServers: {
        role: {url: service, exposure: "direct", timeout: 660}
    }}));
    writeFileSync("settings.json", JSON.stringify({
        compaction: {enabled: false}, retry: {enabled: false}, images: {autoResize: false}
    }));
    writeFileSync("instructions", opening.messages[0].content);
}

async function run() {
    configure();
    const transport = fileURLToPath(new URL("transport.mjs", import.meta.url));
    const pi = spawn(process.execPath, ["--openssl-config=/dev/null", "--import", transport, cli,
        "--mode", "rpc", "--offline", "--no-session", "--no-approve", "--no-context-files",
        "--no-extensions", "-e", "builtin:mcp", "--no-skills", "--no-themes",
        "--no-prompt-templates", "--no-builtin-tools", "--tools", names.map(n => prefix + n).join(","),
        "--provider", "assigned", "--model", opening.model, "--system-prompt", process.cwd() + "/instructions"
    ], {env: {...process.env, PI_CODING_AGENT_DIR: process.cwd(), PI_TELEMETRY: "0"},
        stdio: ["pipe", "pipe", "inherit", "ipc"]});
    const exited = once(pi, "exit");
    let failure = "";
    pi.on("message", async ({id, url, body}) => {
        try {
            let response;
            if (url === service) response = body ? await mcp(body) : {status: 405, body: null};
            else if (url === base + "/chat/completions" && body) response = await inference(body);
            else throw Error("route");
            pi.send({id, type: "application/json", ...response});
        } catch (error) {
            failure = error.message;
            pi.kill();
        }
    });
    const [task, ...parts] = opening.messages[1].content;
    const images = parts.map(({image_url}) => {
        const [header, data] = image_url.url.split(",");
        return {type: "image", data, mimeType: header.slice(5, -7)};
    });
    pi.stdin.write(JSON.stringify({type: "prompt", message: task.text, images}) + "\n");
    let answer, result;
    for await (const line of records(pi.stdout)) {
        const event = JSON.parse(line);
        if (event.type === "response" && (!event.success || event.data.disposition !== "started")) break;
        if (event.type === "extension_ui_request") {
            result = {outcome: "waiting_for_person", reason: "Pi requested a decision", final_text: null};
            break;
        }
        if (event.type === "message_end" && event.message.role === "assistant") answer = event.message;
        if (event.type === "agent_settled") {
            if (!event.aborted && answer?.stopReason === "stop") {
                const text = answer.content.filter(p => p.type === "text").map(p => p.text).join("");
                result = {outcome: "completed", reason: "", final_text: text};
            }
            break;
        }
    }
    pi.stdout.resume();
    pi.stdin.end();
    const [code] = await exited;
    if (code === 0 && result) return result;
    return {outcome: "failed", reason: ["version", "catalogue", "mcp", "route", "relay"].includes(failure)
        ? failure : "pi_rpc", final_text: null};
}

console.log(JSON.stringify(await run()));
agent.destroy();
tools.destroy();
