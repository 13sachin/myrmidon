"""The part of ``codex app-server`` an assignment uses, over the same stdio and HTTP."""

import http.client
import json
import os
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

mode, *paths = sys.argv[1:]
home = Path(os.environ["CODEX_HOME"])
provider = tomllib.loads((home / "config.toml").read_text())["model_providers"]["myrmidon"]


def send(**message):
    print(json.dumps(message), flush=True)


def infer(body):
    base = urlsplit(provider["base_url"])
    http_ = http.client.HTTPConnection(base.hostname, base.port)
    http_.request("POST", base.path + "/responses", json.dumps(body), {
        "Authorization": "Bearer " + os.environ[provider["env_key"]]})
    response = http_.getresponse()
    text = response.read().decode()
    if response.status != 200:
        raise OSError(text)
    events = [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]
    if events[-1]["type"] != "response.completed":
        raise OSError("stream ended early")
    return [e["item"] for e in events if e["type"] == "response.output_item.done"]


def tool_output(item, tools, serial):
    if item["name"] not in tools:
        return f"unsupported call: {item['name']}"
    send(id=serial, method="item/tool/call", params={
        "tool": item["name"], "arguments": json.loads(item["arguments"])})
    result = json.loads(sys.stdin.readline())["result"]
    return result["contentItems"][0]["text"]


def probe():
    denied = []
    for path in paths:
        try:
            Path(path).read_bytes()
        except PermissionError:
            denied.append(path)
    try:
        http.client.HTTPConnection("127.0.0.1", 1).connect()
    except PermissionError:
        denied.append("tcp")
    raise OSError(json.dumps({"denied": denied, "env": sorted(os.environ)}))


def turn(thread, given):
    tools = [{"type": "function", "name": t["name"], "description": t["description"],
              "parameters": {"type": "object"}} for t in thread["dynamicTools"]]
    if mode == "extra_tool":
        tools.append({"type": "function", "name": "shell", "parameters": {}})
    if mode == "probe":
        probe()
    task, *images = given["input"]
    items = [{"type": "message", "role": "developer", "content": [
                {"type": "input_text", "text": thread["baseInstructions"]}]},
             {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": task["text"]},
                *({"type": "input_image", "image_url": i["url"]} for i in images)]}]
    names = [t["name"] for t in tools]
    while True:
        reply = infer({"model": thread["model"], "store": False, "stream": True,
                       "reasoning": {"effort": given["effort"]}, "input": [
            {"type": "additional_tools", "tools": [
                {"type": "namespace", "name": "functions", "tools": tools}]}, *items]})
        if mode == "crash":
            os._exit(1)
        items += reply
        calls = [item for item in reply if item["type"].endswith("_call")]
        if not calls:
            return
        for item in calls:
            items.append({"type": item["type"] + "_output", "call_id": item["call_id"],
                          "output": tool_output(item, names, len(items))})


for line in sys.stdin:
    message = json.loads(line)
    method, params = message["method"], message.get("params")
    if method == "initialized":
        continue
    if method == "thread/start":
        thread = params
    send(id=message["id"], result={"thread": {"id": "t"}, "turn": {"id": "u"}})
    if method == "turn/start":
        end = {"status": "completed", "error": None}
        try:
            turn(thread, params)
        except OSError as exc:
            end = {"status": "failed", "error": {"message": str(exc)}}
        send(method="turn/completed", params={"turn": end})
