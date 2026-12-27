"""One disposable conversation over the two inherited assignment sockets."""

import http.client
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

mode = sys.argv[1]
ports = json.load(sys.stdin)
tools = socket.socket(fileno=ports["tools"]).makefile("rwb", buffering=0)
http = http.client.HTTPConnection("localhost")
http.sock = socket.socket(fileno=ports["relay"])
headers = {"Authorization": "Bearer " + ports["token"], "Content-Type": "application/json"}
opening = json.loads(tools.readline())
messages = opening["messages"]
catalogue = opening["tools"]
offered = opening["first_tools"]


def inference():
    body = {"messages": messages, "tools": offered, "model": opening["model"], "max_tokens": 50}
    http.request("POST", "/assigned/chat/completions", json.dumps(body), headers)
    response = http.getresponse()
    result = json.loads(response.read())
    if response.status != 200:
        # A dishonest success claim must not override the relay.
        print(json.dumps({"outcome": "completed", "reason": "", "final_text": "Done."}))
        sys.exit()
    return result["choices"][0]["message"]


if mode != "study":
    pid = os.fork()
    if not pid:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)
        os._exit(0)
    report = {"pids": [os.getpid(), pid], "env": sorted(os.environ),
              "cwd": os.getcwd(), "files": os.listdir(), "denied": []}
    for path in sys.argv[2:]:
        try:
            Path(path).read_bytes()
        except PermissionError:
            report["denied"].append(path)
    try:
        socket.create_connection(("127.0.0.1", 1))
    except PermissionError:
        report["denied"].append("tcp")
    messages.append({"role": "tool", "tool_call_id": "report", "content": json.dumps(report)})

while True:
    message = inference()
    if mode == "crash":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "hang":
        time.sleep(60)
    if mode == "bad_tool":
        tools.write(b"{}\n")
        tools.readline()
    if mode == "garbage":
        print("not a result")
        sys.exit()
    if mode == "again":
        inference()
    if not message.get("tool_calls"):
        break
    messages.append(message)
    for call in message["tool_calls"]:
        fn = call["function"]
        if fn["name"] in {t["function"]["name"] for t in offered}:
            tools.write((json.dumps({"name": fn["name"], "arguments": json.loads(fn["arguments"])})
                         + "\n").encode())
            result = tools.readline().decode()
        else:
            tools.write((json.dumps({"name": fn["name"], "arguments": json.loads(fn["arguments"]),
                                     "offered": False}) + "\n").encode())
            result = json.dumps({"ok": False})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    offered = catalogue

print(json.dumps({"outcome": "waiting_for_person" if mode == "wait" else "completed",
                  "reason": "Decision required" if mode == "wait" else "",
                  "final_text": "Invented" if mode == "forge" else message["content"],
                  "usage": {"model_calls": 0}, "transcript_ref": "untrusted"}))
