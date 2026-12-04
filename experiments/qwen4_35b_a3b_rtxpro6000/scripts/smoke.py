#!/usr/bin/env python3
"""Smoke checks for an SGLang Qwen4-35B-A3B server: chat, reasoning, tool calls."""

import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8098/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


def chat(body):
    body = {"model": MODEL, "temperature": 0, **body}
    req = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.load(r)
    return data, time.perf_counter() - t0


def effort_kwargs(effort):
    return {"chat_template_kwargs": {"reasoning_effort": effort}}


results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


d, s = chat({"messages": [{"role": "user", "content": "What is 17*23? Reply with only the number."}],
             "max_tokens": 32, **effort_kwargs("off")})
m = d["choices"][0]["message"]
check("thinking-off arithmetic", (m.get("content") or "").strip() == "391",
      f"{m.get('content')!r} reasoning={len(m.get('reasoning_content') or '')} {s:.1f}s")

d, s = chat({"messages": [{"role": "user", "content": "How many r letters are in 'strawberry'? End with the number alone."}],
             "max_tokens": 4096, **effort_kwargs("high")})
m = d["choices"][0]["message"]
check("high reasoning", "3" in (m.get("content") or "")[-20:] and bool(m.get("reasoning_content")),
      f"content={(m.get('content') or '')[-60:]!r} reasoning_chars={len(m.get('reasoning_content') or '')} "
      f"tokens={d['usage'].get('completion_tokens')} {s:.1f}s")

for effort in ("off", "high"):
    msgs = [{"role": "user", "content": "What's the weather in Paris in celsius?"}]
    d, s = chat({"messages": msgs, "tools": TOOLS, "max_tokens": 4096, **effort_kwargs(effort)})
    m = d["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    ok = len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    args = {}
    if ok:
        args = json.loads(calls[0]["function"]["arguments"])
        ok = "paris" in args.get("city", "").lower()
    check(f"tool call ({effort})", ok,
          f"calls={[(c['function']['name'], c['function']['arguments']) for c in calls]} "
          f"finish={d['choices'][0].get('finish_reason')} content={(m.get('content') or '')[:80]!r} {s:.1f}s")
    if not ok:
        continue
    msgs += [
        {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"temp_c": 14, "sky": "overcast"})},
    ]
    d, s = chat({"messages": msgs, "tools": TOOLS, "max_tokens": 4096, **effort_kwargs(effort)})
    m = d["choices"][0]["message"]
    check(f"tool result follow-up ({effort})", "14" in (m.get("content") or ""),
          f"{(m.get('content') or '')[:120]!r} {s:.1f}s")

msgs = [{"role": "user", "content": "Read both src/a.py and src/b.py, in parallel if you can."}]
d, s = chat({"messages": msgs, "tools": TOOLS, "max_tokens": 4096, **effort_kwargs("off")})
calls = d["choices"][0]["message"].get("tool_calls") or []
paths = sorted(json.loads(c["function"]["arguments"]).get("path", "") for c in calls)
check("parallel tool calls", paths == ["src/a.py", "src/b.py"], f"{paths} {s:.1f}s")

print(f"{sum(results)}/{len(results)} passed")
