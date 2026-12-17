#!/usr/bin/env python3
"""Live multi-turn tool-call + verbatim copy-context check for nefon-serve."""
import json, sys, urllib.request, random

URL = "http://127.0.0.1:1234/v1/chat/completions"

def post(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

def tool_turn(idx, needle_ctx):
    body = {
        "model": "swift-qwen4-35b-a3b-uncensored-heretic-exl3-4.08bpw",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that uses tools."},
            {"role": "user", "content": "Please use the lookup tool on the id 'ALPHA-42' and then tell me the result."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_record",
                "description": "Look up a record by its id.",
                "parameters": {"type": "object",
                               "properties": {"id": {"type": "string"}},
                               "required": ["id"]},
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
    }
    r = post(body)
    msg = r["choices"][0]["message"]
    tc = msg.get("tool_calls") or []
    print(f"[tool turn {idx}] finish={r['choices'][0]['finish_reason']} tool_calls={len(tc)}")
    ok = False
    for c in tc:
        args = c["function"]["arguments"]
        print(f"   -> {c['function']['name']}({args})")
        try:
            j = json.loads(args)
            ok = (c["function"]["name"] == "lookup_record" and j.get("id") == "ALPHA-42")
        except Exception as e:
            print("   !! invalid JSON args:", e)
    # follow-up turn
    follow = list(body["messages"])
    if tc:
        follow.append({"role": "assistant", "content": msg.get("content") or "",
                       "tool_calls": tc})
        follow.append({"role": "tool", "tool_call_id": tc[0]["id"],
                       "content": "record ALPHA-42 -> " + needle_ctx})
    else:
        follow.append({"role": "assistant", "content": msg.get("content") or ""})
    follow.append({"role": "user", "content": "Now repeat the record value verbatim."})
    body2 = dict(body); body2["messages"] = follow
    r2 = post(body2)
    txt = r2["choices"][0]["message"]["content"] or ""
    print(f"[follow-up {idx}] contains needle: {needle_ctx in txt} | {txt[:160]!r}")
    return ok, needle_ctx in txt

def copy_turn(idx, needle):
    filler = " ".join(f"filler-{random.randint(1000,9999)}" for _ in range(4000))
    body = {
        "model": "swift-qwen4-35b-a3b-uncensored-heretic-exl3-4.08bpw",
        "messages": [{"role": "user",
                      "content": f"{filler}\n\nRemember this exact string: {needle}\n\n{filler}\n\nWhat is the exact string I asked you to remember? Answer with the string only."}],
        "max_tokens": 128,
        "temperature": 0.0,
    }
    r = post(body)
    txt = r["choices"][0]["message"]["content"] or ""
    hit = needle in txt
    print(f"[copy {idx}] needle={needle!r} verbatim={hit} | {txt[:120]!r}")
    return hit

if __name__ == "__main__":
    random.seed(7)
    ok1, ok2 = tool_turn(1, "VIOLET-77")
    ok3 = copy_turn(1, "VIOLET-77")
    print("\nRESULT tool_call_valid=%s followup_ok=%s copy_verbatim=%s" % (ok1, ok2, ok3))
    sys.exit(0 if (ok1 and ok2 and ok3) else 1)
