"""Fast (System 1) LLM bridge: the same file queue as jev_bridge.py, answered by a local Ollama
model with thinking OFF and a short answer budget (one JSON object, no reasoning text).

Host side:  python s1_bridge.py <queue_dir> <ollama model>     e.g. qwen3:8b
            a "+think" suffix (qwen3:4b+think) answers with thinking ON and a larger budget, for the
            thinking on/off comparison; the answer format is the same.
"""

import json
import os
import sys
import urllib.error
import urllib.request

import jev_bridge

PROMPT = """You are the storage controller for a CLIO deployment. Read the storage system context and answer every question.

{state}

Questions:
{questions}

Reply with only a JSON object mapping each question id to exactly one listed option key."""


def options_of(q):
    return q.get("options") or q.get("criteria") or q.get("levels")


SOPHIA = os.environ.get("SSC_LLM_URL",  # other ALCF clusters, e.g. .../tara/api/v1/chat/completions
                        "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1/chat/completions")
_tok = [None, 0.0]


def alcf_token():
    """ALCF inference token (alcf-tokens login inference, once); re-read every 10 minutes."""
    import subprocess, time
    if time.time() - _tok[1] > 600:
        _tok[0] = subprocess.run([os.environ.get("ALCF_TOKENS", os.path.expanduser("~/miniconda3/bin/alcf-tokens")),
                                  "get-token", "inference"], capture_output=True, text=True, check=True).stdout.strip()
        _tok[1] = time.time()
    return _tok[0]


def sophia_answer(prompt, model, think):
    """The same prompt to a model hosted on ALCF Sophia (vLLM, OpenAI-style chat API). think: False,
    True ("+think": thinking ON for hybrid models such as Nemotron 3 or Gemma 4, via the chat template),
    or a gpt-oss reasoning level. Returns (content, prompt tokens, output tokens, seconds)."""
    import time
    req = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
           "max_tokens": int(os.environ.get("SSC_THINK_TOKENS", 8192)) if think else 200}
    if isinstance(think, str):                  # gpt-oss reasoning level
        req["reasoning_effort"] = think
    elif think:                                 # hybrid model, thinking ON
        req["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        req["response_format"] = {"type": "json_object"}
        if "gpt-oss" not in model:              # hybrid model, thinking OFF
            req["chat_template_kwargs"] = {"enable_thinking": False}
    for attempt in range(8):
        r = urllib.request.Request(SOPHIA, data=json.dumps(req).encode(), method="POST",
                                   headers={"Content-Type": "application/json",
                                            "Authorization": "Bearer " + alcf_token()})
        t0 = time.time()
        try:
            with urllib.request.urlopen(r, timeout=1800) as f:
                resp = json.loads(f.read().decode())
            break
        except urllib.error.HTTPError as e:          # 429 rate limit / 5xx: back off and retry
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))
        except (urllib.error.URLError, ConnectionError, TimeoutError):   # reset / dropped connection
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))
    u = resp.get("usage") or {}
    return (resp["choices"][0]["message"].get("content") or "", u.get("prompt_tokens"),
            u.get("completion_tokens"), time.time() - t0)


def fast_answer(body, model, url=None):
    url = url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat"
    think = model.endswith("+think")
    model = model.removesuffix("+think")
    for lvl in ("low", "medium", "high"):       # gpt-oss: no thinking-off mode, only reasoning levels
        if model.endswith("+" + lvl):
            think, model = lvl, model.removesuffix("+" + lvl)
    qtext = []
    for q in body["questions"]:
        o = options_of(q)
        opts = "; ".join(f'"{k}": {v}' for k, v in o.items())
        qtext.append(f'- id "{q["id"]}" (choose one of {list(o)}): {q["question"]}\n  options: {opts}')
    prompt = PROMPT.format(state=body["state"], questions="\n".join(qtext))
    if model.startswith("sophia:"):                 # hosted model on ALCF Sophia (GPU)
        content, pt, ot, secs = sophia_answer(prompt, model.removeprefix("sophia:"), think)
        if os.environ.get("SSC_TOKEN_LOG"):
            with open(os.environ["SSC_TOKEN_LOG"], "a") as tl:
                tl.write(json.dumps({"model": model, "think": think, "prompt_tokens": pt,
                                     "output_tokens": ot, "total_s": secs}) + "\n")
        return parse_answers(body, content)
    req = {"model": model, "stream": False, "think": think,
           "messages": [{"role": "user", "content": PROMPT.format(state=body["state"], questions="\n".join(qtext))}],
           "options": {"temperature": 0, "num_ctx": int(os.environ.get("SSC_NUM_CTX", 16384)),  # one size: no reload between modes
                       "num_predict": int(os.environ.get("SSC_THINK_TOKENS", 8192)) if think else 200}}
    if os.environ.get("SSC_NUM_THREAD"):        # CPU-only runs: one thread per pinned core
        req["options"]["num_thread"] = int(os.environ["SSC_NUM_THREAD"])
    if not think:
        req["format"] = "json"      # constrained decoding would cut the thinking off
    r = urllib.request.Request(url, data=json.dumps(req).encode(), method="POST",
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=1800) as f:
        resp = json.loads(f.read().decode())
    content = resp["message"]["content"]
    if os.environ.get("SSC_TOKEN_LOG"):        # tokens and latency per decision (S1 vs S2 cost)
        with open(os.environ["SSC_TOKEN_LOG"], "a") as tl:
            tl.write(json.dumps({"model": model, "think": think,
                                 "prompt_tokens": resp.get("prompt_eval_count"),
                                 "output_tokens": resp.get("eval_count"),
                                 "total_s": (resp.get("total_duration") or 0) / 1e9}) + "\n")
    return parse_answers(body, content)


def parse_answers(body, content):
    try:
        j = json.loads(content[content.index("{"):content.rindex("}") + 1])
    except ValueError:
        j = {}
    answers = []
    for q in body["questions"]:
        v = j.get(q["id"])
        v = str(v).lower() if isinstance(v, bool) else v
        if v in options_of(q):
            answers.append({"id": q["id"], "value": v, "top_probability": 1.0,
                            "distribution": {k: float(k == v) for k in options_of(q)}})
        else:
            answers.append({"id": q["id"], "value": None, "top_probability": 0.0, "distribution": {}})
    return {"results": [{"answers": answers}]}


if __name__ == "__main__":
    jev_bridge.ollama_answer = lambda body, model: fast_answer(body, model)
    jev_bridge.serve(sys.argv[1], "ollama:" + sys.argv[2])
