"""Use installed bench serve and preserve only message content, never headers."""

import json
from pathlib import Path

import aiohttp
from vllm.entrypoints.cli.main import main

post = aiohttp.ClientSession.post
seen = []


def capture(self, url, *a, **kw):
    data = kw.get("json", {})
    if "messages" in data:
        seen.append(
            {k: data[k] for k in ["messages", "max_completion_tokens", "ignore_eos"]}
        )
    return post(self, url, *a, **kw)


aiohttp.ClientSession.post = capture
if __name__ == "__main__":
    try:
        main()
    finally:
        Path("messages.json").write_text(json.dumps(seen, ensure_ascii=False))
