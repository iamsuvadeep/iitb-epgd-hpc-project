# ruff: noqa
"""vLLM-like burst SSE server: one 'engine step' every STEP_MS emits one chunk to every active stream."""
import asyncio, json, sys, time
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

STEP = float(sys.argv[2]) / 1000
NTOK = 70
subs: set = set()

async def ticker():
    while True:
        await asyncio.sleep(STEP)
        for q in list(subs):
            q.put_nowait(1)

def chunk(text, fr=None):
    obj = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
           "choices": [{"index": 0, "delta": {"content": text} if text is not None else {}, "finish_reason": fr}]}
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()

async def chat(request):
    await request.body()
    async def gen():
        q = asyncio.Queue(); subs.add(q)
        try:
            yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
            for k in range(NTOK):
                await q.get()
                yield chunk("नमस्ते ")
            yield chunk(None, "stop"); yield b"data: [DONE]\n\n"
        finally:
            subs.discard(q)
    return StreamingResponse(gen(), media_type="text/event-stream")

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app):
    t = asyncio.create_task(ticker())
    yield
    t.cancel()

app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])], lifespan=lifespan)
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning", access_log=False)
