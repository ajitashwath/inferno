import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

import torch
from anyio import CancelScope
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tokenizers.decoders import DecodeStream

from .engine import Engine
from .model import DEFAULT, Model


class Generation(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=32, ge=1)
    single_line: bool = False


def build():
    torch.set_num_threads(int(os.getenv("INFERNO_THREADS", "4")))
    model = Model(
        os.getenv("INFERNO_MODEL", DEFAULT),
        int(os.getenv("INFERNO_BITS", "0")),
        os.getenv("INFERNO_DEVICE", "cpu"),
        os.getenv("INFERNO_BACKEND", "torch"),
        low_memory=os.getenv("INFERNO_LOW_MEMORY") == "1",
    )
    return Engine(
        model,
        batch=int(os.getenv("INFERNO_BATCH", "8")),
        pages=int(os.getenv("INFERNO_PAGES", "128")),
        policy=os.getenv("INFERNO_POLICY", "fifo"),
        draft=int(os.getenv("INFERNO_DRAFT", "0")),
    )


def create_app(factory=build):
    streams = {}

    async def worker(engine, lock, ready):
        while True:
            await ready.wait()
            async with lock:
                try:
                    events = await asyncio.to_thread(engine.step)
                    for req, token in events:
                        streams[req].put_nowait(token)
                    for req in list(streams):
                        if req.done:
                            streams.pop(req).put_nowait(None)
                except Exception as error:
                    logging.getLogger(__name__).exception("Generation step failed")
                    for req in list(streams):
                        engine.cancel(req)
                        streams.pop(req).put_nowait(error)
                if not streams:
                    ready.clear()
            await asyncio.sleep(0)

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = factory()
        app.state.lock = asyncio.Lock()
        app.state.ready = asyncio.Event()
        task = asyncio.create_task(worker(app.state.engine, app.state.lock, app.state.ready))
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    app = FastAPI(lifespan=lifespan)

    @app.post("/generate")
    async def generate(body: Generation):
        engine = app.state.engine
        queue = asyncio.Queue()
        async with app.state.lock:
            try:
                req = engine.submit(body.prompt, body.max_tokens)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            streams[req] = queue
            app.state.ready.set()

        async def stream():
            decoder = DecodeStream(skip_special_tokens=True)
            started = False
            try:
                while (token := await queue.get()) is not None:
                    if isinstance(token, Exception):
                        yield 'data: {"error":"generation failed"}\n\n'
                        return
                    text = decoder.step(engine.model.tokenizer, token) or ""
                    newline = ""
                    if body.single_line:
                        if not started:
                            text = text.lstrip()
                            if not text:
                                continue
                            started = True
                        text, newline, _ = text.replace("\r", "\n").partition("\n")
                        if newline and not text:
                            break
                    yield "data: " + json.dumps({"token": token, "text": text}) + "\n\n"
                    if newline:
                        break
                yield "data: [DONE]\n\n"
            finally:
                with CancelScope(shield=True):
                    async with app.state.lock:
                        if streams.pop(req, None) is not None:
                            engine.cancel(req)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


app = create_app()
