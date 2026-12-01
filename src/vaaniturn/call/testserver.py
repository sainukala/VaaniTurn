"""A local voice agent that speaks the Twilio Media Streams protocol, for checking a set-up end to end.

    python -m vaaniturn.call.testserver --port 8765 --habits careful
    vaaniturn call kyc_address --ws ws://localhost:8765 --protocol twilio

It hosts a LoopbackAgent (see loopback.py): it decides when to talk and when to
stop exactly like the in-process one, but over a real WebSocket in real time, and
it sends `clear` when it is interrupted, as real Twilio-connected agents do.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json

import numpy as np

from .. import audio
from ..phoneline.codecs import ulaw_decode, ulaw_encode
from .loopback import LoopbackAgent


async def handle(ws, habits: str, seed: int) -> None:
    import websockets

    try:
        await _handle(ws, habits, seed)
    except websockets.exceptions.ConnectionClosed:
        pass


async def _handle(ws, habits: str, seed: int) -> None:
    agent = LoopbackAgent(habits, seed=seed)
    stream_sid = None
    async for msg in ws:
        data = json.loads(msg)
        ev = data.get("event")
        if ev == "start":
            stream_sid = data["start"]["streamSid"]
        elif ev == "media":
            x = audio.from_int16(ulaw_decode(np.frombuffer(base64.b64decode(data["media"]["payload"]), np.uint8)))
            out, clear = agent.step(x)
            if clear:
                await ws.send(json.dumps({"event": "clear", "streamSid": stream_sid}))
            if out is not None:
                payload = base64.b64encode(ulaw_encode(audio.to_int16(out)).tobytes()).decode()
                await ws.send(json.dumps({"event": "media", "streamSid": stream_sid, "media": {"payload": payload}}))
        elif ev == "stop":
            break


async def serve(port: int, habits: str, seed: int = 0, ready: asyncio.Event | None = None,
                stop: asyncio.Event | None = None) -> None:
    import websockets

    async with websockets.serve(lambda ws: handle(ws, habits, seed), "127.0.0.1", port):
        if ready:
            ready.set()
        await (stop.wait() if stop else asyncio.Future())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--habits", default="careful", choices=["naive", "careful", "stubborn"])
    args = p.parse_args()
    print(f"test agent ({args.habits}) on ws://127.0.0.1:{args.port}")
    asyncio.run(serve(args.port, args.habits))


if __name__ == "__main__":
    main()
