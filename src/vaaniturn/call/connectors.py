"""Connectors: how VaaniTurn talks to the voice agent under test.

Every connector exchanges 20 ms frames of 8 kHz mono float audio with the
runner. Two kinds are built in:

- ``LoopbackConnector``: an in-process agent (see loopback.py). No network,
  runs faster than real time, used for tests and for checking the scorer.
- ``WebSocketConnector``: a real agent reached over a WebSocket, real time.
  Two wire formats:
    * ``twilio``: the Twilio Media Streams protocol (JSON messages carrying
      base64 8 kHz mu-law). Most voice-agent stacks accept phone calls this
      way, including Pipecat (FastAPIWebsocketTransport + TwilioFrameSerializer),
      so VaaniTurn can stand in for the phone network without a phone number.
      Handles the agent's `clear` (flush audio, i.e. the agent stopped talking
      because it was interrupted) and echoes `mark` messages once the audio
      before them has been played, as Twilio does.
    * ``raw``: binary 16-bit PCM frames at a chosen sample rate, plus an
      optional JSON {"event": "clear"} text message.

A LiveKit connector is planned (it joins a room as a participant); it needs the
`livekit` SDK and a LiveKit server, so it will live behind an optional extra.
"""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .. import audio
from ..phoneline.codecs import ulaw_decode, ulaw_encode

SR = 8000
FRAME = 160


@dataclass
class Incoming:
    """What arrived from the agent during one tick."""

    audio: list[np.ndarray] = field(default_factory=list)   # 8 kHz float chunks, any length
    clear: bool = False                                      # agent asked to flush its queued audio
    marks: list[str] = field(default_factory=list)           # mark names, placed after the audio received before them
    closed: bool = False


class Connector(Protocol):
    realtime: bool

    async def open(self) -> None: ...
    async def tick(self, uplink: np.ndarray) -> Incoming: ...
    async def mark_played(self, name: str) -> None: ...
    async def close(self) -> None: ...


# ------------------------------------------------------------------ loopback --

class LoopbackConnector:
    realtime = False

    def __init__(self, agent):
        self.agent = agent

    async def open(self) -> None:
        self.agent.reset()

    async def tick(self, uplink: np.ndarray) -> Incoming:
        out, clear = self.agent.step(uplink)
        return Incoming(audio=[out] if out is not None else [], clear=clear)

    async def mark_played(self, name: str) -> None:
        pass

    async def close(self) -> None:
        pass


# ----------------------------------------------------------------- websocket --

class WebSocketConnector:
    realtime = True

    def __init__(self, url: str, protocol: str = "twilio", sample_rate: int = 8000,
                 headers: dict[str, str] | None = None, custom_parameters: dict[str, str] | None = None):
        if protocol not in {"twilio", "raw"}:
            raise ValueError("protocol must be 'twilio' or 'raw'")
        if protocol == "twilio" and sample_rate != 8000:
            raise ValueError("Twilio media streams are 8 kHz mu-law")
        self.url = url
        self.protocol = protocol
        self.sample_rate = sample_rate
        self.headers = headers or {}
        self.custom_parameters = custom_parameters or {}
        self.stream_sid = "MZ" + uuid.uuid4().hex
        self.call_sid = "CA" + uuid.uuid4().hex
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._chunk = 0
        self._ms = 0
        self._closed = False

    async def open(self) -> None:
        import websockets

        self._ws = await websockets.connect(self.url, additional_headers=self.headers or None, max_size=None)
        if self.protocol == "twilio":
            await self._ws.send(json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}))
            await self._ws.send(json.dumps({
                "event": "start", "sequenceNumber": "1", "streamSid": self.stream_sid,
                "start": {"streamSid": self.stream_sid, "callSid": self.call_sid, "accountSid": "AC" + "0" * 32,
                          "tracks": ["inbound"], "customParameters": self.custom_parameters,
                          "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}},
            }))
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for msg in self._ws:
                await self._inbox.put(msg)
        except Exception:
            pass
        finally:
            self._closed = True

    async def tick(self, uplink: np.ndarray) -> Incoming:
        await self._send_audio(uplink)
        inc = Incoming(closed=self._closed and self._inbox.empty())
        while not self._inbox.empty():
            self._parse(self._inbox.get_nowait(), inc)
        return inc

    async def _send_audio(self, frame: np.ndarray) -> None:
        if self._closed:
            return
        self._chunk += 1
        self._ms += 20
        try:
            if self.protocol == "twilio":
                payload = base64.b64encode(ulaw_encode(audio.to_int16(frame)).tobytes()).decode()
                await self._ws.send(json.dumps({
                    "event": "media", "sequenceNumber": str(self._chunk + 1), "streamSid": self.stream_sid,
                    "media": {"track": "inbound", "chunk": str(self._chunk), "timestamp": str(self._ms),
                              "payload": payload}}))
            else:
                x = audio.resample(frame, SR, self.sample_rate) if self.sample_rate != SR else frame
                await self._ws.send(audio.to_int16(x).tobytes())
        except Exception:
            self._closed = True

    def _parse(self, msg, inc: Incoming) -> None:
        if isinstance(msg, bytes):
            if self.protocol == "raw":
                x = audio.from_int16(np.frombuffer(msg, dtype="<i2"))
                inc.audio.append(audio.resample(x, self.sample_rate, SR) if self.sample_rate != SR else x)
            return
        try:
            data = json.loads(msg)
        except json.JSONDecodeError:
            return
        event = data.get("event")
        if event == "media" and "media" in data:
            raw = np.frombuffer(base64.b64decode(data["media"]["payload"]), dtype=np.uint8)
            inc.audio.append(audio.from_int16(ulaw_decode(raw)))
        elif event == "clear":
            inc.clear = True
            inc.audio.clear()
        elif event == "mark":
            inc.marks.append(data.get("mark", {}).get("name", ""))

    async def mark_played(self, name: str) -> None:
        if self.protocol == "twilio" and not self._closed:
            await self._ws.send(json.dumps({"event": "mark", "streamSid": self.stream_sid,
                                            "sequenceNumber": str(self._chunk + 1), "mark": {"name": name}}))

    async def close(self) -> None:
        if self._ws is not None:
            try:
                if self.protocol == "twilio":
                    await self._ws.send(json.dumps({"event": "stop", "streamSid": self.stream_sid,
                                                    "stop": {"callSid": self.call_sid}}))
                await self._ws.close()
            except Exception:
                pass
        if self._reader:
            self._reader.cancel()
