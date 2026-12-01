"""LiveKit connector: the caller joins a LiveKit room as a participant, like a phone caller would via SIP.

    pip install -e '.[livekit]'
    vaaniturn call emi_reminder --livekit ws://localhost:7880 --room test-room

Most LiveKit agents are dispatched into a room when a participant joins; VaaniTurn
publishes its uplink as a microphone track and listens to the first remote audio
track (the agent). LiveKit has no `clear` message, so the scorer judges stopping
from the agent's voiced audio (marked approximate in the results).

Tokens: pass one with --token, or set LIVEKIT_API_KEY and LIVEKIT_API_SECRET and
VaaniTurn mints a short-lived token for itself (the local `livekit-server --dev`
uses devkey / secret).
"""

from __future__ import annotations

import asyncio
import os
from datetime import timedelta

import numpy as np

from .. import audio
from .connectors import Incoming

SR = 8000
LK_SR = 48000


class LiveKitConnector:
    realtime = True

    def __init__(self, url: str, room: str = "vaaniturn", token: str | None = None,
                 identity: str = "vaaniturn-caller", agent_identity: str | None = None):
        self.url = url
        self.room_name = room
        self.token = token
        self.identity = identity
        self.agent_identity = agent_identity
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._closed = False

    def _mint(self) -> str:
        from livekit import api

        key, secret = os.environ.get("LIVEKIT_API_KEY"), os.environ.get("LIVEKIT_API_SECRET")
        if not (key and secret):
            raise RuntimeError("give a LiveKit token, or set LIVEKIT_API_KEY and LIVEKIT_API_SECRET")
        return (api.AccessToken(key, secret).with_identity(self.identity).with_name("VaaniTurn caller")
                .with_grants(api.VideoGrants(room_join=True, room=self.room_name))
                .with_ttl(timedelta(hours=1)).to_jwt())

    async def open(self) -> None:
        from livekit import rtc

        self.rtc = rtc
        self.room = rtc.Room()

        @self.room.on("track_subscribed")
        def _on_track(track, publication, participant):
            if track.kind != rtc.TrackKind.KIND_AUDIO:
                return
            if self.agent_identity and participant.identity != self.agent_identity:
                return
            self._tasks.append(asyncio.ensure_future(self._read(track)))

        @self.room.on("disconnected")
        def _gone(*_):
            self._closed = True

        await self.room.connect(self.url, self.token or self._mint())
        self.source = rtc.AudioSource(LK_SR, 1)
        track = rtc.LocalAudioTrack.create_audio_track("caller-mic", self.source)
        await self.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))

    async def _read(self, track) -> None:
        stream = self.rtc.AudioStream(track, sample_rate=SR, num_channels=1)
        async for ev in stream:
            pcm = np.frombuffer(ev.frame.data, dtype=np.int16)
            await self._inbox.put(audio.from_int16(pcm))

    async def tick(self, uplink: np.ndarray) -> Incoming:
        x = audio.to_int16(audio.resample(uplink, SR, LK_SR))
        frame = self.rtc.AudioFrame(x.tobytes(), LK_SR, 1, len(x))
        await self.source.capture_frame(frame)
        inc = Incoming(closed=self._closed)
        while not self._inbox.empty():
            inc.audio.append(self._inbox.get_nowait())
        return inc

    async def mark_played(self, name: str) -> None:
        pass

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        try:
            await self.room.disconnect()
        except Exception:
            pass
