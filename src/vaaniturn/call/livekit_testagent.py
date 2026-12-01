"""A LoopbackAgent that joins a LiveKit room, for checking the LiveKit connector end to end.

    livekit-server --dev &
    LIVEKIT_API_KEY=devkey LIVEKIT_API_SECRET=secret python -m vaaniturn.call.livekit_testagent ws://localhost:7880 test-room
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import timedelta

import numpy as np

from .. import audio
from .loopback import LoopbackAgent

SR = 8000


async def run(url: str, room_name: str, habits: str = "careful", stop: asyncio.Event | None = None,
              ready: asyncio.Event | None = None) -> None:
    from livekit import api, rtc

    token = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
             .with_identity("test-agent").with_grants(api.VideoGrants(room_join=True, room=room_name))
             .with_ttl(timedelta(hours=1)).to_jwt())
    room = rtc.Room()
    agent = LoopbackAgent(habits)
    source = rtc.AudioSource(SR, 1)
    tasks = []

    async def listen(track):
        buf = np.zeros(0, np.float32)
        async for ev in rtc.AudioStream(track, sample_rate=SR, num_channels=1):   # LiveKit delivers 10 ms frames
            buf = np.concatenate([buf, audio.from_int16(np.frombuffer(ev.frame.data, dtype=np.int16))])
            while len(buf) >= 160:
                x, buf = buf[:160], buf[160:]
                out, _ = agent.step(x)
                frame = out if out is not None else np.zeros(160, np.float32)
                pcm = audio.to_int16(frame)
                await source.capture_frame(rtc.AudioFrame(pcm.tobytes(), SR, 1, 160))

    @room.on("track_subscribed")
    def _on(track, pub, participant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            tasks.append(asyncio.ensure_future(listen(track)))

    await room.connect(url, token)
    await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("agent", source),
                                               rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    if ready:
        ready.set()
    await (stop.wait() if stop else asyncio.Future())
    for t in tasks:
        t.cancel()
    await room.disconnect()


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "careful"))
