"""Sarvam Voice Agents (Samvaad) connector: talk to an agent built on Sarvam's platform, headless.

    pip install sarvam-conv-ai-sdk
    vaaniturn call emi_reminder --samvaad <org_id>/<workspace_id>/<app_id>

Uses Sarvam's own Python SDK in headless mode: VaaniTurn sends the caller's (phone-
degraded) audio as 16 kHz PCM and plays back the agent's audio. Sarvam's
`user_interrupt` event (the agent stopped because the caller barged in) is treated
like Twilio's `clear`. Sarvam's own transcript of the call is saved too, as
vendor_transcript.json, so its recognition can be compared with ours.

The API key is read from SARVAM_VOICE_AGENTS_API_KEY or the macOS Keychain entry
'vaaniturn-sarvam' (see vaaniturn/secrets.py); it is never written anywhere.
Billing: Sarvam charges per started minute of each call (₹3.50 pay as you go).
"""

from __future__ import annotations

import asyncio
import base64
import io

import numpy as np
import soundfile as sf

from .. import audio
from ..secrets import get_secret
from .connectors import Incoming

SR = 8000
SV_SR = 16000


class SamvaadConnector:
    realtime = True

    def __init__(self, org_id: str, workspace_id: str, app_id: str, version: int | None = None,
                 user_identifier: str = "vaaniturn-benchmark"):
        self.ids = (org_id, workspace_id, app_id)
        self.version = version
        self.user_identifier = user_identifier
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._clear = False
        self._closed = False
        self.artifacts: dict[str, object] = {"vendor_transcript": [], "vendor_events": []}
        self._t0 = None

    @classmethod
    def from_spec(cls, spec: str) -> "SamvaadConnector":
        org, ws, app = spec.split("/")
        return cls(org, ws, app)

    def _now(self) -> float:
        return round(asyncio.get_event_loop().time() - self._t0, 3) if self._t0 else 0.0

    async def open(self) -> None:
        from pydantic import SecretStr
        from sarvam_conv_ai_sdk import AsyncSamvaadAgent, InteractionConfig, InteractionType
        from sarvam_conv_ai_sdk.messages.types import UserIdentifierType

        org, ws, app = self.ids
        kwargs = dict(user_identifier_type=UserIdentifierType.CUSTOM, user_identifier=self.user_identifier,
                      org_id=org, workspace_id=ws, app_id=app, interaction_type=InteractionType.CALL,
                      sample_rate=SV_SR)
        if self.version is not None:
            kwargs["version"] = self.version
        self._t0 = asyncio.get_event_loop().time()
        self.agent = AsyncSamvaadAgent(
            api_key=SecretStr(get_secret("vaaniturn-sarvam", "SARVAM_VOICE_AGENTS_API_KEY")),
            config=InteractionConfig(**kwargs),
            audio_callback=self._on_audio, transcript_callback=self._on_transcript, event_callback=self._on_event)
        await self.agent.start()
        await self.agent.wait_for_connect(timeout=15.0)

    async def _on_audio(self, msg) -> None:
        raw = base64.b64decode(msg.audio_base64 or "")
        if not raw:
            return
        if raw[:4] == b"RIFF":
            x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            x = x.mean(axis=1)
        else:
            x, sr = audio.from_int16(np.frombuffer(raw, dtype="<i2")), (msg.sample_rate or SV_SR)
        await self._inbox.put(audio.resample(x, int(sr), SR))

    async def _on_transcript(self, msg) -> None:
        role = getattr(msg.role, "value", str(msg.role))
        self.artifacts["vendor_transcript"].append({"t": self._now(), "role": role, "text": msg.content})

    async def _on_event(self, msg) -> None:
        kind = str(getattr(msg, "type", type(msg).__name__))
        self.artifacts["vendor_events"].append({"t": self._now(), "event": kind})
        if kind.endswith("user_interrupt"):
            self._clear = True
        if kind.endswith("interaction_end"):
            self._closed = True

    async def tick(self, uplink: np.ndarray) -> Incoming:
        if not self._closed:
            try:
                await self.agent.send_audio(audio.to_int16(audio.resample(uplink, SR, SV_SR)).tobytes())
            except Exception:
                self._closed = True
        inc = Incoming(closed=self._closed and self._inbox.empty(), clear=self._clear)
        self._clear = False
        while not self._inbox.empty():
            inc.audio.append(self._inbox.get_nowait())
        if inc.clear:
            inc.audio.clear()
        return inc

    async def mark_played(self, name: str) -> None:
        pass

    async def close(self) -> None:
        try:
            await self.agent.stop()
        except Exception:
            pass
