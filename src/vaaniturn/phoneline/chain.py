"""The phone-line simulator: one config in, one degraded 8 kHz call leg out.

Stages run in the order the signal meets them on a real call:

    caller's voice
      -> speakerphone echo of the bot (optional, needs the bot's audio)
      -> background noise at a chosen SNR
      -> handset microphone gain and clipping
      -> telephone band (300 to 3400 Hz) and 8 kHz sampling
      -> speech codec (G.711, AMR-NB, Opus, ...)
      -> packet loss and jitter, with concealment
    what the voice agent hears

Every random choice comes from one seed, so a degraded file can be regenerated
exactly from its metadata.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .. import audio
from . import acoustics, codecs, network

WORK_SR = 16000  # acoustic stages run wideband, like the phone's microphone does
OUT_SR = 8000


@dataclass
class EchoConfig:
    enabled: bool = False
    ser_db: float = 10.0        # signal-to-echo ratio: caller's voice vs bot's echo
    delay_ms: float = 40.0      # acoustic + handset processing delay
    rt60_s: float = 0.3         # room reverberation time
    overdrive: float = 0.0      # 0..1, small-speaker distortion at full volume


@dataclass
class NoiseConfig:
    type: str | None = None     # white | pink | brown | babble | street | fan | file | None
    snr_db: float = 20.0
    files: list[str] = field(default_factory=list)


@dataclass
class HandsetConfig:
    gain_db: float = 0.0        # extra mic gain before clipping (loud talker, close mouth)
    clip: bool = True           # hard-clip at full scale, as a cheap phone's ADC does


@dataclass
class CodecConfig:
    name: str = "g711u"
    bitrate_kbps: float | None = None   # amrnb 4.75..12.2, opus 6..16, g726 16..40


@dataclass
class NetworkConfig:
    loss_rate: float = 0.0      # share of 20 ms packets lost at random (0..1)
    mean_burst: float = 1.0     # average length of a loss burst, in packets
    jitter_ms: float = 0.0      # mean extra packet delay; late share is about exp(-buffer/jitter)
    buffer_ms: float = 60.0     # jitter buffer; later packets are dropped
    plc: str = "repeat"         # repeat | zero


@dataclass
class PhoneLineConfig:
    name: str = "custom"
    description: str = ""
    band: bool = True           # apply the 300 to 3400 Hz telephone passband
    echo: EchoConfig = field(default_factory=EchoConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    handset: HandsetConfig = field(default_factory=HandsetConfig)
    codec: CodecConfig = field(default_factory=CodecConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)

    # ---- construction helpers ----
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhoneLineConfig":
        return _build(cls, data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PhoneLineConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def override(self, dotted: str, value: str) -> "PhoneLineConfig":
        """Return a copy with one field changed, e.g. override("noise.snr_db", "5")."""
        cfg = copy.deepcopy(self)
        *parents, leaf = dotted.split(".")
        target: Any = cfg
        for p in parents:
            target = getattr(target, p)
        if not hasattr(target, leaf):
            raise KeyError(f"unknown setting '{dotted}'")
        setattr(target, leaf, yaml.safe_load(value))
        return cfg


def _build(cls: type, data: dict[str, Any]) -> Any:
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in (data or {}).items():
        if key not in known:
            raise KeyError(f"unknown setting '{key}' for {cls.__name__}")
        default = known[key].default_factory() if callable(known[key].default_factory) else None  # type: ignore[misc]
        kwargs[key] = _build(type(default), value) if is_dataclass(default) and isinstance(value, dict) else value
    return cls(**kwargs)


# --------------------------------------------------------------- presets ----
# Starting points, not measurements. Each one names the call it imitates;
# week 5 replaces the guesses with numbers from real recorded Indian calls.

_PRESETS: dict[str, dict[str, Any]] = {
    "clean_8k": {
        "description": "Quiet room, good line. Only the 8 kHz telephone band and G.711.",
        "codec": {"name": "g711u"},
    },
    "volte_good": {
        "description": "4G VoLTE call indoors, light office noise, almost no loss.",
        "noise": {"type": "babble", "snr_db": 25},
        "codec": {"name": "amrnb", "bitrate_kbps": 12.2},
        "network": {"loss_rate": 0.005, "mean_burst": 1.5},
    },
    "mobile_typical": {
        "description": "Ordinary mobile call from home with a TV on, some packet loss.",
        "noise": {"type": "babble", "snr_db": 15},
        "codec": {"name": "amrnb", "bitrate_kbps": 7.95},
        "network": {"loss_rate": 0.02, "mean_burst": 2, "jitter_ms": 10, "buffer_ms": 60},
    },
    "weak_signal_2g": {
        "description": "Weak 2G/3G signal in a small town: lowest AMR mode, bursty loss.",
        "noise": {"type": "pink", "snr_db": 12},
        "codec": {"name": "amrnb", "bitrate_kbps": 4.75},
        "network": {"loss_rate": 0.06, "mean_burst": 3, "jitter_ms": 20, "buffer_ms": 60},
    },
    "street_traffic": {
        "description": "Caller on a busy road with honking traffic, phone at the ear.",
        "noise": {"type": "street", "snr_db": 5},
        "handset": {"gain_db": 4},
        "codec": {"name": "amrnb", "bitrate_kbps": 7.95},
        "network": {"loss_rate": 0.02, "mean_burst": 2},
    },
    "speakerphone_home": {
        "description": "Speakerphone in an echoey room with a ceiling fan; the bot's voice leaks back.",
        "echo": {"enabled": True, "ser_db": 6, "delay_ms": 40, "rt60_s": 0.5, "overdrive": 0.3},
        "noise": {"type": "fan", "snr_db": 15},
        "codec": {"name": "g711a"},
        "network": {"loss_rate": 0.01},
    },
    "app_call_wifi": {
        "description": "WhatsApp-style app call over patchy Wi-Fi: Opus narrowband, jitter spikes.",
        "noise": {"type": "babble", "snr_db": 18},
        "codec": {"name": "opus", "bitrate_kbps": 8},
        "network": {"loss_rate": 0.03, "mean_burst": 2, "jitter_ms": 30, "buffer_ms": 100},
    },
    "worst_case": {
        "description": "Everything at once. For finding the breaking point, not for averages.",
        "echo": {"enabled": True, "ser_db": 3, "rt60_s": 0.6, "overdrive": 0.6},
        "noise": {"type": "street", "snr_db": 0},
        "handset": {"gain_db": 8},
        "codec": {"name": "amrnb", "bitrate_kbps": 4.75},
        "network": {"loss_rate": 0.10, "mean_burst": 4, "jitter_ms": 30, "buffer_ms": 60, "plc": "zero"},
    },
}


def presets() -> dict[str, PhoneLineConfig]:
    return {name: PhoneLineConfig.from_dict({"name": name, **cfg}) for name, cfg in _PRESETS.items()}


def get_preset(name: str) -> PhoneLineConfig:
    if Path(name).suffix in {".yaml", ".yml"}:
        return PhoneLineConfig.from_yaml(name)
    try:
        return presets()[name]
    except KeyError:
        raise KeyError(f"unknown preset '{name}', choose from {sorted(_PRESETS)} or pass a .yaml file") from None


# ------------------------------------------------------------- simulator ----

@dataclass
class Degraded:
    audio: np.ndarray           # 8 kHz float32
    sr: int
    metadata: dict[str, Any]

    def save(self, wav_path: str | Path, write_metadata: bool = True) -> None:
        audio.save(wav_path, self.audio, self.sr)
        if write_metadata:
            Path(wav_path).with_suffix(".json").write_text(json.dumps(self.metadata, indent=2))


def degrade(speech: np.ndarray, sr: int, config: PhoneLineConfig, seed: int = 0,
            far_end: np.ndarray | None = None, far_end_sr: int | None = None) -> Degraded:
    """Run one caller utterance through the phone line described by `config`.

    `far_end` is the bot's audio during the same stretch of time; it is only
    used when echo is enabled.
    """
    rng = np.random.default_rng(seed)
    x = audio.resample(speech, sr, WORK_SR)
    clean_level = audio.active_level(x, WORK_SR)
    meta: dict[str, Any] = {"preset": config.name, "seed": seed, "config": config.to_dict(),
                            "input_sr": sr, "output_sr": OUT_SR, "duration_s": round(len(x) / WORK_SR, 3)}

    # 1. echo of the bot through the caller's loudspeaker
    if config.echo.enabled:
        if far_end is None:
            meta["echo_skipped"] = "no far-end (bot) audio given"
        else:
            fe = audio.resample(far_end, far_end_sr or sr, WORK_SR)
            echo = acoustics.speakerphone_echo(fe, len(x), WORK_SR, config.echo.delay_ms,
                                               config.echo.rt60_s, rng, config.echo.overdrive)
            x = acoustics.mix_at_ser(x, echo, config.echo.ser_db, WORK_SR)

    # 2. background noise, level set against the caller's voice (not the echo)
    if config.noise.type:
        noise = acoustics.make_noise(config.noise.type, len(x), WORK_SR, rng, config.noise.files)
        target = clean_level / (10 ** (config.noise.snr_db / 10))
        noise *= np.sqrt(target / (np.mean(np.square(noise, dtype=np.float64)) + audio.EPS))
        x = x + noise
        meta["measured_snr_db"] = round(audio.db(clean_level / (np.mean(noise.astype(np.float64) ** 2) + audio.EPS)), 2)

    # 3. handset gain and clipping
    if config.handset.gain_db:
        x = x * (10 ** (config.handset.gain_db / 20))
    if config.handset.clip:
        meta["clipped_share"] = round(float(np.mean(np.abs(x) >= 1.0)), 5)
        x = np.clip(x, -1.0, 1.0)

    # 4. telephone band and 8 kHz
    if config.band:
        x = network.telephone_band(x, WORK_SR)
    x = audio.resample(x, WORK_SR, OUT_SR)

    # 5 + 6. codec, then packet loss (AMR-NB conceals its own lost frames)
    n_frames = int(np.ceil(len(x) / network.FRAME))
    lost_random = network.gilbert_elliott_mask(n_frames, config.network.loss_rate, config.network.mean_burst, rng)
    lost_late = network.jitter_late_mask(n_frames, config.network.jitter_ms, config.network.buffer_ms, rng)
    lost = lost_random | lost_late
    result = codecs.apply_codec(x, config.codec.name, config.codec.bitrate_kbps, lost)
    x = result.audio
    if not result.native_plc:
        x = network.conceal(x, lost, config.network.plc)
    report = network.summarize(lost_random, lost_late)
    meta.update({
        "codec_used": result.codec_used,
        "codec_note": result.note,
        "plc": "codec" if result.native_plc else config.network.plc,
        "loss": asdict(report),
        "added_latency_ms": config.network.buffer_ms if config.network.jitter_ms > 0 else 0,
    })
    return Degraded(np.clip(x, -1.0, 1.0).astype(np.float32), OUT_SR, meta)
