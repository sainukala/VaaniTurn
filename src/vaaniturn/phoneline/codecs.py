"""Speech codecs used on Indian phone calls, as encode-then-decode round trips.

All codecs take and return 8 kHz mono float32. What each one stands for:

- ``g711u`` / ``g711a``: G.711 mu-law / A-law. The baseline of the phone
  network and of most SIP trunks; India uses A-law on its PSTN, SIP providers
  often use mu-law. Pure numpy; tests check it against ffmpeg's G.711.
- ``amrnb``: AMR-NB, the codec of 2G/3G mobile calls and the narrowband
  fallback in VoLTE. Real AMR-NB needs the open-source opencore-amr library
  (``brew install opencore-amr`` / ``apt install libopencore-amrnb0``).
  When it is missing we fall back to ``g723`` and say so in the metadata,
  rather than silently pretending.
- ``g723``: G.723.1 at 6.3 kbit/s through ffmpeg. A real low-bitrate CELP
  telephony codec, used here as the stand-in for AMR-NB's low modes.
- ``opus``: Opus narrowband at a low bitrate through ffmpeg, the codec family
  behind WhatsApp-style app calls, which many Indian callers use.
- ``ilbc``: iLBC through ffmpeg (macOS only, via AudioToolbox), an older VoIP codec.
- ``none``: pass-through (still 8 kHz).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio import align, from_int16, to_int16

SR = 8000

# --------------------------------------------------------------------------
# G.711 using the standard segment tables (tests compare against ffmpeg's encoder)
# --------------------------------------------------------------------------

_BIAS = 0x84
_SEG_AEND = np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF])


_SEG_UEND = np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF])


def ulaw_encode(pcm: np.ndarray) -> np.ndarray:
    """Mu-law encode, following the classic public-domain Sun g711.c."""
    x = pcm.astype(np.int32) >> 2
    mask = np.where(x < 0, 0x7F, 0xFF)
    x = np.minimum(np.abs(x), 8159) + (_BIAS >> 2)
    seg = np.searchsorted(_SEG_UEND, x, side="left")
    uval = (np.minimum(seg, 7) << 4) | ((x >> (np.minimum(seg, 7) + 1)) & 0x0F)
    uval = np.where(seg >= 8, 0x7F, uval)
    return (uval ^ mask).astype(np.uint8)


def ulaw_decode(code: np.ndarray) -> np.ndarray:
    u = (~code.astype(np.int32)) & 0xFF
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    mag = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
    return np.where(u & 0x80, -mag, mag).astype(np.int16)


def alaw_encode(pcm: np.ndarray) -> np.ndarray:
    x = pcm.astype(np.int32) >> 3
    mask = np.where(x >= 0, 0xD5, 0x55)
    x = np.where(x >= 0, x, -x - 1)
    seg = np.searchsorted(_SEG_AEND, x, side="left")
    shift = np.where(seg < 2, 1, seg)
    aval = (np.minimum(seg, 7) << 4) | ((x >> shift) & 0x0F)
    aval = np.where(seg >= 8, 0x7F, aval)
    return (aval ^ mask).astype(np.uint8)


def alaw_decode(code: np.ndarray) -> np.ndarray:
    a = code.astype(np.int32) ^ 0x55
    t = (a & 0x0F) << 4
    seg = (a & 0x70) >> 4
    t = np.where(seg == 0, t + 8, t + 0x108)
    t = np.where(seg > 1, t << np.maximum(seg - 1, 0), t)
    return np.where(a & 0x80, t, -t).astype(np.int16)


# --------------------------------------------------------------------------
# AMR-NB through opencore-amr (ctypes), with native packet-loss concealment
# --------------------------------------------------------------------------

AMR_MODES_KBPS = [4.75, 5.15, 5.90, 6.70, 7.40, 7.95, 10.2, 12.2]
_NO_DATA_FRAME = bytes([(15 << 3) | 0x04])  # AMR storage-format header: frame type 15 = no data


def _find_amr_library() -> ctypes.CDLL | None:
    candidates = [ctypes.util.find_library("opencore-amrnb")]
    candidates += [
        "/opt/homebrew/lib/libopencore-amrnb.dylib",
        "/usr/local/lib/libopencore-amrnb.dylib",
        "/usr/lib/x86_64-linux-gnu/libopencore-amrnb.so.0",
        "/usr/lib/aarch64-linux-gnu/libopencore-amrnb.so.0",
    ]
    for name in candidates:
        if name and (Path(name).exists() or "/" not in name):
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            lib.Encoder_Interface_init.restype = ctypes.c_void_p
            lib.Encoder_Interface_init.argtypes = [ctypes.c_int]
            lib.Encoder_Interface_Encode.restype = ctypes.c_int
            lib.Encoder_Interface_Encode.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_short),
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
            ]
            lib.Encoder_Interface_exit.argtypes = [ctypes.c_void_p]
            lib.Decoder_Interface_init.restype = ctypes.c_void_p
            lib.Decoder_Interface_Decode.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_short), ctypes.c_int,
            ]
            lib.Decoder_Interface_exit.argtypes = [ctypes.c_void_p]
            return lib
    return None


_AMR = _find_amr_library()


def amr_available() -> bool:
    return _AMR is not None


def amrnb_roundtrip(x: np.ndarray, mode_kbps: float, lost_frames: np.ndarray | None = None) -> np.ndarray:
    """Encode/decode with real AMR-NB. `lost_frames` (bool per 20 ms frame) are
    replaced by NO_DATA frames so the decoder's own concealment fills them in,
    the way a real handset handles a dropped packet."""
    assert _AMR is not None
    mode = int(np.argmin([abs(m - mode_kbps) for m in AMR_MODES_KBPS]))
    pcm = to_int16(x)
    n_frames = int(np.ceil(len(pcm) / 160))
    pcm = np.concatenate([pcm, np.zeros(n_frames * 160 - len(pcm), np.int16)])
    enc = _AMR.Encoder_Interface_init(0)
    dec = _AMR.Decoder_Interface_init()
    out = np.zeros_like(pcm)
    buf = (ctypes.c_ubyte * 64)()
    try:
        for i in range(n_frames):
            frame = np.ascontiguousarray(pcm[i * 160:(i + 1) * 160])
            nbytes = _AMR.Encoder_Interface_Encode(enc, mode, frame.ctypes.data_as(ctypes.POINTER(ctypes.c_short)), buf, 0)
            payload = bytes(buf[:nbytes])
            if lost_frames is not None and i < len(lost_frames) and lost_frames[i]:
                payload = _NO_DATA_FRAME
            inp = (ctypes.c_ubyte * 64).from_buffer_copy(payload.ljust(64, b"\0"))
            frame_out = np.zeros(160, np.int16)
            _AMR.Decoder_Interface_Decode(dec, inp, frame_out.ctypes.data_as(ctypes.POINTER(ctypes.c_short)), 0)
            out[i * 160:(i + 1) * 160] = frame_out
    finally:
        _AMR.Encoder_Interface_exit(enc)
        _AMR.Decoder_Interface_exit(dec)
    y = from_int16(out[: len(x)])
    return align(x, y, max_shift=int(0.04 * SR))[0]


# --------------------------------------------------------------------------
# ffmpeg-backed codecs
# --------------------------------------------------------------------------

_FFMPEG_SPECS = {
    # name: (encode args, container suffix, extra decode input args)
    "g723": (["-c:a", "g723_1", "-b:a", "6300", "-f", "g723_1"], ".g723", ["-f", "g723_1"]),
    "opus": (["-c:a", "libopus", "-application", "voip", "-vbr", "off"], ".ogg", []),
    "ilbc": (["-c:a", "ilbc_at", "-f", "ilbc"], ".ilbc", []),
    "g726": (["-c:a", "adpcm_g726", "-f", "g726"], ".g726", ["-f", "g726", "-ar", "8000"]),
}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffmpeg_roundtrip(x: np.ndarray, codec: str, bitrate_kbps: float | None = None) -> np.ndarray:
    if not ffmpeg_available():
        raise RuntimeError(f"codec '{codec}' needs ffmpeg on PATH")
    enc_args, suffix, dec_args = _FFMPEG_SPECS[codec]
    enc_args = list(enc_args)
    if codec == "opus":
        enc_args += ["-b:a", f"{int((bitrate_kbps or 8) * 1000)}"]
    if codec == "g726":
        kbps = int(bitrate_kbps or 32)
        enc_args += ["-b:a", f"{kbps * 1000}"]
        dec_args = dec_args + ["-code_size", str(kbps // 8)]
    pcm = to_int16(x)
    with tempfile.TemporaryDirectory() as tmp:
        raw_in = Path(tmp) / "in.raw"
        coded = Path(tmp) / f"coded{suffix}"
        raw_out = Path(tmp) / "out.raw"
        pcm.tofile(raw_in)
        base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(base + ["-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", str(raw_in)] + enc_args + [str(coded)],
                       check=True, capture_output=True)
        subprocess.run(base + dec_args + ["-i", str(coded), "-f", "s16le", "-ar", str(SR), "-ac", "1", str(raw_out)],
                       check=True, capture_output=True)
        y = from_int16(np.fromfile(raw_out, dtype=np.int16))
    return align(x, y, max_shift=int(0.08 * SR))[0]


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

CODECS = ["none", "g711u", "g711a", "amrnb", "g723", "opus", "ilbc", "g726"]


@dataclass
class CodecResult:
    audio: np.ndarray
    codec_used: str
    native_plc: bool  # True when the codec itself concealed lost frames
    note: str = ""


def apply_codec(x: np.ndarray, codec: str, bitrate_kbps: float | None = None,
                lost_frames: np.ndarray | None = None) -> CodecResult:
    """Round-trip `x` (8 kHz) through `codec`.

    Only real AMR-NB can conceal lost frames natively; for every other codec the
    caller applies packet loss afterwards with VaaniTurn's own concealment.
    """
    if codec == "none":
        return CodecResult(x.astype(np.float32), "none", False)
    if codec == "g711u":
        return CodecResult(from_int16(ulaw_decode(ulaw_encode(to_int16(x)))), "g711u", False)
    if codec == "g711a":
        return CodecResult(from_int16(alaw_decode(alaw_encode(to_int16(x)))), "g711a", False)
    if codec == "amrnb":
        if amr_available():
            return CodecResult(amrnb_roundtrip(x, bitrate_kbps or 12.2, lost_frames), "amrnb", True)
        return CodecResult(ffmpeg_roundtrip(x, "g723"), "g723", False,
                           note="opencore-amr not installed; G.723.1 6.3 kbit/s used as AMR-NB stand-in")
    if codec in _FFMPEG_SPECS:
        return CodecResult(ffmpeg_roundtrip(x, codec, bitrate_kbps), codec, False)
    raise ValueError(f"unknown codec '{codec}', choose from {CODECS}")
