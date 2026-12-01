import shutil
import subprocess

import numpy as np
import pytest

from vaaniturn import audio
from vaaniturn.dataset import degrade_dataset, read_dataset, sweep, write_csv, Clip
from vaaniturn.phoneline import PhoneLineConfig, degrade, get_preset, presets
from vaaniturn.phoneline import acoustics, codecs, network

SR = 16000


def speechlike(seconds=2.0, sr=SR, seed=0):
    """Voiced harmonic signal with syllable-rate bursts and gaps, a cheap stand-in for speech."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 15))
    env = (np.sin(2 * np.pi * 4 * t) > -0.2).astype(float)
    env[int(0.8 * sr):int(1.1 * sr)] = 0  # a mid-sentence pause
    return (0.2 * x * env + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


# ------------------------------------------------------------------ codecs --

def test_g711_roundtrip_quality():
    x = audio.resample(speechlike(), SR, 8000)
    for name in ("g711u", "g711a"):
        y = codecs.apply_codec(x, name).audio
        snr = audio.db(np.mean(x**2) / np.mean((x - y) ** 2))
        assert 30 < snr < 45, (name, snr)  # 8-bit log PCM sits around 35 to 38 dB


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("name,fmt", [("g711u", "mulaw"), ("g711a", "alaw")])
def test_g711_matches_ffmpeg(tmp_path, name, fmt):
    pcm = np.arange(-32768, 32768, 7, dtype=np.int16)
    raw = tmp_path / "in.raw"
    pcm.tofile(raw)
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "8000", "-ac", "1", "-i", str(raw),
                          "-f", fmt, "-"], capture_output=True, check=True).stdout
    ref = np.frombuffer(out, np.uint8)
    enc, dec = (codecs.ulaw_encode, codecs.ulaw_decode) if name == "g711u" else (codecs.alaw_encode, codecs.alaw_decode)
    ours = enc(pcm)
    # Encoders may round differently exactly at a decision boundary; anything
    # else must agree, and a disagreement may only be one quantization step.
    assert np.mean(ours == ref) > 0.98
    a, b = dec(ours).astype(int), dec(ref).astype(int)
    step = np.maximum(np.abs(a) / 16, 16)  # one G.711 quantization step at that level
    assert np.all(np.abs(a - b) <= step + 1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("name", ["g723", "opus", "amrnb"])
def test_lowrate_codecs_keep_length_and_alignment(name):
    x = audio.resample(speechlike(), SR, 8000)
    res = codecs.apply_codec(x, name, 8 if name == "opus" else None)
    assert len(res.audio) == len(x)
    corr = np.corrcoef(x, res.audio)[0, 1]
    assert corr > 0.5, corr  # aligned: codec delay was removed
    if name == "amrnb" and not codecs.amr_available():
        assert res.codec_used == "g723" and res.note


# ----------------------------------------------------------------- network --

def test_gilbert_elliott_hits_target_rate_and_burstiness():
    rng = np.random.default_rng(1)
    lost = network.gilbert_elliott_mask(200_000, 0.05, 3.0, rng)
    assert abs(lost.mean() - 0.05) < 0.005
    starts = np.sum(lost[1:] & ~lost[:-1])
    assert abs(lost.sum() / starts - 3.0) < 0.3


def test_concealment_fills_gaps_and_fades_out():
    t = np.arange(16000) / 8000
    x = (0.3 * np.sin(2 * np.pi * 150 * t) + 0.1 * np.sin(2 * np.pi * 450 * t)).astype(np.float32)
    lost = np.zeros(len(x) // 160, bool)
    lost[10] = True
    lost[30:36] = True
    y = network.conceal(x, lost, "repeat")
    assert np.abs(y[10 * 160:11 * 160]).max() > 0.01           # single loss: filled, not silent
    assert np.abs(y[34 * 160:36 * 160]).max() == 0.0          # long burst: faded to silence
    z = network.conceal(x, lost, "zero")
    assert np.abs(z[10 * 160:11 * 160]).max() == 0.0


# ---------------------------------------------------------------- acoustics --

@pytest.mark.parametrize("kind", ["white", "pink", "brown", "babble", "street", "fan"])
def test_noise_mixed_at_requested_snr(kind):
    x = speechlike()
    rng = np.random.default_rng(0)
    noise = acoustics.make_noise(kind, len(x), SR, rng)
    _, scaled = acoustics.mix_at_snr(x, noise, 5.0, SR)
    assert abs(audio.snr_db(x, scaled, SR) - 5.0) < 0.1


def test_echo_is_delayed_copy_of_far_end():
    rng = np.random.default_rng(0)
    far = speechlike(seed=3)
    echo = acoustics.speakerphone_echo(far, len(far), SR, delay_ms=50, rt60_s=0.2, rng=rng)
    d = int(0.05 * SR)
    assert np.abs(echo[:d]).max() == 0
    assert np.corrcoef(far[: len(far) - d], echo[d:])[0, 1] > 0.3


# ------------------------------------------------------------------- chain --

def test_every_preset_runs_and_outputs_8k():
    x = speechlike()
    for name, cfg in presets().items():
        out = degrade(x, SR, cfg, seed=1, far_end=speechlike(seed=9))
        assert out.sr == 8000
        assert abs(len(out.audio) - len(x) // 2) <= 1, name
        assert np.isfinite(out.audio).all() and np.abs(out.audio).max() <= 1.0
        if cfg.noise.type:
            assert abs(out.metadata["measured_snr_db"] - cfg.noise.snr_db) < 0.5


def test_same_seed_same_output_different_seed_different_output():
    x = speechlike()
    cfg = get_preset("mobile_typical")
    a = degrade(x, SR, cfg, seed=7).audio
    b = degrade(x, SR, cfg, seed=7).audio
    c = degrade(x, SR, cfg, seed=8).audio
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_override_and_yaml(tmp_path):
    cfg = get_preset("clean_8k").override("noise.snr_db", "3").override("noise.type", "pink")
    assert cfg.noise.snr_db == 3 and cfg.noise.type == "pink"
    with pytest.raises(KeyError):
        cfg.override("noise.loudness", "1")
    path = tmp_path / "line.yaml"
    path.write_text("name: mine\nnoise: {type: babble, snr_db: 7}\ncodec: {name: g711a}\n")
    loaded = get_preset(str(path))
    assert loaded.noise.snr_db == 7 and loaded.codec.name == "g711a"


def test_more_degradation_means_less_similarity():
    """Sanity check of the whole chain: harsher conditions move further from the clean signal."""
    x = speechlike(seconds=3)
    ref = audio.resample(x, SR, 8000)

    def similarity(cfg):
        y = degrade(x, SR, cfg, seed=0).audio
        return np.corrcoef(network.telephone_band(ref, 8000), y)[0, 1]

    clean = similarity(get_preset("clean_8k"))
    noisy = similarity(get_preset("clean_8k").override("noise.type", "pink").override("noise.snr_db", "0"))
    assert clean > 0.9 and noisy < clean - 0.2


# ----------------------------------------------------------------- dataset --

def test_dataset_roundtrip_in_calibrate_layout(tmp_path):
    src = tmp_path / "src"
    clips = []
    for i in range(3):
        p = src / "audios" / f"audio_{i}.wav"
        audio.save(p, speechlike(seed=i), SR)
        clips.append(Clip(f"audio_{i}", f"मेरा पिनकोड {i}", p))
    write_csv(src, clips)

    out = degrade_dataset(src, tmp_path / "out", get_preset("speakerphone_home"), seed=0)
    got = read_dataset(out)
    assert [c.id for c in got] == ["audio_0", "audio_1", "audio_2"]
    assert got[0].text == "मेरा पिनकोड 0"
    assert (out / "audios" / "audio_0.json").exists()
    assert audio.load(got[0].path)[1] == 8000

    grid = sweep(src, tmp_path / "sweep", get_preset("clean_8k").override("noise.type", "pink"),
                 {"noise.snr_db": [20, 5], "codec.name": ["g711u", "g711a"]})
    assert len(list(grid.glob("*/stt.csv"))) == 4
    assert (grid / "conditions.csv").read_text().count("\n") == 5
