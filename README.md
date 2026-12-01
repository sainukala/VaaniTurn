# VaaniTurn

**An open-source crash test for voice agents on Indian phone calls.**

VaaniTurn phones your voice agent as a realistic Hindi-English caller, over a phone line that sounds like a real Indian call, and tells you exactly where the agent breaks: did the task get done, did it catch every digit of the pincode and the EMI amount, did it cut the caller off mid-sentence, did it stop talking when the caller said *"haanji"*, and how slow was it at p95.

The results feed a public, vendor-neutral leaderboard of how voice agent platforms hold up on Indian calls.

> **Status: week 2 of 6.** The phone-line simulator and the synthetic caller with 10 scenarios work today. Connectors, scorer and leaderboard are being built (see the plan below). Launch scope is **Hindi-English only**; other Indian languages are open to contributors after launch.

---

## Why

Voice agents that work well in a demo fail on real Indian calls, and today no open tool measures why:

- **The line.** Calls arrive at 8 kHz through AMR-NB or G.711, with packet loss, a TV or traffic in the background, and the bot's own voice echoing back through a speakerphone.
- **The caller.** People pause mid-sentence (*"mera pincode hai... ek second"*), say *"haanji"* and *"theek hai"* while the bot talks, and switch between Hindi and English inside one sentence.
- **The entities.** One misheard digit in a phone number or loan amount fails the whole call, even when the word error rate looks fine. Published work finds leading systems recover only a small share of numbers, amounts and pincodes in Indian speech, and that was without phone audio.

Commercial testing platforms (Coval, Hamming, Cekura, LiveKit's simulations) are closed and built for US calls. [Calibrate](https://calibrate.artpark.ai) from ARTPARK is open and covers Indic STT, TTS, LLM judging and persona simulations. VaaniTurn does not repeat that work; it adds the three things none of them combine: **Indian phone-line realism, Indian caller behaviour and entity-level scoring**, and it reads and writes Calibrate's dataset format so the two work together.

## How it works

A test run flows through five parts, each usable on its own:

1. **Scenarios** *(10 available now)*. YAML files describing a caller's goal, persona and script beats (a loan EMI reminder, a KYC address update, a delivery query), with ground-truth entities: phone number, amount, pincode, name.
2. **Synthetic caller** *(available now)*. Speaks each scenario in Hinglish with a female voice, with real mid-sentence pauses, *haanji* backchannels and deliberate barge-ins. See below.
3. **Phone-line simulator** *(available now)*. Turns clean speech into what a voice agent actually receives on an Indian call. See below.
4. **Connectors.** Talk to the agent over WebSocket, Pipecat, LiveKit or SIP, so every vendor is tested the same way.
5. **Scorer and report.** Per-call and aggregate metrics, an HTML report with an audio clip of every failure, and JSON for CI.

| Metric | What it catches |
| :--- | :--- |
| Task success | Did the caller's goal get done |
| Entity accuracy | Every digit of the phone number, amount, pincode, name |
| False cut-off rate | Bot spoke during a mid-sentence pause |
| Backchannel stop rate | Bot stopped talking on "haanji" or "ok" |
| Barge-in response time | How fast the bot yields to a real interruption |
| Response latency p50, p95 | Gap between the caller finishing and the bot speaking |
| Degradation curve | All of the above against SNR and codec: where each agent breaks |

---

## Quick start: the phone-line simulator

Requires Python 3.11+ and [ffmpeg](https://ffmpeg.org/) (for the Opus, G.723.1 and iLBC codecs).

```bash
uv venv && uv pip install -e '.[dev]'      # or: pip install -e '.[dev]'
vaaniturn presets                           # list presets and which codecs are available
```

Degrade one file:

```bash
vaaniturn degrade caller.wav caller_on_phone.wav --preset street_traffic
vaaniturn degrade caller.wav out.wav --preset speakerphone_home --far-end bot.wav
vaaniturn degrade caller.wav out.wav --preset mobile_typical --set noise.snr_db=0 --set codec.name=opus
```

Each output WAV (8 kHz, 16-bit) gets a `.json` sidecar recording the exact config, seed, measured SNR, packet-loss statistics and which codec really ran, so every file can be regenerated exactly.

Degrade a whole dataset (in [Calibrate's STT layout](https://docs.calibrate.artpark.ai/cli/speech-to-text): `stt.csv` with `id,text` plus `audios/<id>.wav`):

```bash
vaaniturn degrade-dataset data/my_set runs/my_set --preset mobile_typical --preset street_traffic --reference
# every runs/my_set/<preset>/ is itself a Calibrate dataset:
calibrate-agent stt -p sarvam deepgram -i runs/my_set/street_traffic -o out/street
```

Sweep a grid of conditions for degradation curves:

```bash
vaaniturn sweep data/my_set runs/curve --preset clean_8k --set noise.type=babble \
  --vary noise.snr_db=30,20,10,5,0 --vary codec.name=g711u,amrnb,opus
```

Try it with no downloads on macOS, using the built-in Hindi voice:

```bash
python scripts/make_demo_clips.py                      # 5 entity-heavy Hinglish lines
vaaniturn degrade-dataset data/demo_hinglish runs/demo --preset clean_8k --preset worst_case --reference
python scripts/make_listening_reel.py runs/demo pincode runs/demo/listen_pincode.wav
python scripts/compare_spectrograms.py runs/demo pincode runs/demo/pincode.png
```

### What the simulator does

Stages run in the order the signal meets them on a real call. Every random choice comes from one seed.

| Stage | What it models | Settings |
| :--- | :--- | :--- |
| Speakerphone echo | The bot's voice played from the caller's loudspeaker and picked up again, with room reverb and small-speaker distortion | `echo.ser_db`, `delay_ms`, `rt60_s`, `overdrive` |
| Background noise | Mixed against the speech-active level, so pauses don't skew the SNR. Built-in: `white`, `pink`, `brown`, `babble` (TV, shop), `street` (traffic with horns), `fan`; or `file` with your own recordings | `noise.type`, `snr_db`, `files` |
| Handset | Loud talker or mic close to the mouth, and clipping in a cheap phone's converter | `handset.gain_db`, `clip` |
| Telephone band | 300 to 3400 Hz passband, then 8 kHz sampling | `band` |
| Codec | G.711 mu-law and A-law (numpy), AMR-NB (opencore-amr), G.723.1, Opus narrowband, iLBC, G.726 (ffmpeg) | `codec.name`, `bitrate_kbps` |
| Packet loss and jitter | Bursty loss (Gilbert-Elliott), late packets dropped by a fixed jitter buffer, then concealment by pitch repetition or silence. Real AMR-NB conceals its own lost frames | `network.loss_rate`, `mean_burst`, `jitter_ms`, `buffer_ms`, `plc` |

Presets (`vaaniturn presets`): `clean_8k`, `volte_good`, `mobile_typical`, `weak_signal_2g`, `street_traffic`, `speakerphone_home`, `app_call_wifi`, `worst_case`. They are reasoned starting points, not measurements yet; week 5 calibrates them against consented real call recordings. Your own config can be a YAML file passed as `--preset my_line.yaml`.

**AMR-NB note.** Real AMR-NB needs the open-source opencore-amr library (`brew install opencore-amr`, or `apt install libopencore-amrnb0`). Without it, `amrnb` falls back to G.723.1 at 6.3 kbit/s, another real low-bitrate telephony codec, and the sidecar says so (`codec_used: g723`). Results should only be published with real AMR-NB.

### Checking that it is realistic

Two checks, both in `scripts/`:

1. **By ear.** `make_listening_reel.py` plays one sentence under every condition back to back.
2. **By the WER drop it causes.** `fetch_fleurs_hi.py` saves Hindi clips from Google's FLEURS (CC-BY-4.0) in Calibrate's layout, and `wer_drop.py` runs a free local Whisper model over every condition. A believable simulator should push WER up steadily as conditions worsen.

```bash
uv pip install -e '.[wer]'
python scripts/fetch_fleurs_hi.py data/fleurs_hi --limit 200
vaaniturn degrade-dataset data/fleurs_hi runs/fleurs --reference \
  --preset clean_8k --preset volte_good --preset mobile_typical --preset weak_signal_2g \
  --preset street_traffic --preset speakerphone_home --preset app_call_wifi --preset worst_case
python scripts/wer_drop.py runs/fleurs --model large-v3-turbo
```

## The synthetic caller

```bash
vaaniturn scenarios                                    # list and validate the 10 scenarios
vaaniturn simulate emi_reminder runs/call_emi --preset mobile_typical --number-voice Tara
```

`simulate` plays a scenario against a placeholder agent and writes what the agent would hear (8 kHz WAV per caller turn) plus `timeline.json`, which holds the ground truth for scoring: when each caller turn starts and ends, where the deliberate pauses are, which entities were spoken, and what a good agent does at that moment.

**Scenarios** (`scenarios/*.yaml`): EMI reminder, KYC address update, delivery reschedule, refund status, OTP read-out, lost card block, clinic appointment, insurance premium, mobile recharge and electricity bill dispute. Each has a persona (calm, hesitant or rushed), ground-truth entities (phone numbers, pincodes, amounts, OTPs, card digits, names) and beats. A beat is one thing the caller says, with:

| Field | Meaning |
| :--- | :--- |
| `say` | One or more wordings; one is picked per call by seed. `{phone:mixed:5:1.2}` speaks an entity (Hindi, English or mixed digits, in groups of 5 with 1.2 s pauses), `<pause=1.5>` is a real silence mid-sentence |
| `kind` | `respond` (after the agent finishes), `backchannel` or `barge_in` (while the agent is talking, `offset_s` after it starts) |
| `expect` | What a good agent does: `wait_for_me` (don't talk into the pause), `keep_talking` (ignore the *haanji*), `yield` (stop for the barge-in) |
| `expect_entity` | Entities the agent must get exactly right |

Numbers are spoken the ways Indian callers say them: Hindi digit words, English digit words with "double nine", mixed, grouped with pauses; amounts in Hindi (*पंद्रह हज़ार तीन सौ*) or English words. The ground truth is always the digits.

**Brain.** By default the caller is scripted: the same seed gives every vendor the identical call, which a fair leaderboard needs. `--claude` lets a Claude model (default `claude-haiku-5-5`) reword lines in the persona's voice for variety. It cannot change the ground truth: if its rewrite alters any entity placeholder or pause tag, the rewrite is discarded. It needs `ANTHROPIC_API_KEY` in the environment and costs a little per call.

**Voice.** All ten callers are women (personas and Hindi verb forms are feminine). Two free voice set-ups:

| Engine | Voice | Notes |
| :--- | :--- | :--- |
| Indic Parler-TTS (`--engine parler`), **default for published runs** | Divya, digits read as English words | Apache-2.0, natural Hindi, one consistent voice. Needs `pip install -e '.[parler]'` (PyTorch plus a ~3.8 GB model, gated: accept the terms on Hugging Face and run `hf auth login`). About 2 s of compute per second of speech on an Apple GPU; every phrase is cached |
| macOS `say` (default for quick development) | Lekha (Hindi), with `--number-voice Tara` (Indian English) for digits | Offline, instant. Apple's licence is personal use, so not for published results; the voice changes on the digits |

**Is the caller understandable?** `scripts/check_caller_intelligibility.py` renders every entity line in the 10 scenarios (2 seeds), transcribes it with local Whisper and checks the numbers come back:

| Voice | Clean line: digits | amounts | names | Over `mobile_typical`: digits | amounts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Lekha alone (Hindi digits) | 17 / 28 | 8 / 12 | 2 / 2 | 4 / 28 | 6 / 12 |
| Lekha + Tara for digits | 23 / 28 | 8 / 12 | 2 / 2 | 15 / 28 | 4 / 12 |
| Divya, Hindi digits | 17 / 28 | 11 / 12 | 0 / 2 | 1 / 28 | 6 / 12 |
| **Divya, English digits** | **21 / 28** | **11 / 12** | 0 / 2 | 12 / 28 | 5 / 12 |

Some misses are Whisper's, not the voice's (it writes "four eight two" as "4A2"); Divya also occasionally drops a digit or mispronounces a name (*Rekha* as *Reekha*). Next step: verify every rendered line this way before a benchmark uses it and re-render the ones that fail, so the caller's own voice can never be the reason an agent fails.

A caller that a good listener can't understand would make the benchmark blame the agent, so published runs will only use a voice that passes this check, and the scorer will report entities the caller voice itself garbled separately.

---

## Six-week build plan

| Week | Deliverable | Status |
| :--- | :--- | :--- |
| 1 | **Phone-line simulator:** 8 kHz, G.711 and AMR-NB codecs, packet loss, background noise, speakerphone echo. Checked by ear and by the WER drop on public Hindi audio | Done: WER rises from 31% (clean) to 52% (typical mobile) and 93% (worst case) |
| 2 | **Synthetic caller and scenarios:** Hinglish caller with a female voice; pauses, *haanji* backchannels and barge-ins; 10 scenarios (EMI reminder, KYC, delivery) with ground-truth entities | Done; voice chosen (Divya). Pipecat end-to-end checkpoint moves to week 3 with the connectors |
| | *Checkpoint: one full call runs end to end against a Pipecat agent* | |
| 3 | **Connectors and baselines:** WebSocket, Pipecat and LiveKit connectors; a reference agent on open models; a from-scratch VAD baseline next to Silero and Smart Turn | |
| 4 | **Scorer and report:** entity accuracy, false cut-offs, backchannel stops, barge-in time, p95 latency; HTML report with audio of every failure; JSON for CI | |
| 5 | **Run the vendors:** about 200 calls each on Sarvam, ElevenLabs, Deepgram, OpenAI Realtime and Gemini Live; degradation curves; about 50 consented human-recorded calls | |
| | *Checkpoint: each vendor has seen its own results* | |
| 6 | **Launch:** leaderboard site, docs, 2-minute demo video, first findings post | |

## Project structure

```text
VaaniTurn/
├── README.md
├── pyproject.toml
├── docs/
│   └── GLOSSARY.md          # plain-English guide to every technical term
├── src/vaaniturn/
│   ├── audio.py             # load/save, resampling, speech-active level, alignment
│   ├── dataset.py           # Calibrate-layout datasets, degrade-dataset, sweep
│   ├── cli.py               # `vaaniturn` command
│   ├── caller/              # week 2: the synthetic caller
│   │   ├── scenario.py      # scenario format, validation, line markup
│   │   ├── numbers.py       # Hindi and English number words, digit styles
│   │   ├── caller.py        # turns with ground-truth pauses and entities
│   │   ├── brain.py         # scripted lines, optional Claude rewording
│   │   ├── tts.py           # caller voices (macOS say, Indic Parler-TTS)
│   │   └── session.py       # full call against a text agent, timeline.json
│   └── phoneline/           # week 1: the phone-line simulator
│       ├── chain.py         # config, presets, the degrade() pipeline
│       ├── acoustics.py     # noise generators, SNR mixing, speakerphone echo
│       ├── codecs.py        # G.711, AMR-NB, G.723.1, Opus, iLBC, G.726
│       └── network.py       # telephone band, packet loss, jitter, concealment
├── scenarios/               # 10 Hinglish test calls with ground-truth entities
├── scripts/                 # demo clips, listening reel, spectrograms, FLEURS + WER check, caller intelligibility
└── tests/
```

Coming next: `connectors/` (week 3), `scoring/` and `report/` (week 4), `leaderboard/` (week 6).

## Relationship to Calibrate

[Calibrate](https://calibrate.artpark.ai) (ARTPARK, CC BY-SA 4.0) already benchmarks STT and TTS across 10+ Indic languages and simulates personas with LLM judges. VaaniTurn stays focused on what it lacks, phone-line realism and entity scoring, and interoperates:

- VaaniTurn reads and writes Calibrate's STT dataset layout, so any degraded set runs straight through `calibrate-agent stt`.
- Per-clip ASR results use Calibrate's `id, gt, pred, wer` columns.
- Planned: export full VaaniTurn call results in Calibrate's simulation format.

## License

Code: Apache-2.0. Datasets and recordings carry their own licenses, listed next to each.
