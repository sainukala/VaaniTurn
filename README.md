# VaaniTurn

**An open-source crash test for voice agents on Indian phone calls.**

VaaniTurn phones your voice agent as a realistic Hindi-English caller, over a phone line that sounds like a real Indian call, and tells you exactly where the agent breaks: did the task get done, did it catch every digit of the pincode and the EMI amount, did it cut the caller off mid-sentence, did it stop talking when the caller said *"haanji"*, and how slow was it at p95.

The results feed a public, vendor-neutral leaderboard of how voice agent platforms hold up on Indian calls.

> **Status: week 4 of 6.** The phone-line simulator, the synthetic caller with 10 scenarios, live calls to agents over WebSocket (Twilio format) and LiveKit, an open-source reference agent and a turn-detection benchmark work today. Scoring and HTML reports work too; the vendor runs and the public leaderboard come next (see the plan below). Launch scope is **Hindi-English only**; other Indian languages are open to contributors after launch.

---

**First results, with audio clips: [VaaniTurn First Results](https://claude.ai/artifact/HzA7L9BzWS1qVH93Kwrd4V)** · **Test your own agent in 15 minutes: [docs/TEST_YOUR_AGENT.md](docs/TEST_YOUR_AGENT.md)**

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
4. **Connectors** *(available now)*. Talk to the agent live over WebSocket (Twilio Media Streams or raw PCM) or LiveKit, so every vendor is tested the same way. SIP is planned.
5. **Scorer and report** *(available now)*. Per-call and aggregate metrics, an HTML report with an audio clip of every failure, and JSON for CI.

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

Some misses are Whisper's, not the voice's (it writes "four eight two" as "4A2"); Divya also occasionally drops a digit or mispronounces a name (*Rekha* as *Reekha*). **Verified takes.** `python -m vaaniturn.caller.verify voices/divya_manifest.json --engine parler --seeds 3` checks every entity line this way and re-renders a different take of any line Whisper can't recover (up to 4 tries); benchmark runs use only the takes that passed (`VerifiedTTS`). For Divya over 3 seeds: 54 of 64 entity lines pass on the first take, 57 of 64 after retries. The 7 that never pass (the name *Rekha* heard as *Rikha*, one dropped "double nine" phone number, one English amount, one pincode) are listed in the manifest, and the scorer will leave them out of entity accuracy instead of blaming the agent.

A caller that a good listener can't understand would make the benchmark blame the agent, so published runs will only use a voice that passes this check, and the scorer will report entities the caller voice itself garbled separately.

## Calling a voice agent

```bash
# a local test agent, no network: try it in seconds
vaaniturn call emi_reminder --loopback naive --preset street_traffic

# any agent that accepts Twilio Media Streams over WebSocket (Pipecat, most voice platforms)
vaaniturn call emi_reminder --ws wss://your-agent.example.com/ws --preset mobile_typical

# a LiveKit agent: the caller joins the room as a participant
LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=... vaaniturn call emi_reminder --livekit wss://your-project.livekit.cloud --room test
```

VaaniTurn stands in for the phone network. It streams the caller to the agent in 20 ms frames, in real time, over the chosen phone line: the caller's speech is degraded, background noise keeps going between sentences, and on speakerphone presets the agent's own voice leaks back. The caller follows the conversation like a person: it waits for the agent's greeting, answers when the agent has finished plus a reaction time, says *haanji* or barges in while the agent talks, and carries on if the agent goes quiet.

Each call writes `call.wav` (stereo: left what the agent heard, right what it said), `events.json` (every turn, pause, entity, agent speech segment and `clear`, timed to 20 ms) and `meta.json`, and prints turn-taking scores:

| Score | Meaning |
| :--- | :--- |
| `false_cutoff_rate` | Share of pause turns where the agent started talking inside the caller's mid-sentence pause |
| `backchannel_stop_rate` | Share of *haanji* / *ok* where the agent stopped talking |
| `barge_in_success_rate`, `barge_in_yield_p50_s` | Did it stop for a real interruption, and how fast |
| `latency_p50_s`, `latency_p95_s` | Caller finishes to agent starts |
| `self_interruptions` | Agent cut itself off with no caller speech nearby (usually its own echo) |

Agents that send Twilio's `clear` when interrupted are judged by it, so finishing a sentence is never mistaken for stopping. For connections without `clear` (raw, LiveKit), stopping is judged from the agent's audio and marked approximate.

**Test agents.** `--loopback naive|careful|stubborn` are built-in agents with known habits, used to check that the scores catch what they should. With the EMI scenario on a clean line: *naive* cuts in on every pause (`false_cutoff_rate` 1.0), *careful* passes everything, *stubborn* never yields (`barge_in_success_rate` 0). On `speakerphone_home`, even *careful* interrupts itself as it hears its own echo. `python -m vaaniturn.call.testserver` serves one over a real WebSocket.

### Reference agent (open models, runs on a laptop)

`agents/pipecat_reference/bot.py` is a complete Pipecat voice agent with no paid APIs: Silero VAD and Smart Turn v3 for turn-taking, Whisper large-v3-turbo on Apple MLX for Hindi speech recognition, Gemma 3 4B through Ollama, and Kokoro's Hindi female voice. It is the baseline vendors are compared against, and an example of pointing any Pipecat bot at VaaniTurn.

```bash
uv venv -p 3.11 .venv-agent && uv pip install -p .venv-agent -e '.[agent]'
ollama pull gemma3:4b
.venv-agent/bin/python agents/pipecat_reference/bot.py --port 8765
vaaniturn call emi_reminder --ws ws://127.0.0.1:8765/ws --preset clean_8k
```

First result (EMI reminder, clean line): no false cut-offs, barge-in yield 0.4 s, response latency 2.0 s p50 and 4.1 s p95, and it **stopped talking on every *haanji*** (backchannel stop rate 1.0), which is Pipecat's default: any detected speech interrupts the bot. On a 16 GB Mac, gpt-oss:20b is too large to run beside Whisper (speech recognition slows to ~20 s per sentence); Gemma 3 4B fits.

### Turn detection on Indian phone audio

`python -m vaaniturn.vad.bench` (in `.venv-agent`) plays every caller turn of the 10 scenarios (2 seeds, 100 turns) through four phone lines to three end-of-turn detectors, each fed 20 ms at a time: an energy VAD written from scratch, Silero VAD, and Silero + Smart Turn v3. The energy and Silero detectors end the turn after 0.8 s of silence; Smart Turn is asked after 0.2 s of silence whether the utterance sounds finished, with a 3 s fallback.

| Line | Detector | Cut in during a mid-sentence pause | End-of-turn delay p50 | Waited for 3 s fallback | False start in noise |
| :--- | :--- | ---: | ---: | ---: | ---: |
| clean_8k | Energy (from scratch) | 100% | 0.73 s | 0% | 0% |
| clean_8k | Silero VAD | 77% | 0.84 s | 0% | 0% |
| clean_8k | Silero + Smart Turn v3 | 86% | 0.26 s | 28% | 0% |
| mobile_typical | Energy (from scratch) | 100% | 0.68 s | 0% | 5% |
| mobile_typical | Silero VAD | 68% | 0.93 s | 0% | 0% |
| mobile_typical | Silero + Smart Turn v3 | 91% | 0.35 s | 11% | 0% |
| street_traffic | Energy (from scratch) | 82% | 0.73 s | 5% | 40% |
| street_traffic | Silero VAD | 73% | 0.85 s | 0% | 0% |
| street_traffic | Silero + Smart Turn v3 | 77% | 0.27 s | 21% | 0% |
| weak_signal_2g | Energy (from scratch) | 100% | 0.69 s | 0% | 1% |
| weak_signal_2g | Silero VAD | 73% | 0.91 s | 0% | 0% |
| weak_signal_2g | Silero + Smart Turn v3 | 91% | 0.33 s | 7% | 0% |

What it shows: a Hindi caller's hesitation (*"पिनकोड है... एक second..."*, 1 to 1.6 s) beats every silence-based detector, and Smart Turn, which ends real turns fastest, still judges most of these hesitations as finished, while sometimes judging finished turns as unfinished. The from-scratch energy VAD false-starts on 40% of street-noise lead-ins; the neural detectors don't. Caveat: the caller here is synthetic (Lekha with Tara for digits); week 5 repeats this on consented human recordings.

## Benchmarks and reports

```bash
# call an agent with every scenario on two phone lines, then score and build the report
vaaniturn bench runs/my_agent --ws wss://my-agent.example.com/ws --preset clean_8k --preset mobile_typical --judge ollama

# re-score recordings (e.g. with a different judge) without calling again
vaaniturn score runs/my_agent --judge claude
```

Calls run first and scoring afterwards, so transcription never competes with a live agent on the same machine. Each call gets `score.json` and `report.html`; the run gets `index.html` (results per phone line and scenario, links to every call) and `report.json` for CI.

How a call is scored:

| Part | How |
| :--- | :--- |
| Agent transcript | The agent's voiced stretches are transcribed with local Whisper (language detected per turn, since agents often answer Hinglish callers in English) |
| Entity accuracy | For every entity the caller gives, the agent's replies up to two caller turns later are searched, in code, for that exact value however it was spoken or transcribed (digits, Hindi or English number words, "double nine"). Result: correct, wrong (a different value was read back) or not confirmed. Entities the caller's own voice failed to make clear are excluded |
| Task success | A judge model checks each scenario's success criteria against the transcript (`--judge ollama` free and local, or `--judge claude`). A call only counts as a success if the judge agrees **and** every expected entity was read back exactly: small judges are lenient about details they can't check |
| Turn-taking | As in `vaaniturn call` (cut-ins during pauses, stopping on *haanji*, barge-ins, latency, self-interruptions) |
| Failures | Every failure has a time span; the report embeds a clip of that moment |

**First full baseline: the reference agent** (Pipecat + Gemma 3 4B, all local), 10 scenarios on `clean_8k` and `mobile_typical`, caller Lekha + Tara:

| Phone line | Task success | Entities right | Cut in on pause | Stopped on *haanji* | Yielded to barge-in | Reply p50 | Reply p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_8k | 20% | 37% | 20% | 75% | 100% | 1.8 s | 4.5 s |
| mobile_typical | 0% | 21% | 20% | 100% | 100% | 1.9 s | 4.7 s |

Its most common failures: not confirming a number (19), slow replies over 3 s (16), stopping on *haanji* (14), reading back a wrong number (8). In the first run it also answered in English most of the time despite its instructions; a stricter prompt fixed that, and this table is from the fixed agent. The judge alone would have passed 70% of calls; with exact entity checks, 10% pass.


**First vendor run: Sarvam Voice Agents (Samvaad)**, connected through Sarvam's own SDK (`--samvaad org/workspace/app`), configured with the standard instructions (`agents/AGENT_INSTRUCTIONS.md`). *Early results: one seed per scenario, synthetic caller; to be shared with Sarvam's team before wider publication.*

![First results](docs/img/first_results.png)

Same 10 scenarios, Divya caller (open-source voice), clean 8 kHz line:

| Agent | Task success | Numbers right | Cut in on pause | Talked over caller | Stopped on *haanji* | Barge-in: stopped in time | Barge-in yield (median) | Reply p50 / p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sarvam Voice Agents | 0 / 10 | 16% | 100% | 26 times | **0%** | 0 / 5 | 5.7 s | **1.0 s** / 4.3 s |
| Reference (Pipecat + Gemma 3 4B) | 1 / 10 | 16% | 60% | 8 times | 100% | **5 / 5** | **0.4 s** | 1.2 s / 2.2 s |

With the Mac caller voice on a typical mobile line, Sarvam yielded to 4 of 5 barge-ins (median 0.8 s), cut in on 80% of pauses and got 26% of numbers right; its own speech recognition (from the transcript its SDK returns) heard 11 of 21 of the caller's numbers correctly, and 7 of 21 with Divya. Results moving this much with the caller's voice is itself a finding: published comparisons need several voices and human recordings, which is what week 5 adds next. Total Sarvam cost so far: about ₹105 (30 billed minutes).

---

## Six-week build plan

| Week | Deliverable | Status |
| :--- | :--- | :--- |
| 1 | **Phone-line simulator:** 8 kHz, G.711 and AMR-NB codecs, packet loss, background noise, speakerphone echo. Checked by ear and by the WER drop on public Hindi audio | Done: WER rises from 31% (clean) to 52% (typical mobile) and 93% (worst case) |
| 2 | **Synthetic caller and scenarios:** Hinglish caller with a female voice; pauses, *haanji* backchannels and barge-ins; 10 scenarios (EMI reminder, KYC, delivery) with ground-truth entities | Done; voice chosen (Divya) |
| | *Checkpoint: one full call runs end to end against a Pipecat agent* | |
| 3 | **Connectors and baselines:** WebSocket, Pipecat and LiveKit connectors; a reference agent on open models; a from-scratch VAD baseline next to Silero and Smart Turn | Done; first full Pipecat call scored (the week 2 checkpoint) |
| 4 | **Scorer and report:** entity accuracy, false cut-offs, backchannel stops, barge-in time, p95 latency; HTML report with audio of every failure; JSON for CI | Done; reference agent baseline: 10% task success, 29% entities right |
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
│   ├── call/                # week 3: live calls
│   │   ├── runner.py        # streams the caller, follows the agent, records events
│   │   ├── connectors.py    # loopback and WebSocket (Twilio / raw)
│   │   ├── livekit_conn.py  # LiveKit participant
│   │   ├── uplink.py        # noise bed and live speakerphone echo
│   │   ├── loopback.py      # test agents with known habits
│   │   └── testserver.py    # a test agent over a real WebSocket
│   ├── scoring/             # transcripts, entity read-back, turn-taking, task judge, failures
│   ├── report/              # HTML pages and report.json
│   ├── vad/                 # end-of-turn detectors and their benchmark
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
├── agents/pipecat_reference/  # open-model reference agent
├── scenarios/               # 10 Hinglish test calls with ground-truth entities
├── scripts/                 # demo clips, listening reel, spectrograms, FLEURS + WER check, caller intelligibility
└── tests/
```

Coming next: vendor runs (week 5) and the `leaderboard/` site (week 6).

## Relationship to Calibrate

[Calibrate](https://calibrate.artpark.ai) (ARTPARK, CC BY-SA 4.0) already benchmarks STT and TTS across 10+ Indic languages and simulates personas with LLM judges. VaaniTurn stays focused on what it lacks, phone-line realism and entity scoring, and interoperates:

- VaaniTurn reads and writes Calibrate's STT dataset layout, so any degraded set runs straight through `calibrate-agent stt`.
- Per-clip ASR results use Calibrate's `id, gt, pred, wer` columns.
- Planned: export full VaaniTurn call results in Calibrate's simulation format.

## License

Code: Apache-2.0. Datasets and recordings carry their own licenses, listed next to each.
