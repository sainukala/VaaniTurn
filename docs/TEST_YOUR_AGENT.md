# Test your own voice agent with VaaniTurn

VaaniTurn calls your agent as a Hindi-English caller over a simulated Indian phone line, then
tells you where it broke: cut-ins during the caller's pauses, stopping on *haanji*, ignored
barge-ins, misheard numbers, slow replies. It takes about 15 minutes for the 10 built-in scenarios
on one phone line, and gives you an HTML report with an audio clip of every failure.

## 1. Install (macOS or Linux, Python 3.11+)

```bash
git clone https://github.com/sainukala/VaaniTurn.git && cd VaaniTurn
uv venv && uv pip install -e '.[dev,wer]'      # or: python -m venv .venv && pip install -e '.[dev,wer]'
brew install ffmpeg opencore-amr                 # Linux: apt install ffmpeg libopencore-amrnb0
vaaniturn presets                                # should say "real AMR-NB" and "ffmpeg: found"
```

Try it with no agent at all, using a built-in test agent:

```bash
vaaniturn bench runs/try --loopback naive --preset clean_8k --scenario emi_reminder
open runs/try/index.html
```

## 2. Set your agent up the standard way

For results you can compare with others, configure your agent with the standard instructions in
[`agents/AGENT_INSTRUCTIONS.md`](../agents/AGENT_INSTRUCTIONS.md): Hindi with English allowed, a
female Hindi voice, no tools. (You can of course also test your production agent as it is.)

## 3. Connect it

Pick the way your agent already takes calls.

**Any agent that accepts Twilio Media Streams over WebSocket** (Pipecat with `TwilioFrameSerializer`,
and most voice platforms' "connect your own telephony" option):

```bash
vaaniturn bench runs/my_agent --ws wss://my-agent.example.com/ws --protocol twilio \
  --preset clean_8k --preset mobile_typical
```

VaaniTurn behaves like Twilio: it sends `connected`, `start` and 20 ms `media` messages
(8 kHz mu-law), plays back the `media` you send, honours `clear`, and echoes `mark`.

**Raw PCM over WebSocket**: `--ws ws://host/path --protocol raw --sample-rate 16000`
(binary 16-bit mono frames both ways; send `{"event": "clear"}` as text when you stop talking).

**LiveKit agents**: VaaniTurn joins a room as a participant.

```bash
export LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
vaaniturn bench runs/my_agent --livekit wss://my-project.livekit.cloud --room vaaniturn-test
```

**Sarvam Voice Agents (Samvaad)**: no phone number needed. Create and commit the agent, create a
Voice Agents API key, store it in the Keychain, and pass the three IDs from Deploy → Deploy with Code:

```bash
pip install sarvam-conv-ai-sdk
security add-generic-password -a "$USER" -s vaaniturn-sarvam -w     # paste the key when asked
vaaniturn bench runs/my_samvaad --samvaad <org_id>/<workspace_id>/<app_id> --preset mobile_typical
```

Sarvam bills ₹3.50 per started minute; the 10 scenarios take about 14 billed minutes per phone line.

## 4. Read the report

Open `runs/my_agent/index.html`. Each call has its own page with a timeline, every failure with a
clip of that moment, the number checks and the transcript. `report.json` has the same numbers for CI.

Options worth knowing:

| Option | What it does |
| :--- | :--- |
| `--preset` | Phone line: `clean_8k`, `volte_good`, `mobile_typical`, `weak_signal_2g`, `street_traffic`, `speakerphone_home`, `app_call_wifi`, `worst_case` |
| `--seeds 3` | Three variations of every call (different wordings and timings) |
| `--judge ollama` | Free local task-success judge (needs Ollama with `gemma3:4b`); `--judge claude` uses Claude |
| `--engine parler --voice Divya` | The open-source caller voice used for published results (see README) |

## 5. Share your results

Open an issue or pull request with your `report.json` and the agent set-up you used. Results that
follow the standard set-up go on the public leaderboard; vendors see their own results before they
are published.
