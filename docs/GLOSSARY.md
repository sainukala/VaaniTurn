# VaaniTurn Glossary (Plain-English Guide)

A quick reference of the technical terms used in this project, explained with everyday examples.

## Phone lines

| Term | Plain-English Meaning | Everyday Example |
| :--- | :--- | :--- |
| **8 kHz telephony** | Phone networks keep only sound up to about 3.4 kHz and store it as 8,000 samples per second. | `48kHz` is a 4K Netflix movie; `8kHz` telephony is a grainy 3G video call. |
| **Telephone band (300 to 3400 Hz)** | The slice of pitch a phone line carries. | Why "s" and "f" blur on a call, and *saath* can sound like *faat*. |
| **Codec** | The method a network uses to squeeze voice into fewer bits, and unsqueeze it at the other end. | Like zipping a file, except some detail is thrown away for good. |
| **G.711 (mu-law / A-law)** | The basic, high-quality phone codec: 64 kbit/s. India's landline network uses A-law; many SIP providers use mu-law. | The "clean" phone sound. |
| **AMR-NB** | The codec of 2G/3G mobile calls, from 12.2 kbit/s down to 4.75 kbit/s when the signal is weak. | The muffled, watery voice when someone calls from a basement. |
| **G.723.1** | Another real low-bitrate (6.3 kbit/s) phone codec. VaaniTurn uses it as a stand-in when AMR-NB isn't installed. | |
| **Opus (narrowband)** | The codec family behind app calls like WhatsApp. | A WhatsApp call on patchy Wi-Fi. |
| **VoLTE** | Voice calls over 4G. Usually clearer than 2G/3G. | |
| **SIP / SIP trunk** | The internet-phone protocol companies use to connect voice agents to real phone numbers. | The "plumbing" between a bot and the phone network. |
| **Packet / packet loss** | Calls travel as small 20 ms chunks. Some never arrive. | Words with tiny gaps or a robotic stutter. |
| **Bursty loss (Gilbert-Elliott)** | Lost packets come in clumps, not one at a time. VaaniTurn simulates this with a two-state "good line / bad line" model. | Three words vanish together when you walk past a lift. |
| **Jitter / jitter buffer** | Packets arrive at uneven times; the phone waits a little (the buffer) to line them up. Packets later than that are dropped. | A bus stop that waits 60 seconds for latecomers, then leaves. |
| **PLC (packet loss concealment)** | Guessing what a lost packet sounded like, usually by repeating the last bit of voice. | The "robot voice" during a bad call. |

## Around the caller

| Term | Plain-English Meaning | Everyday Example |
| :--- | :--- | :--- |
| **SNR (Signal-to-Noise Ratio)** | How loud the caller's voice is compared to background noise, in dB. | Quiet bedroom = high SNR (`20 dB`). Honking bus + TV = low SNR (`0–5 dB`). |
| **Speech-active level** | Loudness measured only while someone is speaking, ignoring pauses. Used so "10 dB SNR" means the same thing for chatty and pausy callers. | |
| **Babble noise** | Many voices at once, unintelligible. | A TV or a busy kirana shop in the background. |
| **Echo / SER** | The bot's own voice leaking back through the caller's speakerphone. SER (signal-to-echo ratio) says how loud the caller is compared to that echo. | The bot hears itself and thinks the caller interrupted. |
| **AEC (Acoustic Echo Cancellation)** | Removing that echo. Phones do it imperfectly, especially on cheap speakers at full volume. | |
| **RT60 (reverberation time)** | How long a room keeps ringing after a sound stops. | Bedroom with curtains: short. Empty hall: long. |
| **Clipping** | Sound too loud for the microphone gets flattened, adding harsh distortion. | Someone shouting into the phone. |

## Conversations and agents

| Term | Plain-English Meaning | Everyday Example |
| :--- | :--- | :--- |
| **Voice agent** | An AI that answers or makes phone calls: listens (STT), thinks (LLM), speaks (TTS). | A bank's loan-reminder bot. |
| **STT / ASR** | Speech-to-text: turning the caller's voice into words. | |
| **TTS** | Text-to-speech: turning the bot's reply into voice. | |
| **VAD (Voice Activity Detection)** | Detects *sound vs. silence*—nothing more. | Hears a 1-second pause during *"My pin is... uhh..."* and interrupts you. |
| **EOT (End-of-Turn) / turn detection** | Detects whether the speaker *finished their thought*. | Hears the *"uhh"* and rising tone, and waits for you to finish. |
| **False cut-off** | The bot starts talking during the caller's mid-sentence pause. | *"Mera pincode hai... ek second"*, and the bot jumps in. |
| **Backchannel** | Short listener cues while the other person is talking. The bot should keep talking. | *"Haanji, ok, theek hai"* while the bot explains. |
| **Barge-in** | Deliberately interrupting the bot. The bot must stop quickly. | *"Ruko, galat number hai!"* |
| **Code-mixing (Hinglish)** | Switching between Hindi and English inside one sentence. | *"Meri EMI next Monday tak pay kar dunga."* |
| **Entity** | A precise piece of information the call depends on. | Phone number, loan amount, pincode, name. |
| **Entity accuracy** | Whether every digit of every entity was understood correctly. | Getting 560034 as 560043 fails the call. |
| **Task success** | Whether the caller's goal was actually achieved. | The address really got updated. |
| **Scenario / persona** | A scripted test call: who the caller is, what they want, what they'll say. | "Retired teacher in Lucknow wants to change her KYC address." |
| **Synthetic caller** | A program that plays the caller, with a generated voice. | |
| **Beat** | One thing the caller says in a scenario, with when it happens and what a good agent should do. | "Give the pincode, with a pause in the middle." |
| **Ground truth** | The correct answer the scorer checks against, fixed before the call. | The pincode really is 560034. |
| **Seed (caller)** | Fixes which wording and timing the caller uses, so every vendor hears the identical call. | |
| **Intelligibility check** | Transcribing the caller's own voice to make sure a good listener could understand it. If not, the voice is at fault, not the agent. | |
| **TTS voice / Lekha, Tara, Divya** | Lekha (Hindi) and Tara (Indian English) are free female voices built into macOS; Divya is a female voice of the open-source Indic Parler-TTS model. | |

## Measuring

| Term | Plain-English Meaning | Everyday Example |
| :--- | :--- | :--- |
| **WER / CER** | Word (or character) error rate: share of words or letters the STT got wrong. | 10 words, 2 wrong = 20% WER. |
| **p50 / p95 / p99 latency** | Typical speed (`p50`) and the speed of the slowest 5% (`p95`) or 1% (`p99`) of turns. | Food delivery averaging 25 mins, but `p99` is 2 hours—those 1% hang up. |
| **Degradation curve** | A chart of how a metric worsens as the line gets worse. | WER at 30, 20, 10, 5, 0 dB SNR. |
| **Preset** | A named set of phone-line settings imitating one kind of call. | `street_traffic`, `speakerphone_home`. |
| **Seed** | A number that fixes all the randomness, so a test can be repeated exactly. | |
| **Endpointing / end-of-turn detection** | Deciding the caller has finished speaking, so the agent can reply. Too eager = cutting people off; too slow = awkward silences. | |
| **Silero VAD** | A small open-source neural network that detects speech in audio, used by most voice-agent frameworks. | |
| **Smart Turn** | An open-source model (from the Pipecat team) that listens to how an utterance ends and judges whether it sounds finished. | |
| **Pipecat / LiveKit** | Popular open-source frameworks for building voice agents. VaaniTurn connects to agents built with either. | |
| **Twilio Media Streams** | The format the Twilio phone service uses to stream a call's audio to an app over WebSocket. Most voice agents accept it, so VaaniTurn uses it to stand in for a real phone call. | |
| **`clear` message** | What an agent sends to the phone line to drop the speech it already queued, i.e. it stopped talking because it was interrupted. | |
| **Self-interruption** | The agent hears its own voice echoing back from the caller's speakerphone and stops, thinking the caller spoke. | |
| **Reference agent** | VaaniTurn's own open-source voice agent, the fixed point every vendor is compared against. | |
| **Leaderboard** | A public table ranking vendors on the same tests. | |
| **Calibrate** | ARTPARK's open-source framework for evaluating voice agents. VaaniTurn reads and writes its dataset format. | |
| **FLEURS** | Google's free multilingual read-speech dataset, used here for the Hindi WER check. | |
