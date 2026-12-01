"""VaaniTurn's reference voice agent: Pipecat on open models, fully local, no paid APIs.

    Speech in:      Twilio Media Streams over WebSocket (what VaaniTurn's connector sends)
    Speech start:   Silero VAD
    Turn end:       Smart Turn v3 (Pipecat's default stop strategy)
    Transcription:  Whisper large-v3-turbo on Apple MLX, Hindi
    Brain:          Gemma 3 4B through Ollama (fits next to Whisper on a 16 GB Mac; gpt-oss:20b does not)
    Voice:          Kokoro, Hindi female voice hf_alpha

Run it (from the repo root, in the .venv-agent environment):

    .venv-agent/bin/python agents/pipecat_reference/bot.py --port 8765
    vaaniturn call emi_reminder --ws ws://127.0.0.1:8765/ws

It is a baseline to compare vendors against and a working example of plugging any
Pipecat bot into VaaniTurn: only the transport and serializer lines matter for that.
"""

from __future__ import annotations

import argparse
import os

import uvicorn
from fastapi import FastAPI, WebSocket
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.whisper.stt import MLXModel, WhisperSTTServiceMLX
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport

SYSTEM_PROMPT = """You are a polite customer-service voice agent for an Indian company, on a phone call with a Hindi-speaking caller.
ALWAYS reply in Hindi written in Devanagari script. You may keep common English words (EMI, OTP, payment, order, card)
in Latin letters, but never reply fully in English. Do not use bullet points, dashes, emoji or markdown: your words are spoken aloud.
Keep every reply to one or two short sentences.
When the caller gives a phone number, pincode, OTP, card digits or an amount, repeat it back to confirm,
writing digits as numerals, for example: "आपका नंबर 98456 21073 है, सही है?"
Never invent account details. If you do not know something, say you will arrange a call back.
Example reply: जी, आपकी EMI 15300 रुपये की है। आप कब तक payment कर पाएँगे?"""

app = FastAPI()
ARGS: argparse.Namespace


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    transport_type, call = await parse_telephony_websocket(websocket)
    logger.info(f"call connected via {transport_type}: {call}")
    serializer = TwilioFrameSerializer(stream_sid=call["stream_id"], call_sid=call.get("call_id"),
                                       params=TwilioFrameSerializer.InputParams(auto_hang_up=False))
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True,
                                      add_wav_header=False, serializer=serializer),
    )
    stt = WhisperSTTServiceMLX(settings=WhisperSTTServiceMLX.Settings(model=MLXModel.LARGE_V3_TURBO,
                                                                      language=Language.HI))
    llm = OLLamaLLMService(settings=OLLamaLLMService.Settings(
        model=ARGS.model, system_instruction=SYSTEM_PROMPT, max_tokens=200,
        extra={"reasoning_effort": "low"} if ARGS.model.startswith("gpt-oss") else {}))
    tts = KokoroTTSService(settings=KokoroTTSService.Settings(voice=ARGS.voice, language=Language.HI))

    context = LLMContext()
    pair = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()))
    pipeline = Pipeline([transport.input(), stt, pair.user(), llm, tts, transport.output(), pair.assistant()])
    task = PipelineTask(pipeline, params=PipelineParams(audio_in_sample_rate=8000, audio_out_sample_rate=8000,
                                                        enable_metrics=True))

    @transport.event_handler("on_client_disconnected")
    async def _gone(transport, client):
        await task.cancel()

    await PipelineRunner(handle_sigint=False).run(task)


def main() -> None:
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "gemma3:4b"))
    p.add_argument("--voice", default="hf_alpha", help="Kokoro voice; hf_alpha and hf_beta are Hindi female")
    ARGS = p.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
