"""
Azure ASR + OpenAI LLM + ElevenLabs TTS Voice Assistant
Architecture: Twilio Voice -> Azure Speech-to-Text -> GPT-4o -> ElevenLabs -> Twilio
"""

import os
import json
import base64
import asyncio
import audioop
import queue as threading_queue
import threading
from typing import Optional

from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse, JSONResponse
import azure.cognitiveservices.speech as speechsdk
from elevenlabs.client import ElevenLabs
from openai import AsyncOpenAI
from dotenv import load_dotenv
from twilio.twiml.voice_response import VoiceResponse, Connect

load_dotenv()

# ========== 1. CONFIG ==========

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "eastus")
AZURE_LANGUAGE = os.getenv("AZURE_RECOGNITION_LANGUAGE", "zh-CN")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
PORT = int(os.getenv("PORT", 5050))

SYSTEM_MESSAGE = (
    "你是一个 helpful 的 AI 语音助手。回答要简洁自然，适合语音交流，"
    "避免使用 markdown、列表、代码块等格式。"
)

for required, name in [(OPENAI_API_KEY, "OPENAI_API_KEY"),
                       (AZURE_SPEECH_KEY, "AZURE_SPEECH_KEY"),
                       (ELEVENLABS_API_KEY, "ELEVENLABS_API_KEY")]:
    if not required:
        raise ValueError(f"Missing {name} in environment")

app = FastAPI()
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

SENTENCE_ENDINGS = frozenset(
    {".", "?", "!", "。", "？", "！", "\n", ";", "；", ":", "："})


# ========== 2. AUDIO UTILS ==========

def decode_twilio_audio(base64_pcmu: str) -> bytes:
    """Twilio PCMU (8000Hz, 8bit) -> PCM16 (8000Hz, 16bit)"""
    return audioop.ulaw2lin(base64.b64decode(base64_pcmu), 2)


def upsample_8k_to_16k(pcm16_8k: bytes) -> bytes:
    """PCM16 8000Hz -> PCM16 16000Hz"""
    return audioop.ratecv(pcm16_8k, 2, 1, 8000, 16000, None)[0]


def encode_twilio_audio(pcm16_8k: bytes) -> str:
    """PCM16 8000Hz -> base64 PCMU"""
    return base64.b64encode(audioop.lin2ulaw(pcm16_8k)).decode("utf-8")


# ========== 3. AZURE ASR ENGINE ==========

class AzureASREngine:
    """Azure 流式语音识别 (PushAudioInputStream + Continuous Recognition)"""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.text_queue: asyncio.Queue[str] = asyncio.Queue()
        self.speech_started = asyncio.Event()
        self._running = False

        cfg = speechsdk.SpeechConfig(
            subscription=AZURE_SPEECH_KEY, region=AZURE_SPEECH_REGION)
        cfg.speech_recognition_language = AZURE_LANGUAGE

        fmt = speechsdk.audio.AudioStreamFormat(
            samples_per_second=16000, bits_per_sample=16, channels=1)
        self.push_stream = speechsdk.audio.PushAudioInputStream(
            stream_format=fmt)
        audio_cfg = speechsdk.audio.AudioConfig(stream=self.push_stream)

        self.recognizer = speechsdk.SpeechRecognizer(
            speech_config=cfg, audio_config=audio_cfg)

        self.recognizer.recognized.connect(self._on_recognized)
        self.recognizer.recognizing.connect(self._on_recognizing)
        self.recognizer.speech_start_detected.connect(self._on_speech_start)
        self.recognizer.canceled.connect(self._on_canceled)

    def _on_recognizing(self, evt):
        if evt.result.text:
            print(f"[ASR interim] {evt.result.text}")

    def _on_recognized(self, evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            text = evt.result.text.strip()
            if text:
                print(f"[ASR final] {text}")
                asyncio.run_coroutine_threadsafe(
                    self.text_queue.put(text), self.loop)

    def _on_speech_start(self, evt):
        print("[ASR] Speech start detected")
        self.speech_started.set()
        asyncio.run_coroutine_threadsafe(self._reset_speech_event(), self.loop)

    async def _reset_speech_event(self):
        await asyncio.sleep(0.3)
        self.speech_started.clear()

    def _on_canceled(self, evt):
        details = speechsdk.CancellationDetails(evt.result)
        print(f"[ASR cancel] {details.reason}: {details.error_details}")

    def start(self):
        if not self._running:
            self.recognizer.start_continuous_recognition()
            self._running = True

    def stop(self):
        if self._running:
            self.recognizer.stop_continuous_recognition()
            self.push_stream.close()
            self._running = False

    def push_audio(self, pcm16_16k: bytes):
        self.push_stream.write(pcm16_16k)

    async def get_text(self) -> str:
        return await self.text_queue.get()

    async def wait_speech_start(self, timeout: float = 0.1) -> bool:
        try:
            await asyncio.wait_for(self.speech_started.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False


# ========== 4. ELEVENLABS TTS ENGINE ==========

class ElevenLabsTTSEngine:
    """ElevenLabs 流式语音合成 (句子级流式)"""

    # ElevenLabs 输出格式。
    # "ulaw_8000": 直接输出 Twilio 兼容格式，无需转换
    # "pcm_16000": 需要 audioop 转换，兼容性更好
    OUTPUT_FORMAT = "pcm_16000"

    def __init__(self):
        self.client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        self.voice_id = ELEVENLABS_VOICE_ID
        self._cancelled = threading.Event()

    async def synthesize_stream(self, text: str):
        """
        流式合成文本。返回 async generator，每次 yield 一个 PCMU chunk。
        在线程中调用 ElevenLabs API，通过 queue 桥接到 asyncio。
        """
        if not text.strip():
            return

        print(f"[TTS] {text[:60]}...")
        self._cancelled.clear()

        thread_q = threading_queue.Queue()

        def synth_thread():
            try:
                audio_stream = self.client.text_to_speech.stream(
                    voice_id=self.voice_id,
                    text=text,
                    model_id="eleven_multilingual_v2",
                    output_format=self.OUTPUT_FORMAT,
                )
                for chunk in audio_stream:
                    if self._cancelled.is_set():
                        break
                    if isinstance(chunk, bytes):
                        thread_q.put(chunk)
            except Exception as e:
                print(f"[TTS thread error] {e}")
            finally:
                thread_q.put(None)

        threading.Thread(target=synth_thread, daemon=True).start()

        ratecv_state = None

        while True:
            chunk = await asyncio.get_event_loop().run_in_executor(None, thread_q.get)
            if chunk is None:
                break
            if self._cancelled.is_set():
                break

            if self.OUTPUT_FORMAT == "ulaw_8000":
                yield chunk
            else:
                pcm_8k, ratecv_state = audioop.ratecv(
                    chunk, 2, 1, 16000, 8000, ratecv_state)
                pcmu = audioop.lin2ulaw(pcm_8k)
                yield pcmu

    def cancel(self):
        self._cancelled.set()


# ========== 5. HTTP ROUTES ==========

@app.get("/", response_class=JSONResponse)
async def index():
    return {"message": "Azure ASR + ElevenLabs TTS Voice Assistant"}


@app.api_route("/incoming-call", methods=["GET", "POST"])
async def incoming_call(request: Request):
    response = VoiceResponse()
    response.say("正在为您连接 AI 语音助手，请稍候", voice="Google.zh-CN-Chirp3-HD-Aoede")
    response.pause(length=1)
    response.say("您可以开始说话了", voice="Google.zh-CN-Chirp3-HD-Aoede")

    host = request.url.hostname
    connect = Connect()
    connect.stream(url=f"wss://{host}/media-stream")
    response.append(connect)
    return HTMLResponse(content=str(response), media_type="application/xml")


@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    print("[WS] Connected")

    loop = asyncio.get_event_loop()

    asr = AzureASREngine(loop)
    tts = ElevenLabsTTSEngine()
    asr.start()

    stream_sid: Optional[str] = None
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    is_speaking = False

    async def send_audio(pcmu: bytes):
        if stream_sid:
            await websocket.send_json({
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": base64.b64encode(pcmu).decode("utf-8")}
            })

    async def clear_buffer():
        if stream_sid:
            await websocket.send_json({"event": "clear", "streamSid": stream_sid})

    # ---------- Coroutine 1: Receive from Twilio ----------

    async def twilio_receiver():
        nonlocal stream_sid
        try:
            async for msg in websocket.iter_text():
                data = json.loads(msg)
                if data["event"] == "media":
                    pcm16_8k = decode_twilio_audio(data["media"]["payload"])
                    pcm16_16k = upsample_8k_to_16k(pcm16_8k)
                    asr.push_audio(pcm16_16k)
                elif data["event"] == "start":
                    stream_sid = data["start"]["streamSid"]
                    print(f"[Stream] {stream_sid}")
        except Exception as e:
            print(f"[Receiver Error] {e}")
        finally:
            asr.stop()

    # ---------- Coroutine 2: Main conversation loop ----------

    async def conversation_loop():
        while True:
            user_text = await asr.get_text()
            if not user_text:
                continue

            print(f"[User] {user_text}")
            messages.append({"role": "user", "content": user_text})
            await ai_turn()

    # ---------- AI Turn: LLM + TTS + Interrupt ----------

    async def ai_turn():
        nonlocal is_speaking
        is_speaking = True

        sentence_q: asyncio.Queue[Optional[str]] = asyncio.Queue()

        llm_task = asyncio.create_task(llm_producer(sentence_q))
        tts_task = asyncio.create_task(tts_consumer(sentence_q))
        interrupt_task = asyncio.create_task(interrupt_watcher())

        done, pending = await asyncio.wait(
            [llm_task, tts_task, interrupt_task],
            return_when=asyncio.FIRST_COMPLETED
        )

        for t in pending:
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass

        was_interrupted = False
        for t in done:
            if t == interrupt_task and t.result() is True:
                was_interrupted = True
                break

        if was_interrupted:
            print("[Interrupt]")
            tts.cancel()
            await clear_buffer()
            while not sentence_q.empty():
                try:
                    sentence_q.get_nowait()
                except asyncio.QueueEmpty:
                    break

        is_speaking = False

    async def llm_producer(q: asyncio.Queue):
        """Stream LLM output, split into sentences."""
        try:
            response = await openai_client.chat.completions.create(
                model="gpt-4o", messages=messages, stream=True
            )

            buffer = ""
            full_text = ""

            async for chunk in response:
                delta = chunk.choices[0].delta.content
                if not delta:
                    continue

                full_text += delta
                buffer += delta

                i = 0
                while i < len(buffer):
                    if buffer[i] in SENTENCE_ENDINGS:
                        sentence = buffer[: i + 1].strip()
                        buffer = buffer[i + 1:]
                        i = 0
                        if sentence:
                            await q.put(sentence)
                    else:
                        i += 1

            if buffer.strip():
                await q.put(buffer.strip())

            messages.append({"role": "assistant", "content": full_text})
            await q.put(None)

        except Exception as e:
            print(f"[LLM Error] {e}")
            await q.put(None)

    async def tts_consumer(q: asyncio.Queue):
        """Consume sentences, stream TTS, send audio to Twilio."""
        try:
            while True:
                sentence = await q.get()
                if sentence is None:
                    break

                async for pcmu in tts.synthesize_stream(sentence):
                    await send_audio(pcmu)

        except Exception as e:
            print(f"[TTS Consumer Error] {e}")

    async def interrupt_watcher() -> bool:
        """Return True if user interrupts (starts speaking while AI is speaking)."""
        while True:
            if await asr.wait_speech_start(timeout=0.1):
                if is_speaking:
                    return True
            await asyncio.sleep(0.05)
        return False

    # ---------- Run ----------

    try:
        await asyncio.gather(twilio_receiver(), conversation_loop())
    except Exception as e:
        print(f"[WS Error] {e}")
    finally:
        asr.stop()
        print("[WS] Disconnected")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
