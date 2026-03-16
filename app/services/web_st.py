import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import json

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import StreamingResponse
from faster_whisper import WhisperModel

from app.config.logger import logger
from app.config.settings import MODEL_DEVICE, MODEL_PATH
from pydantic import BaseModel


# ======================================================
# Model loading (CPU-safe)
# ======================================================
def load_model():
    logger.info(f"Loading Whisper model {MODEL_PATH} on {MODEL_DEVICE}...")
    model = WhisperModel(
        MODEL_PATH,                 # e.g. "large-v3-turbo" or "medium"
        device="cuda",        # "cpu"
        compute_type="float16"         # best for CPU
    )
    logger.info("Whisper model loaded successfully")
    return model


model = load_model()


# ======================================================
# Audio / Streaming config
# ======================================================
SAMPLE_RATE = 16000

CHUNK_SECONDS = 1.0                 # faster feedback
OVERLAP_SECONDS = 0.75              # strong overlap for stability

CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SECONDS)
OVERLAP_SAMPLES = int(SAMPLE_RATE * OVERLAP_SECONDS)

SILENCE_THRESHOLD = 0.003            # RMS threshold
SILENCE_CHUNKS_TO_LOCK = 2           # ~2s silence

executor = ThreadPoolExecutor(max_workers=1)
ws_transcribe_router = APIRouter(tags=["transcribe-ws"])


# ======================================================
# Streaming state
# ======================================================
class WhisperStreamingState:
    def __init__(self):
        self.buffer = deque()
        self.confirmed_text = ""
        self.partial_text = ""
        self.silence_chunks = 0

    def add_audio(self, audio: np.ndarray):
        self.buffer.extend(audio)

    def get_chunk(self) -> Optional[np.ndarray]:
        if len(self.buffer) >= CHUNK_SAMPLES:
            audio = np.array(
                list(self.buffer)[:CHUNK_SAMPLES],
                dtype=np.float32
            )

            # keep overlap
            for _ in range(CHUNK_SAMPLES - OVERLAP_SAMPLES):
                self.buffer.popleft()

            return audio
        return None


# ======================================================
# Silence detection
# ======================================================
def is_silence(audio: np.ndarray) -> bool:
    rms = np.mean(np.abs(audio))
    return rms < SILENCE_THRESHOLD


# ======================================================
# Word-delta (robust)
# ======================================================
def word_delta(new_text: str, confirmed_text: str) -> str:
    new_words = new_text.strip().split()
    old_words = confirmed_text.strip().split()

    i = 0
    while i < min(len(new_words), len(old_words)):
        if new_words[i] != old_words[i]:
            break
        i += 1

    return " ".join(new_words[i:])


# ======================================================
# Faster-Whisper decode
# ======================================================
def transcribe_chunk(audio_array: np.ndarray, language: Optional[str]) -> str:
    if len(audio_array) < SAMPLE_RATE * 0.5:
        return ""

    audio_array = audio_array.astype(np.float32)
    audio_array /= max(1e-8, np.abs(audio_array).max())
    segments, info = model.transcribe(
        audio_array,

        # Language
        language=language or "en",
        task="transcribe",

        # Decoding
        beam_size=1,
        patience=1.0,
        temperature=0.0,
        length_penalty=1.0,
        repetition_penalty=1.0,

        # Silence / speech detection
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,

        # VAD (optional)
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=700,
            speech_pad_ms=200
        ),

        # Prompt (optional, use carefully)
        initial_prompt=None,

        # Output control
        word_timestamps=False
    )
    #     initial_prompt=(
    #     "This is a live transcription of a technical conversation. "
    #     "The speaker talks clearly and does not use filler words."
    #     "Dont hallucinate or make up words, if you are not sure about a word, just skip it."
    #     "Your job is to transcribe the audio as accurately as possible, even if it means leaving some parts blank."
    #     "Don't add extra words "
    # ),
    

    text = " ".join(seg.text for seg in segments).strip()

    print(f"Segments:@@@@@@@@@@@@@@@@@@@@ {text}")
    return text

# ======================================================
# WebSocket Endpoint
# ======================================================
@ws_transcribe_router.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connected")

    state = WhisperStreamingState()
    language = None

    try:
        await websocket.send_json({
            "type": "ready",
            "message": "Streaming transcription started"
        })

        while True:
            data = await websocket.receive_json()

            # -----------------------
            # Config
            # -----------------------
            if data["type"] == "config":
                language = data.get("language")
                logger.info(f"Language set to {language}")

            # -----------------------
            # Audio
            # -----------------------
            elif data["type"] == "audio":
                audio_bytes = base64.b64decode(data["audio"])
                audio = (
                    np.frombuffer(audio_bytes, dtype=np.int16)
                    .astype(np.float32) / 32768.0
                )

                state.add_audio(audio)

                while True:
                    chunk = state.get_chunk()
                    if chunk is None:
                        break

                    if is_silence(chunk):
                        state.silence_chunks += 1
                        if (
                            state.silence_chunks >= SILENCE_CHUNKS_TO_LOCK
                            and state.partial_text
                        ):
                            state.confirmed_text = state.partial_text
                        continue
                    else:
                        state.silence_chunks = 0

                    loop = asyncio.get_event_loop()
                    text = await loop.run_in_executor(
                        executor,
                        transcribe_chunk,
                        chunk,
                        language
                    )

                    if not text or text == state.partial_text:
                        continue

                    delta = word_delta(text, state.confirmed_text)
                    if delta:
                        state.partial_text = text
                        await websocket.send_json({
                            "type": "partial",
                            "text": delta
                        })

            # -----------------------
            # End
            # -----------------------
            elif data["type"] == "end":
                await websocket.send_json({
                    "type": "final",
                    "text": state.confirmed_text or state.partial_text
                })
                break

    except WebSocketDisconnect as e:
        print("Websocket disconnected",str(e))
        logger.info(f"WebSocket disconnected{e}")

    except Exception as e:
        logger.exception("WebSocket error")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })

    finally:
        logger.info("WebSocket closed")


# ======================================================
# Response Models
# ======================================================
class TranscribeResponse(BaseModel):
    transcription: str


# ======================================================
# Generator for streaming transcription
# ======================================================
async def transcribe_stream_generator(audio_path: str, language: Optional[str]):
    """Generator function that yields transcription results as they're generated"""
    import os

    try:
        logger.info(f"Starting streaming transcription for {audio_path}")

        segments, info = model.transcribe(
            audio_path,
            language=language or "en",
            task="transcribe",
            beam_size=1,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=700,
                speech_pad_ms=200
            )
        )

        accumulated_text = ""

        for segment in segments:
            # Accumulate text
            accumulated_text += (" " if accumulated_text else "") + segment.text.strip()

            # Send partial result as SSE event
            yield f"data: {json.dumps({'type': 'partial', 'text': accumulated_text})}\n\n"

        # Send final result
        yield f"data: {json.dumps({'type': 'final', 'text': accumulated_text})}\n\n"
        logger.info(f"Streaming transcription completed")

    except Exception as e:
        logger.error(f"Error during streaming transcription: {e}")
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    finally:
        # Clean up temporary file
        if os.path.exists(audio_path):
            os.remove(audio_path)


# ======================================================
# File Upload Endpoint (Streaming)
# ======================================================
@ws_transcribe_router.post("/transcribe")
async def transcribe_file(file: UploadFile = File(...), lang: str | None = None):
    """
    Transcribe an uploaded audio file using Whisper with streaming response.
    Supports common audio formats (wav, mp3, m4a, etc.)
    Returns results as Server-Sent Events (SSE) for real-time transcription.
    """
    import tempfile

    # Read the uploaded file
    audio_bytes = await file.read()

    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        audio_path = tmp.name

    logger.info(f"Processing file for streaming transcription: {file.filename}")

    # Return streaming response
    return StreamingResponse(
        transcribe_stream_generator(audio_path, lang),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
