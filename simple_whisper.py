"""
Whisper Large Turbo v3 - WebSocket Speech-to-Text Server

RAW AUDIO MODE - faster-whisper only.
No noise cancellation, VAD, or filtering. Audio goes directly to Whisper.

Usage:
    python new_whisper.py

WebSocket:
    ws://localhost:8004/stream/asr?language=en&temperature=0.0

Query Parameters:
    - language: Language code (en, auto, zh, es, fr, de, ja, ko, etc.)
    - temperature: Sampling temperature (0.0 = greedy, 0.2 = more diverse)
    - buffer_duration_ms: Buffer size in milliseconds (default: 4000)
"""

import asyncio
import json
import logging
import os
import sys
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import numpy as np
import torch
from faster_whisper import WhisperModel
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState
import uvicorn

SAMPLE_RATE = 16000
CHANNELS = 1

logger = logging.getLogger(__name__)


# ==============================================================================
# STREAMING AUDIO BUFFER
# ==============================================================================


class StreamingAudioBuffer:
    """Simple audio buffer with silence-based flushing."""

    SILENCE_THRESHOLD = 0.08
    SILENCE_DURATION_MS = 400
    MIN_BUFFER_MS = 800

    def __init__(
        self,
        sample_rate: int = 16000,
        buffer_duration_ms: int = 4000,
        enable_silence_flush: bool = True,
        silence_threshold: float = 0.08,
    ):
        self.sample_rate = sample_rate
        self.buffer_size_samples = int(sample_rate * buffer_duration_ms / 1000)
        self.min_buffer_samples = int(sample_rate * self.MIN_BUFFER_MS / 1000)
        self.enable_silence_flush = enable_silence_flush
        self.silence_threshold = silence_threshold
        self.silence_frame_threshold = int(sample_rate * self.SILENCE_DURATION_MS / 1000)

        self.buffer: np.ndarray = np.array([], dtype=np.float32)
        self.silence_frames = 0
        self.lock = threading.Lock()

    def _is_silence(self, audio: np.ndarray) -> bool:
        rms = np.sqrt(np.mean(audio**2))
        return rms < self.silence_threshold

    def add_frame(self, frame: np.ndarray) -> Optional[tuple]:
        """Add frame, returns (audio, is_final) when ready."""
        with self.lock:
            self.buffer = np.concatenate([self.buffer, frame])

            # Check for silence after minimum buffer
            if self.enable_silence_flush and len(self.buffer) >= self.min_buffer_samples:
                if self._is_silence(frame):
                    self.silence_frames += len(frame)
                    if self.silence_frames >= self.silence_frame_threshold:
                        audio_to_process = self.buffer[:-self.silence_frames].copy()
                        self.buffer = np.array([], dtype=np.float32)
                        self.silence_frames = 0
                        return (audio_to_process, True)  # Silence = phrase complete
                else:
                    self.silence_frames = 0

            # Buffer full
            if len(self.buffer) >= self.buffer_size_samples:
                audio_to_process = self.buffer.copy()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                return (audio_to_process, False)

            return None

    def flush(self) -> Optional[tuple]:
        """Flush remaining audio."""
        with self.lock:
            if len(self.buffer) > 0:
                audio_to_process = self.buffer.copy()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                return (audio_to_process, True)
            return None

    def reset(self) -> None:
        """Clear buffer."""
        with self.lock:
            self.buffer = np.array([], dtype=np.float32)
            self.silence_frames = 0


# ==============================================================================
# WHISPER ASR SERVICE (faster-whisper only)
# ==============================================================================


class WhisperASRService:
    """Speech-to-Text service using faster-whisper."""

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "int8_float16",
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.model = None

        print(f"[WhisperASR] Model: {model_name}, Device: {device}, Compute: {compute_type}")

    def load(self) -> None:
        """Load the faster-whisper model."""
        device_index = 0

        compute_type_map = {
            "float16": "float16",
            "float32": "float32",
            "int8": "int8",
            "int8_float16": "int8_float16",
        }
        ct = compute_type_map.get(self.compute_type, "float16")
        if self.device == "cpu":
            ct = "int8"

        self.model = WhisperModel(
            self.model_name,
            device=self.device if self.device == "cuda" else "cpu",
            device_index=device_index,
            compute_type=ct,
        )

        print(f"[WhisperASR] Model loaded successfully")

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = "auto",
        temperature: float = 0.0,
        initial_prompt: Optional[str] = None,
        vad_filter: bool = False,
    ) -> Dict[str, Any]:
        """Transcribe audio using faster-whisper."""
        if not self.model:
            raise RuntimeError("Model not loaded. Call load() first.")

        try:
            lang = None if language == "auto" else language
            temperatures = [temperature] if temperature >= 0 else [0.0, 0.2, 0.4]

            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)

            segments, info = self.model.transcribe(
                audio,
                language=lang,
                beam_size=1,
                temperature=temperatures,
                vad_filter=vad_filter,
                initial_prompt=initial_prompt,
                word_timestamps=False,
                compression_ratio_threshold=2.2,
                no_speech_threshold=0.98,
                condition_on_previous_text=False,
            )

            if info.language_probability < 0.85:
                return {
                    "text": "",
                    "segments": [],
                    "language": info.language,
                    "language_probability": info.language_probability,
                }

            full_text = ""
            segment_list = []

            for segment in segments:
                full_text += segment.text + " "
                segment_list.append({
                    "text": segment.text.strip(),
                    "start": segment.start,
                    "end": segment.end,
                })

            return {
                "text": full_text.strip(),
                "segments": segment_list,
                "language": info.language,
                "language_probability": info.language_probability,
            }

        except Exception as e:
            print(f"[WhisperASR ERROR] {e}")
            traceback.print_exc()
            return {
                "text": "",
                "segments": [],
                "error": str(e),
            }


import threading


# ==============================================================================
# TEXT FILTERS
# ==============================================================================


def filter_non_speech_labels(text: str) -> str:
    """Filter out non-speech labels like [Music], [Noise], etc."""
    import re

    if not text:
        return text

    patterns = [
        r'\[Music\]', r'\[Noise\]', r'\[Laughter\]', r'\[Cough\]',
        r'\[Sigh\]', r'\[Breath\]', r'\[Background Noise\]', r'\[Silence\]',
        r'\[Pause\]', r'\[Background\]', r'\[Applause\]',
    ]

    filtered = text
    for pattern in patterns:
        filtered = re.sub(pattern, '', filtered, flags=re.IGNORECASE)

    filtered = re.sub(r'\s+', ' ', filtered).strip()

    if not filtered or filtered in ['.', ',', '!', '?', ';', ':']:
        return ''

    return filtered


def filter_hallucinations(text: str) -> str:
    """Filter out hallucination patterns."""
    import re

    if not text or text.strip() in ['', '.', '..']:
        return ''

    words = text.split()
    if len(words) >= 4:
        repeat_count = 1
        for i in range(1, len(words)):
            if words[i].lower() == words[i-1].lower():
                repeat_count += 1
                if repeat_count >= 3:
                    return ''
            else:
                repeat_count = 1

    if re.search(r'(.)\1{5,}', text):
        return ''

    if len(text.strip()) <= 2 and text.strip().isalpha():
        return ''

    return text


# ==============================================================================
# FASTAPI APP
# ==============================================================================


app = FastAPI(title="Whisper Large v3 Turbo ASR")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize ASR service on startup."""
    model_path = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
    device = os.environ.get("WHISPER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")

    print("=" * 50)
    print("  Whisper ASR - Starting")
    print(f"  Model: {model_path}")
    print(f"  Device: {device}")
    print(f"  Compute: {compute_type}")
    print("=" * 50)

    asr_service = WhisperASRService(
        model_name=model_path,
        device=device,
        compute_type=compute_type,
    )
    asr_service.load()

    app.state.asr_service = asr_service
    app.state.device = device

    port = os.environ.get("PORT", "8004")
    print(f"  Ready! ws://localhost:{port}/stream/asr")
    print()


@app.get("/")
async def index():
    """Root endpoint."""
    return {
        "service": "Whisper Large v3 Turbo ASR",
        "status": "running",
        "mode": "raw_audio",
        "backend": "faster-whisper",
    }


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy",
        "model_loaded": app.state.asr_service is not None,
    }


@app.get("/config")
async def config():
    """Get server configuration."""
    service: WhisperASRService = app.state.asr_service
    return {
        "model": service.model_name,
        "device": service.device,
        "compute_type": service.compute_type,
        "backend": "faster-whisper",
        "sample_rate": SAMPLE_RATE,
    }


# ==============================================================================
# WEBSOCKET ASR ENDPOINT
# ==============================================================================


@app.websocket("/stream/asr")
async def websocket_asr(ws: WebSocket) -> None:
    """
    WebSocket endpoint for streaming speech-to-text.

    Query Parameters:
        - language: Language code (en, auto, zh, es, fr, de, ja, ko, etc.)
        - temperature: Sampling temperature (0.0-1.0, default: 0.0)
        - buffer_duration_ms: Buffer size in milliseconds (default: 4000)
    """
    await ws.accept()

    service: WhisperASRService = app.state.asr_service
    if not service:
        await ws.send_json({"type": "error", "message": "ASR service not available"})
        await ws.close(code=1011, reason="ASR not available")
        return

    # Parse query parameters
    language = ws.query_params.get("language", "auto")
    temperature = float(ws.query_params.get("temperature", 0.0))
    buffer_duration_ms = int(ws.query_params.get("buffer_duration_ms", 4000))
    enable_silence_flush = ws.query_params.get("silence_flush", "true").lower() == "true"

    # Audio buffer configuration
    bytes_per_sample = 2
    frame_duration_ms = 10
    frame_size = int(SAMPLE_RATE * frame_duration_ms / 1000)
    frame_bytes = frame_size * bytes_per_sample

    streaming_buffer = StreamingAudioBuffer(
        sample_rate=SAMPLE_RATE,
        buffer_duration_ms=buffer_duration_ms,
        enable_silence_flush=enable_silence_flush,
    )

    audio_buffer = bytearray()
    segment_count = 0

    # Send ready message
    await ws.send_json({
        "type": "ready",
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "buffer_duration_ms": buffer_duration_ms,
    })

    try:
        while ws.client_state == WebSocketState.CONNECTED:
            try:
                data = await asyncio.wait_for(ws.receive(), timeout=0.1)

                if "bytes" in data:
                    audio_buffer.extend(data["bytes"])

                    while len(audio_buffer) >= frame_bytes:
                        frame_bytes_data = bytes(audio_buffer[:frame_bytes])
                        audio_buffer = audio_buffer[frame_bytes:]

                        frame_int16 = np.frombuffer(frame_bytes_data, dtype=np.int16)
                        frame_float32 = frame_int16.astype(np.float32) / 32768.0

                        result = streaming_buffer.add_frame(frame_float32)

                        if result is not None:
                            buffered_audio, is_final = result
                            segment_count += 1

                            result = service.transcribe(
                                audio=buffered_audio,
                                language=language,
                                temperature=temperature,
                            )

                            raw_text = result.get("text", "").strip()

                            if not raw_text:
                                continue

                            filtered_text = filter_hallucinations(filter_non_speech_labels(raw_text))

                            if filtered_text:
                                await ws.send_json({
                                    "type": "segment_complete",
                                    "text": filtered_text,
                                    "segment": segment_count,
                                    "language": result.get("language"),
                                    "is_final": is_final,
                                })

                elif "text" in data:
                    try:
                        msg = json.loads(data["text"])
                        if msg.get("type") == "done":
                            break
                        elif msg.get("type") == "reset":
                            streaming_buffer.reset()
                    except json.JSONDecodeError:
                        pass

            except asyncio.TimeoutError:
                continue

    except WebSocketDisconnect as e:
        print(f"[ASR] Disconnected: {e.code}")

    except Exception as e:
        print(f"[ASR ERROR] {e}")
        traceback.print_exc()

    finally:
        # Flush remaining audio
        while len(audio_buffer) >= frame_bytes:
            frame_bytes_data = bytes(audio_buffer[:frame_bytes])
            audio_buffer = audio_buffer[frame_bytes:]

            frame_int16 = np.frombuffer(frame_bytes_data, dtype=np.int16)
            frame_float32 = frame_int16.astype(np.float32) / 32768.0
            streaming_buffer.add_frame(frame_float32)

        flush_result = streaming_buffer.flush()

        if flush_result is not None:
            final_audio, _ = flush_result
            if len(final_audio) > 0:
                try:
                    result = service.transcribe(
                        audio=final_audio,
                        language=language,
                        temperature=temperature,
                    )

                    raw_text = result.get("text", "")
                    filtered_text = filter_non_speech_labels(raw_text)

                    if filtered_text:
                        await ws.send_json({
                            "type": "segment_complete",
                            "text": filtered_text,
                            "is_final": True,
                        })
                except Exception as e:
                    print(f"[ASR] Final segment error: {e}")

        await ws.send_json({"type": "complete"})

        try:
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.close()
        except:
            pass


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Whisper Large v3 Turbo ASR (faster-whisper)"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host")
    parser.add_argument("--port", type=int, default=8004, help="Port")
    parser.add_argument("--model", type=str, default="Systran/faster-whisper-large-v3", help="Model")
    parser.add_argument("--device", type=str, default="cpu", choices=["cuda", "cpu", "mps"], help="Device")
    parser.add_argument("--compute-type", type=str, default="float16", choices=["float16", "float32", "int8", "int8_float16"], help="Compute type")

    args = parser.parse_args()

    os.environ["WHISPER_MODEL"] = args.model
    os.environ["WHISPER_DEVICE"] = args.device
    os.environ["WHISPER_COMPUTE_TYPE"] = args.compute_type

    uvicorn.run("simple_whisper:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
