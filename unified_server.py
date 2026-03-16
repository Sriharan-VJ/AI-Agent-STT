#!/usr/bin/env python3
"""
Unified Voice Server - Kokoro TTS + Whisper ASR

Single file implementation combining:
- Kokoro TTS (Text-to-Speech)
- Whisper ASR (Speech-to-Text)

Both services share a single port and serve their HTML clients.

Usage:
    # Set environment variables (optional)
    export KOKORO_LANG_CODES="a,b,h,j"  # Languages to load for TTS
    export KOKORO_DEVICE=cuda            # or cpu, mps
    export WHISPER_DEVICE=cuda           # or cpu, mps
    export WHISPER_MODEL=openai/whisper-large-v3-turbo

    # Run server
    python unified_server.py

    # Or specify options
    python unified_server.py --port 8888 --host 0.0.0.0

Endpoints:
    HTTP:
        GET  /                    - Server info
        GET  /tts                 - Kokoro TTS HTML client
        GET  /asr                 - Whisper ASR HTML client
        GET  /config              - Server configuration
        GET  /languages           - Supported languages (TTS)
        GET  /health              - Health check

    WebSocket:
        WS   /stream/tts          - Kokoro TTS streaming
        WS   /stream/asr          - Whisper ASR streaming
"""

import asyncio
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import io
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple, List

import numpy as np
import torch
import soundfile as sf
from fastapi import FastAPI, WebSocket, Query
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect, WebSocketState
import uvicorn

# ============================================================================
# IMPORT CHECKS - Show what's available
# ============================================================================

# Kokoro TTS
try:
    from kokoro import KPipeline
    KOKORO_AVAILABLE = True
except ImportError:
    KOKORO_AVAILABLE = False
    print("[WARNING] kokoro not installed. Install with: pip install kokoro")

# Whisper ASR
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("[INFO] openai-whisper not installed")

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False
    print("[INFO] faster-whisper not installed")

try:
    from transformers import (
        AutoProcessor, AutoModelForSpeechSeq2Seq, pipeline,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[INFO] transformers not installed")

# Optional features
try:
    from silero_vad import load_silero_vad
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False
    print("[INFO] silero-vad not installed")

try:
    from df.enhance import enhance, init_df
    DEEPFILTERNET_AVAILABLE = True
except ImportError:
    DEEPFILTERNET_AVAILABLE = False
    print("[INFO] deepfilternet not installed")

logger = logging.getLogger(__name__)

# Constants
BASE_DIR = Path(__file__).parent

# Audio constants
TTS_SAMPLE_RATE = 24_000
ASR_SAMPLE_RATE = 16_000
CHANNELS = 1
TTS_DTYPE = "float32"
TTS_BYTES_PER_SAMPLE = 4

# ============================================================================
# KOKORO TTS SERVICE
# ============================================================================


class KokoroTTSService:
    """Kokoro TTS Service with multi-language support."""

    def __init__(self, lang_codes: list = None, device: str = "cuda") -> None:
        self.lang_codes = lang_codes or ["a", "b", "h", "j"]
        self.sample_rate = TTS_SAMPLE_RATE
        self.pipelines: Dict[str, KPipeline] = {}
        self.voice_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        self.default_voice: str = "af_heart"
        self.available_voices = [
            "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky",
            "am_michael", "am_adam", "am_echo",
            "bf_emma", "bf_george", "bf_isabella",
            "bm_lewis", "bm_daniel",
            "if_sara", "im_richard",
            "jf_alpha", "jf_kumo", "jf_teagan", "jf_gongitsune",
            "jm_kuma",
        ]
        self.default_voices_by_lang = {
            "a": "af_heart", "b": "bf_emma", "h": "if_sara", "j": "jf_alpha",
        }

        if device == "mps" and not torch.backends.mps.is_available():
            print("Warning: MPS not available. Falling back to CPU.")
            device = "cpu"
        if device == "mpx":
            device = "mps"
        self.device = device
        self._torch_device = torch.device(device)
        torch.set_grad_enabled(False)

        for lang_code in self.lang_codes:
            self.voice_cache[lang_code] = {}

    @property
    def lang_code(self) -> str:
        return self.lang_codes[0] if self.lang_codes else "a"

    def load(self) -> None:
        """Load Kokoro pipelines for all configured languages."""
        if not KOKORO_AVAILABLE:
            print("[WARNING] Kokoro not available, TTS will not work")
            return

        for lang_code in self.lang_codes:
            print(f"[startup] Loading Kokoro pipeline for lang_code: {lang_code}")
            try:
                self.pipelines[lang_code] = KPipeline(
                    lang_code=lang_code, device=self.device, trf=False
                )
                print(f"[startup] Kokoro pipeline for {lang_code} loaded")
            except Exception as e:
                print(f"[startup] Warning: Failed to load pipeline for {lang_code}: {e}")
        print(f"[startup] Total TTS pipelines loaded: {len(self.pipelines)}")

    def _get_pipeline(self, lang_code: Optional[str] = None) -> Optional[KPipeline]:
        if lang_code and lang_code in self.pipelines:
            return self.pipelines[lang_code]
        return self.pipelines[self.lang_codes[0]] if self.pipelines else None

    def get_voice(self, voice: str, lang_code: Optional[str] = None) -> Optional[torch.Tensor]:
        pipeline = self._get_pipeline(lang_code)
        if not pipeline:
            return None
        cache = self.voice_cache[lang_code or self.lang_codes[0]]
        if voice not in cache:
            v = pipeline.load_voice(voice)
            cache[voice] = v
        return cache[voice]

    def _clean_text(self, text: str) -> list:
        text = re.sub(r'<[^>]+>.*?</[^>]+>', '', text)
        text = re.sub(r'https?://\S+', '', text)
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        return lines

    def stream(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        lang_code: Optional[str] = None,
        log_callback: Optional[Callable] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[np.ndarray]:
        if not self.pipelines:
            raise RuntimeError("Kokoro pipelines not loaded")

        if not text.strip():
            return

        target_lang = lang_code if lang_code in self.pipelines else self.lang_codes[0]
        pipeline = self._get_pipeline(target_lang)
        if not pipeline:
            raise RuntimeError(f"No pipeline for lang_code: {target_lang}")

        default_voice = self.default_voices_by_lang.get(target_lang, self.default_voice)
        selected_voice = voice if voice and voice in self.available_voices else default_voice
        voice_embedding = self.get_voice(selected_voice, target_lang)

        if voice_embedding is None:
            raise RuntimeError(f"Failed to load voice: {selected_voice}")

        def emit(event: str, **payload: Any) -> None:
            if log_callback:
                try:
                    log_callback(event, **payload)
                except Exception:
                    pass

        emit("generation_start", voice=selected_voice, lang_code=target_lang, text_length=len(text))

        text_segments = self._clean_text(text)
        if not text_segments:
            return

        combined_text = " ".join(text_segments)

        try:
            print(f"[Kokoro] Starting: lang={target_lang}, voice={selected_voice}, text_len={len(combined_text)}")

            generator = pipeline(combined_text, voice=voice_embedding, speed=speed)

            for result in generator:
                if stop_event and stop_event.is_set():
                    break

                if hasattr(result, "audio") and result.audio is not None:
                    audio_tensor = result.audio.cpu().numpy().astype(TTS_DTYPE)

                    if audio_tensor.ndim > 1:
                        audio_tensor = audio_tensor.reshape(-1)

                    peak = np.max(np.abs(audio_tensor)) if audio_tensor.size else 0.0
                    if peak > 1.0:
                        audio_tensor = audio_tensor / peak

                    yield audio_tensor.astype(np.float32, copy=False)

        except Exception as e:
            emit("generation_error", message=str(e))
            raise e

    def chunk_to_pcm16(self, chunk: np.ndarray) -> bytes:
        chunk = np.clip(chunk, -1.0, 1.0)
        pcm = (chunk * 32767.0).astype(np.int16)
        return pcm.tobytes()


# ============================================================================
# WHISPER ASR SERVICE
# ============================================================================


class SimpleVAD:
    """Simple energy-based Voice Activity Detection."""

    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.speech_frames = 0
        self.speech_pad_frames = 3

    def is_speech(self, audio: np.ndarray) -> bool:
        energy = np.sqrt(np.mean(audio**2))
        normalized_energy = min(energy * 5, 1.0)
        is_speech_frame = normalized_energy > self.threshold

        if is_speech_frame:
            self.speech_frames = self.speech_pad_frames
        elif self.speech_frames > 0:
            self.speech_frames -= 1
            is_speech_frame = True

        return is_speech_frame

    def reset(self) -> None:
        self.speech_frames = 0


class SileroVAD:
    """Silero VAD wrapper for high-quality voice activity detection."""

    MIN_SAMPLES = 512

    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5):
        if not VAD_AVAILABLE:
            raise RuntimeError("Silero VAD not available")
        self.model = load_silero_vad()
        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        self.threshold = threshold
        self.speech_buffer = np.array([], dtype=np.float32)
        self.last_speech_result = False

    def is_speech(self, audio: np.ndarray) -> bool:
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 1.0:
            audio = audio / 32768.0

        self.speech_buffer = np.concatenate([self.speech_buffer, audio])

        if len(self.speech_buffer) < self.MIN_SAMPLES:
            return self.last_speech_result

        audio_to_process = self.speech_buffer[:self.MIN_SAMPLES]
        self.speech_buffer = self.speech_buffer[self.MIN_SAMPLES:]

        audio_tensor = torch.from_numpy(audio_to_process)
        if torch.cuda.is_available():
            audio_tensor = audio_tensor.cuda()

        with torch.no_grad():
            prob = self.model(audio_tensor, self.sample_rate).item()

        self.last_speech_result = prob > self.threshold
        return self.last_speech_result

    def reset(self) -> None:
        self.speech_buffer = np.array([], dtype=np.float32)
        self.last_speech_result = False


class StreamingAudioBuffer:
    """Real-time audio buffer for frame-by-frame processing."""

    SILENCE_THRESHOLD = 0.01
    SILENCE_DURATION_MS = 400
    MIN_BUFFER_MS = 800

    def __init__(
        self,
        sample_rate: int = 16000,
        buffer_duration_ms: int = 1500,
        enable_silence_flush: bool = True,
        vad: Optional[Callable] = None,
    ):
        self.sample_rate = sample_rate
        self.buffer_size_samples = int(sample_rate * buffer_duration_ms / 1000)
        self.min_buffer_samples = int(sample_rate * self.MIN_BUFFER_MS / 1000)
        self.enable_silence_flush = enable_silence_flush
        self.vad = vad
        self.speech_detected = False
        self.buffer: np.ndarray = np.array([], dtype=np.float32)
        self.silence_buffer: np.ndarray = np.array([], dtype=np.float32)
        self.silence_frames = 0
        self.silence_frame_threshold = int(sample_rate * self.SILENCE_DURATION_MS / 1000)
        self.lock = threading.Lock()

    def _is_silence(self, audio: np.ndarray) -> bool:
        return np.sqrt(np.mean(audio**2)) < self.SILENCE_THRESHOLD

    def add_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        with self.lock:
            self.buffer = np.concatenate([self.buffer, frame])

            if self.vad is not None:
                if self.vad(frame):
                    self.speech_detected = True

            if self.enable_silence_flush and len(self.buffer) >= self.min_buffer_samples:
                if self._is_silence(frame):
                    self.silence_buffer = np.concatenate([self.silence_buffer, frame])
                    self.silence_frames += len(frame)

                    if self.silence_frames >= self.silence_frame_threshold:
                        has_speech = not self.vad or self.speech_detected
                        if has_speech:
                            audio_to_process = self.buffer[:-self.silence_frames].copy()
                            self.buffer = np.array([], dtype=np.float32)
                            self.silence_buffer = np.array([], dtype=np.float32)
                            self.silence_frames = 0
                            self.speech_detected = False
                            return audio_to_process
                else:
                    self.silence_buffer = np.array([], dtype=np.float32)
                    self.silence_frames = 0

            if len(self.buffer) >= self.buffer_size_samples:
                if self.vad and not self.speech_detected:
                    self.buffer = np.array([], dtype=np.float32)
                    return None
                audio_to_process = self.buffer.copy()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                self.speech_detected = False
                return audio_to_process

        return None

    def flush(self) -> Optional[np.ndarray]:
        with self.lock:
            if len(self.buffer) > 0:
                if self.vad and not self.speech_detected:
                    return None
                audio_to_process = self.buffer.copy()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                self.speech_detected = False
                return audio_to_process
        return None

    def reset(self) -> None:
        with self.lock:
            self.buffer = np.array([], dtype=np.float32)
            self.silence_buffer = np.array([], dtype=np.float32)
            self.silence_frames = 0
            self.speech_detected = False


class WhisperASRService:
    """Speech-to-Text service using Whisper."""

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
        self.processor = None
        self.pipeline = None
        self._selected_backend = self._determine_backend()

        print(f"[WhisperASR] Model: {model_name}, Device: {device}, Backend: {self._selected_backend}")

    def _determine_backend(self) -> str:
        if FASTER_WHISPER_AVAILABLE:
            return "faster-whisper"
        elif TRANSFORMERS_AVAILABLE:
            return "transformers"
        elif WHISPER_AVAILABLE:
            return "whisper"
        raise RuntimeError("No Whisper backend available")

    def load(self) -> None:
        if not (FASTER_WHISPER_AVAILABLE or TRANSFORMERS_AVAILABLE or WHISPER_AVAILABLE):
            print("[WARNING] Whisper not available, ASR will not work")
            return

        if self._selected_backend == "faster-whisper":
            self._load_faster_whisper()
        elif self._selected_backend == "transformers":
            self._load_transformers()
        else:
            self._load_openai_whisper()
        print(f"[WhisperASR] Model loaded!")

    def _load_faster_whisper(self) -> None:
        device_index = 0 if self.device == "cuda" else None
        ct = "int8" if self.device == "cpu" else "int8_float16"
        self.model = WhisperModel(
            self.model_name,
            device=self.device if self.device == "cuda" else "cpu",
            device_index=device_index,
            compute_type=ct,
        )

    def _load_transformers(self) -> None:
        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_name, torch_dtype=torch_dtype, use_safetensors=True
        )
        if self.device == "cuda":
            self.model.to("cuda")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=self.device if self.device in ["cuda", "mps"] else "cpu",
        )

    def _load_openai_whisper(self) -> None:
        import whisper
        device_map = {"cuda": "cuda" if torch.cuda.is_available() else "cpu",
                      "mps": "mps" if torch.backends.mps.is_available() else "cpu", "cpu": "cpu"}
        self.model = whisper.load_model(
            self.model_name.replace("openai/", ""), device=device_map.get(self.device, "cpu")
        )

    def transcribe(
        self, audio_path: str, language: str = "auto", temperature: float = 0.0,
        initial_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.model:
            raise RuntimeError("Model not loaded")

        try:
            if self._selected_backend == "faster-whisper":
                return self._transcribe_faster_whisper(audio_path, language, temperature, initial_prompt)
            elif self._selected_backend == "transformers":
                return self._transcribe_transformers(audio_path, language, temperature, initial_prompt)
            else:
                return self._transcribe_openai_whisper(audio_path, language, temperature, initial_prompt)
        except Exception as e:
            return {"type": "segment", "text": "", "error": str(e)}

    def _transcribe_faster_whisper(self, audio_path: str, language: str, temperature: float, initial_prompt: Optional[str]) -> Dict:
        lang = None if language == "auto" else language
        segments, info = self.model.transcribe(
            audio_path, language=lang, beam_size=1, temperature=[temperature],
            initial_prompt=initial_prompt,
        )
        full_text = "".join([seg.text for seg in segments]).strip()
        return {"type": "segment", "text": full_text, "language": info.language}

    def _transcribe_transformers(self, audio_path: str, language: str, temperature: float, initial_prompt: Optional[str]) -> Dict:
        lang = None if language == "auto" else language
        result = self.pipeline(
            audio_path,
            generate_kwargs={"temperature": temperature, "do_sample": temperature > 0, "language": lang},
        )
        return {"type": "segment", "text": result.get("text", "").strip()}

    def _transcribe_openai_whisper(self, audio_path: str, language: str, temperature: float, initial_prompt: Optional[str]) -> Dict:
        import whisper
        lang = None if language == "auto" else language
        result = self.model.transcribe(
            audio_path, language=lang, temperature=temperature if temperature > 0 else 0.0,
            initial_prompt=initial_prompt, fp16=self.device == "cuda",
        )
        return {"type": "segment", "text": result.get("text", "").strip(), "language": result.get("language")}


def filter_non_speech_labels(text: str) -> str:
    """Filter out non-speech labels from ASR transcription."""
    if not text:
        return text
    patterns = [r'\[Music\]', r'\[Noise\]', r'\[Laughter\]', r'\[Cough\]', r'\[Silence\]']
    for pattern in patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text if text not in ['.', ',', '!', '?', ';', ':'] else ''


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(title="Unified Voice Server - TTS + ASR")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# HTML CONTENT (Embedded)
# ============================================================================

KOKORO_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Kokoro TTS Streaming</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: system-ui, -apple-system, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #eee;
        }
        .container {
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 30px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }
        h1 { margin: 0 0 20px; text-align: center; color: #ff6b6b; }
        h2 { margin: 20px 0 10px; color: #ff8a80; font-size: 18px; }
        .controls { display: flex; gap: 12px; margin: 20px 0; flex-wrap: wrap; align-items: center; }
        input, select, button, textarea {
            padding: 12px 16px;
            border-radius: 8px;
            font-size: 14px;
        }
        input[type="text"], textarea, select {
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.2);
            color: #fff;
        }
        select {
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='%23fff'%3E%3Cpath d='M6 9L1 4h10z'/%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 12px center;
            padding-right: 35px;
            min-width: 200px;
        }
        select option { background: #1e293b; color: #fff; }
        textarea {
            width: 100%;
            min-height: 100px;
            resize: vertical;
            font-family: inherit;
        }
        button {
            border: none;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.2s;
        }
        .connect-btn { background: linear-gradient(135deg, #ff6b6b, #ee5a5a); color: white; }
        .connect-btn:hover { transform: scale(1.05); }
        .connect-btn.connected { background: linear-gradient(135deg, #66bb6a, #43a047); }
        .send-btn { background: linear-gradient(135deg, #ab47bc, #8e24aa); color: white; }
        .send-btn:hover { transform: scale(1.05); }
        .send-btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .done-btn { background: linear-gradient(135deg, #ef5350, #e53935); color: white; }
        .done-btn:hover { transform: scale(1.05); }
        .done-btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .status { display: flex; gap: 20px; margin: 15px 0; font-size: 14px; flex-wrap: wrap; }
        .status-item { color: #b0bec5; }
        .status-item strong { color: #ff6b6b; }
        .visualizer {
            background: rgba(0,0,0,0.3);
            border-radius: 8px;
            height: 80px;
            margin: 15px 0;
            position: relative;
            overflow: hidden;
        }
        #visualizerCanvas { width: 100%; height: 100%; }
        #textInput {
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 12px;
            padding: 20px;
            margin-top: 20px;
            min-height: 120px;
            font-size: 15px;
            line-height: 1.6;
        }
        #log {
            background: #0d1117;
            color: #7ee787;
            padding: 15px;
            border-radius: 8px;
            font-family: 'SF Mono', monospace;
            font-size: 12px;
            max-height: 250px;
            overflow-y: auto;
            margin-top: 20px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .voice-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
            gap: 10px;
            max-height: 250px;
            overflow-y: auto;
            padding: 15px;
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.1);
            margin: 15px 0;
        }
        .voice-item {
            padding: 10px 14px;
            border-radius: 8px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            cursor: pointer;
            font-size: 13px;
            transition: all 0.2s;
            text-align: center;
        }
        .voice-item:hover {
            border-color: #ff6b6b;
            background: rgba(255, 107, 107, 0.15);
        }
        .voice-item.selected {
            background: #ff6b6b;
            color: #fff;
            border-color: #ff6b6b;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Kokoro TTS Streaming</h1>
        <p style="text-align: center; color: #b0bec5;">Fast & High-Quality Text-to-Speech</p>

        <div class="status">
            <span class="status-item">Status: <strong id="statusText">Disconnected</strong></span>
            <span class="status-item">Audio Chunks: <strong id="audioChunks">0</strong></span>
            <span class="status-item">Audio Duration: <strong id="audioDuration">0.00s</strong></span>
        </div>

        <h2>Connection Settings</h2>
        <div class="controls">
            <select id="langSelect">
                <option value="a">a - American English</option>
                <option value="b">b - British English</option>
                <option value="e">e - Spanish</option>
                <option value="f">f - French</option>
                <option value="h">h - Hindi</option>
                <option value="i">i - Italian</option>
                <option value="j">j - Japanese</option>
                <option value="k">k - Korean</option>
                <option value="p">p - Portuguese</option>
                <option value="z">z - Chinese</option>
            </select>
            <label style="color: #b0bec5;">
                Speed:
                <input type="number" id="speed" value="1.0" step="0.1" min="0.5" max="2.0" style="width: 70px;">
            </label>
            <input type="text" id="backendUrl" value="" placeholder="Backend URL (auto-detect)" style="width: 200px;">
            <button id="connectBtn" class="connect-btn">Connect</button>
        </div>

        <h2>Voice Selection</h2>
        <div class="voice-grid" id="voiceGrid">
            <div class="voice-item">Loading voices...</div>
        </div>

        <h2>Text Input</h2>
        <div class="controls">
            <textarea id="textInput" placeholder="Type your text here...">Hello world, this is a test of Kokoro TTS. We are generating high-quality speech in real time.</textarea>
        </div>
        <div class="controls">
            <button id="sendBtn" class="send-btn" disabled>Send & Generate</button>
            <button id="doneBtn" class="done-btn" disabled>Done</button>
            <button id="clearBtn" class="send-btn">Clear</button>
        </div>

        <div class="visualizer">
            <canvas id="visualizerCanvas"></canvas>
        </div>

        <h2>Log</h2>
        <div id="log"></div>
    </div>

    <script>
        const SAMPLE_RATE = 24000;
        const BUFFER_SIZE = 4096;

        let ws = null;
        let audioCtx = null;
        let scriptNode = null;
        let audioBuffer = new Float32Array(0);
        let audioChunkCount = 0;
        let totalSamples = 0;
        let isConnected = false;
        let selectedVoice = 'af_heart';

        const connectBtn = document.getElementById('connectBtn');
        const sendBtn = document.getElementById('sendBtn');
        const doneBtn = document.getElementById('doneBtn');
        const statusText = document.getElementById('statusText');
        const audioChunksEl = document.getElementById('audioChunks');
        const audioDurationEl = document.getElementById('audioDuration');
        const textInput = document.getElementById('textInput');
        const voiceGrid = document.getElementById('voiceGrid');
        const langSelect = document.getElementById('langSelect');
        const backendUrlInput = document.getElementById('backendUrl');
        const canvas = document.getElementById('visualizerCanvas');
        const ctx = canvas.getContext('2d');

        canvas.width = canvas.offsetWidth * 2;
        canvas.height = canvas.offsetHeight * 2;
        ctx.scale(2, 2);

        // Auto-detect backend URL
        backendUrlInput.value = window.location.protocol + '//' + window.location.host;

        const voicesByLang = {
            'a': [
                { id: 'af_heart', name: 'Heart', gender: 'F' },
                { id: 'af_bella', name: 'Bella', gender: 'F' },
                { id: 'af_nicole', name: 'Nicole', gender: 'F' },
                { id: 'af_sarah', name: 'Sarah', gender: 'F' },
                { id: 'af_sky', name: 'Sky', gender: 'F' },
                { id: 'am_michael', name: 'Michael', gender: 'M' },
                { id: 'am_adam', name: 'Adam', gender: 'M' },
                { id: 'am_echo', name: 'Echo', gender: 'M' },
            ],
            'b': [
                { id: 'bf_emma', name: 'Emma', gender: 'F' },
                { id: 'bf_george', name: 'George', gender: 'M' },
                { id: 'bf_isabella', name: 'Isabella', gender: 'F' },
                { id: 'bm_lewis', name: 'Lewis', gender: 'M' },
                { id: 'bm_daniel', name: 'Daniel', gender: 'M' },
            ],
            'e': [],
            'f': [],
            'h': [
                { id: 'if_sara', name: 'Sara', gender: 'F' },
                { id: 'im_richard', name: 'Richard', gender: 'M' },
            ],
            'i': [],
            'j': [
                { id: 'jf_alpha', name: 'Alpha', gender: 'F' },
                { id: 'jf_kumo', name: 'Kumo', gender: 'F' },
                { id: 'jf_teagan', name: 'Teagan', gender: 'F' },
                { id: 'jf_gongitsune', name: 'Gongitsune', gender: 'F' },
                { id: 'jm_kuma', name: 'Kuma', gender: 'M' },
            ],
            'k': [],
            'p': [],
            'z': [],
        };

        function renderVoiceGrid() {
            const lang = langSelect.value;
            const voices = voicesByLang[lang] || [];
            voiceGrid.innerHTML = '';

            if (voices.length === 0) {
                voiceGrid.innerHTML = '<div class="voice-item" style="grid-column: 1/-1;">No voices available for this language yet</div>';
                return;
            }

            voices.forEach(voice => {
                const item = document.createElement('div');
                item.className = 'voice-item';
                if (voice.id === selectedVoice) {
                    item.classList.add('selected');
                }
                item.textContent = `${voice.name} (${voice.gender})`;
                item.addEventListener('click', () => {
                    selectedVoice = voice.id;
                    document.querySelectorAll('.voice-item').forEach(v => v.classList.remove('selected'));
                    item.classList.add('selected');
                    log(`Selected voice: ${voice.id}`, 'info');
                });
                voiceGrid.appendChild(item);
            });
        }

        langSelect.addEventListener('change', () => {
            const lang = langSelect.value;
            const voices = voicesByLang[lang] || [];
            if (voices.length > 0) {
                selectedVoice = voices[0].id;
            }
            renderVoiceGrid();
            log(`Language changed to: ${langSelect.value}`, 'info');
        });

        renderVoiceGrid();

        function log(msg, type = 'info') {
            const div = document.createElement('div');
            div.className = `log-${type}`;
            div.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
            const logEl = document.getElementById('log');
            logEl.appendChild(div);
            logEl.scrollTop = logEl.scrollHeight;
            console.log(`[${type.toUpperCase()}] ${msg}`);
        }

        async function startAudio() {
            if (audioCtx) return;
            audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE });
            if (audioCtx.state === 'suspended') {
                await audioCtx.resume();
            }
            scriptNode = audioCtx.createScriptProcessor(BUFFER_SIZE, 0, 1);
            scriptNode.onaudioprocess = (e) => {
                const out = e.outputBuffer.getChannelData(0);
                if (audioBuffer.length >= out.length) {
                    out.set(audioBuffer.subarray(0, out.length));
                    audioBuffer = audioBuffer.subarray(out.length);
                } else {
                    out.set(audioBuffer);
                    out.fill(0, audioBuffer.length);
                    audioBuffer = new Float32Array(0);
                }
            };
            scriptNode.connect(audioCtx.destination);
            log('Audio context started', 'success');
        }

        function stopAudio() {
            if (scriptNode) { scriptNode.disconnect(); scriptNode = null; }
            if (audioCtx) { audioCtx.close(); audioCtx = null; }
        }

        function drawVisualizer() {
            const width = canvas.offsetWidth;
            const height = canvas.offsetHeight;
            ctx.fillStyle = 'rgba(26, 26, 46, 0.3)';
            ctx.fillRect(0, 0, width, height);

            if (audioBuffer.length > 0) {
                const barWidth = width / 100;
                const step = Math.max(1, Math.floor(audioBuffer.length / 100));

                for (let i = 0; i < 100; i++) {
                    const idx = i * step;
                    if (idx < audioBuffer.length) {
                        const value = Math.abs(audioBuffer[idx]);
                        const barHeight = value * height;
                        const hue = (i / 100) * 60 + 340;
                        ctx.fillStyle = `hsl(${hue}, 70%, 60%)`;
                        ctx.fillRect(i * barWidth, height - barHeight, barWidth - 1, barHeight);
                    }
                }
            }

            requestAnimationFrame(drawVisualizer);
        }
        drawVisualizer();

        function connect() {
            const backendUrl = backendUrlInput.value.trim() || window.location.origin;
            const speed = document.getElementById('speed').value;
            const langCode = langSelect.value;

            let url = `${backendUrl.replace('http', 'ws')}/stream/tts`;
            url += `?speed=${speed}&voice=${selectedVoice}&lang_code=${langCode}`;

            log(`Connecting to ${url}...`, 'info');

            ws = new WebSocket(url);
            ws.binaryType = 'arraybuffer';
            audioChunkCount = 0;
            totalSamples = 0;
            audioBuffer = new Float32Array(0);

            ws.onopen = () => {
                isConnected = true;
                statusText.textContent = 'Connected';
                statusText.style.color = '#7ee787';
                connectBtn.textContent = 'Disconnect';
                connectBtn.classList.add('connected');
                sendBtn.disabled = false;
                doneBtn.disabled = false;
                log('WebSocket connected', 'success');
                startAudio();
            };

            ws.onmessage = (event) => {
                if (event.data instanceof ArrayBuffer) {
                    audioChunkCount++;
                    const view = new DataView(event.data);
                    const floatChunk = new Float32Array(view.byteLength / 2);
                    for (let i = 0; i < floatChunk.length; i++) {
                        floatChunk[i] = view.getInt16(i * 2, true) / 32768;
                    }

                    const newBuffer = new Float32Array(audioBuffer.length + floatChunk.length);
                    newBuffer.set(audioBuffer, 0);
                    newBuffer.set(floatChunk, audioBuffer.length);
                    audioBuffer = newBuffer;

                    totalSamples += floatChunk.length;
                    audioChunksEl.textContent = audioChunkCount;
                    audioDurationEl.textContent = (totalSamples / SAMPLE_RATE).toFixed(2) + 's';

                    log(`Received audio chunk #${audioChunkCount}: ${floatChunk.length} samples`, 'success');
                } else if (typeof event.data === 'string') {
                    try {
                        const data = JSON.parse(event.data);
                        log(`Server: ${data.type}`, 'info');

                        if (data.type === 'ready') {
                            log('Server ready to receive text', 'success');
                        } else if (data.type === 'complete') {
                            log('Audio generation complete', 'success');
                            sendBtn.disabled = false;
                        } else if (data.type === 'error') {
                            log(`Error: ${data.message}`, 'error');
                        }
                    } catch (e) {
                        log(`Failed to parse message: ${e}`, 'error');
                    }
                }
            };

            ws.onerror = (err) => {
                log('WebSocket error', 'error');
                console.error('WebSocket error:', err);
            };

            ws.onclose = () => {
                isConnected = false;
                statusText.textContent = 'Disconnected';
                statusText.style.color = '#ff7b72';
                connectBtn.textContent = 'Connect';
                connectBtn.classList.remove('connected');
                sendBtn.disabled = true;
                doneBtn.disabled = true;
                log('WebSocket closed', 'warn');
                stopAudio();
            };
        }

        function disconnect() {
            if (ws) {
                ws.close();
                ws = null;
            }
            stopAudio();
        }

        connectBtn.onclick = () => {
            if (isConnected) {
                disconnect();
            } else {
                connect();
            }
        };

        sendBtn.onclick = () => {
            if (!ws || !isConnected) return;

            const text = textInput.value.trim();
            if (!text) {
                log('Please enter some text', 'error');
                return;
            }

            sendBtn.disabled = true;

            ws.send(JSON.stringify({ type: 'text', content: text }));
            ws.send(JSON.stringify({ type: 'done' }));

            log(`Sent text (${text.length} chars) and done signal`, 'info');
        };

        doneBtn.onclick = () => {
            if (!ws || !isConnected) return;
            ws.send(JSON.stringify({ type: 'done' }));
            log('Sent "done" signal', 'info');
        };

        document.getElementById('clearBtn').onclick = () => {
            textInput.value = '';
            log('Text cleared', 'info');
        };

        log('Ready. Click Connect to start.', 'info');
    </script>
</body>
</html>'''

WHISPER_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Whisper ASR - Streaming Speech-to-Text</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: system-ui, -apple-system, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            min-height: 100vh;
            color: #eee;
        }
        .container {
            background: rgba(255,255,255,0.05);
            border-radius: 20px;
            padding: 30px;
            backdrop-filter: blur(20px);
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        }
        h1 {
            margin: 0 0 10px;
            text-align: center;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-size: 28px;
        }
        .subtitle {
            text-align: center;
            color: #a0a0a0;
            margin-bottom: 25px;
            font-size: 14px;
        }
        h2 {
            margin: 20px 0 10px;
            color: #81d4fa;
            font-size: 16px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .controls {
            display: flex;
            gap: 12px;
            margin: 15px 0;
            flex-wrap: wrap;
            align-items: center;
        }
        label { color: #b0bec5; font-size: 13px; }
        input, select, button, textarea {
            padding: 10px 14px;
            border-radius: 8px;
            font-size: 13px;
        }
        select, input[type="number"], input[type="text"], textarea {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.15);
            color: #fff;
        }
        select:focus, input:focus, textarea:focus {
            outline: none;
            border-color: #667eea;
            background: rgba(255,255,255,0.12);
        }
        select {
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='%23fff'%3E%3Cpath d='M6 9L1 4h10z'/%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 12px center;
            padding-right: 35px;
            min-width: 140px;
        }
        select option { background: #1a1a2e; color: #fff; }
        button {
            border: none;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .record-btn {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 12px 24px;
        }
        .record-btn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(245, 87, 108, 0.4);
        }
        .record-btn.recording {
            animation: pulse-recording 1.5s infinite;
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        }
        .connect-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 24px;
        }
        .connect-btn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        .connect-btn.connected {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }
        .stop-btn {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 12px 20px;
        }
        .stop-btn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(245, 87, 108, 0.4);
        }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        @keyframes pulse-recording {
            0%, 100% { box-shadow: 0 0 0 0 rgba(79, 172, 254, 0.7); }
            50% { box-shadow: 0 0 0 15px rgba(79, 172, 254, 0); }
        }
        .status {
            display: flex;
            gap: 20px;
            margin: 15px 0;
            font-size: 13px;
            flex-wrap: wrap;
            padding: 12px;
            background: rgba(0,0,0,0.2);
            border-radius: 10px;
        }
        .status-item { color: #b0bec5; }
        .status-item strong { color: #4facfe; }
        .visualizer {
            background: rgba(0,0,0,0.4);
            border-radius: 12px;
            height: 100px;
            margin: 15px 0;
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.1);
        }
        #visualizerCanvas { width: 100%; height: 100%; }
        #result {
            background: rgba(0,0,0,0.3);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 20px;
            margin-top: 20px;
            min-height: 100px;
            font-size: 15px;
            line-height: 1.8;
            max-height: 400px;
            overflow-y: auto;
        }
        #result .segment {
            background: rgba(102, 126, 234, 0.15);
            border-left: 3px solid #667eea;
            padding: 12px 15px;
            margin: 10px 0;
            border-radius: 0 10px 10px 0;
            animation: slideIn 0.3s ease;
        }
        @keyframes slideIn {
            from { opacity: 0; transform: translateX(-20px); }
            to { opacity: 1; transform: translateX(0); }
        }
        #log {
            background: #0d1117;
            color: #7ee787;
            padding: 15px;
            border-radius: 10px;
            font-family: 'SF Mono', monospace;
            font-size: 11px;
            max-height: 200px;
            overflow-y: auto;
            margin-top: 20px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .log-info { color: #58a6ff; }
        .log-error { color: #ff7b72; }
        .log-success { color: #7ee787; }
        .log-warn { color: #d29922; }
        .placeholder { color: #666; font-style: italic; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Whisper ASR - Streaming Speech-to-Text</h1>
        <p class="subtitle">Real-time transcription with OpenAI Whisper</p>

        <div class="status">
            <span class="status-item">Status: <strong id="statusText">Disconnected</strong></span>
            <span class="status-item">Segments: <strong id="segmentCount">0</strong></span>
        </div>

        <h2>Connection</h2>
        <div class="controls">
            <input type="text" id="serverUrl" value="" placeholder="Server URL (auto-detect)" style="width: 200px;">
            <button id="connectBtn" class="connect-btn">Connect</button>
        </div>

        <h2>Configuration</h2>
        <div class="controls">
            <label>
                Language:
                <select id="languageSelect">
                    <option value="auto" selected>Auto-detect</option>
                    <option value="en">English</option>
                    <option value="zh">Chinese</option>
                    <option value="es">Spanish</option>
                    <option value="fr">French</option>
                    <option value="de">German</option>
                    <option value="ja">Japanese</option>
                    <option value="ko">Korean</option>
                    <option value="hi">Hindi</option>
                </select>
            </label>
        </div>

        <h2>Audio Input</h2>
        <div class="controls">
            <button id="recordBtn" class="record-btn" disabled>Start Recording</button>
            <button id="stopBtn" class="stop-btn" disabled>Stop</button>
        </div>

        <div class="visualizer">
            <canvas id="visualizerCanvas"></canvas>
        </div>

        <h2>Transcription</h2>
        <div id="result"><span class="placeholder">Connect, then record audio. Transcription will appear here...</span></div>

        <h2>Log</h2>
        <div id="log"></div>
    </div>

    <script>
        let ws = null;
        let isConnected = false;
        let isRecording = false;
        let audioContext = null;
        let analyser = null;
        let mediaStream = null;
        let processor = null;
        let animationId = null;
        let segmentCount = 0;

        const serverUrlInput = document.getElementById('serverUrl');
        const connectBtn = document.getElementById('connectBtn');
        const recordBtn = document.getElementById('recordBtn');
        const stopBtn = document.getElementById('stopBtn');
        const statusText = document.getElementById('statusText');
        const resultEl = document.getElementById('result');
        const segmentCountEl = document.getElementById('segmentCount');
        const canvas = document.getElementById('visualizerCanvas');
        const ctx = canvas.getContext('2d');

        // Auto-detect server URL
        serverUrlInput.value = window.location.protocol + '//' + window.location.host;

        canvas.width = canvas.offsetWidth * 2;
        canvas.height = canvas.offsetHeight * 2;
        ctx.scale(2, 2);

        function log(msg, type = 'info') {
            const div = document.createElement('div');
            div.className = `log-${type}`;
            div.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
            document.getElementById('log').appendChild(div);
            document.getElementById('log').scrollTop = document.getElementById('log').scrollHeight;
        }

        function connect() {
            const wsUrl = serverUrlInput.value;
            const language = document.getElementById('languageSelect').value;

            let url = `${wsUrl.replace('http', 'ws')}/stream/asr`;
            const params = new URLSearchParams();
            if (language && language !== 'auto') {
                params.append('language', language);
            }
            if (params.toString()) {
                url += `?${params.toString()}`;
            }

            log(`Connecting to ${url}...`, 'info');

            ws = new WebSocket(url);

            ws.onopen = () => {
                isConnected = true;
                statusText.textContent = 'Connected';
                statusText.style.color = '#7ee787';
                connectBtn.textContent = 'Disconnect';
                connectBtn.classList.add('connected');
                recordBtn.disabled = false;
                stopBtn.disabled = false;
                log('WebSocket connected!', 'success');
            };

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                log(`Server: ${data.type}`, 'info');

                if (data.type === 'ready') {
                    log('Server ready', 'success');
                    resultEl.innerHTML = '<span class="placeholder">Start recording...</span>';
                } else if (data.type === 'segment_complete') {
                    segmentCount++;
                    segmentCountEl.textContent = segmentCount;
                    addSegment(data.text, segmentCount);
                } else if (data.type === 'complete') {
                    log('Transcription complete!', 'success');
                } else if (data.type === 'error') {
                    log(`Error: ${data.message}`, 'error');
                }
            };

            ws.onerror = () => {
                log('WebSocket error', 'error');
            };

            ws.onclose = () => {
                isConnected = false;
                statusText.textContent = 'Disconnected';
                statusText.style.color = '#ff7b72';
                connectBtn.textContent = 'Connect';
                connectBtn.classList.remove('connected');
                recordBtn.disabled = true;
                stopBtn.disabled = true;
                log('WebSocket closed', 'warn');
            };
        }

        function disconnect() {
            if (ws) {
                ws.close();
                ws = null;
            }
        }

        function addSegment(text, segNum) {
            if (!text || text.trim() === '') return;

            const segmentDiv = document.createElement('div');
            segmentDiv.className = 'segment';
            segmentDiv.innerHTML = `<div style="font-size:11px;color:#667eea;margin-bottom:5px;">Segment ${segNum}</div>${escapeHtml(text)}`;

            resultEl.insertBefore(segmentDiv, resultEl.firstChild);

            const placeholder = resultEl.querySelector('.placeholder');
            if (placeholder) {
                placeholder.remove();
            }

            log(`Transcribed: "${text}"`, 'success');
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        connectBtn.onclick = () => {
            if (isConnected) {
                disconnect();
            } else {
                connect();
            }
        };

        function drawVisualizer() {
            if (!analyser) return;

            const bufferLength = analyser.frequencyBinCount;
            const dataArray = new Uint8Array(bufferLength);
            analyser.getByteFrequencyData(dataArray);

            const width = canvas.offsetWidth;
            const height = canvas.offsetHeight;

            ctx.fillStyle = 'rgba(15, 12, 41, 0.3)';
            ctx.fillRect(0, 0, width, height);

            const barWidth = (width / bufferLength) * 2.5;
            let x = 0;

            for (let i = 0; i < bufferLength; i++) {
                const barHeight = (dataArray[i] / 255) * height * 0.9;
                const hue = (i / bufferLength) * 60 + 240;
                ctx.fillStyle = `hsl(${hue}, 80%, 60%)`;
                ctx.fillRect(x, height - barHeight, barWidth, barHeight);
                x += barWidth + 1;
            }

            animationId = requestAnimationFrame(drawVisualizer);
        }

        async function startRecording() {
            try {
                mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                audioContext = new AudioContext({ sampleRate: 16000 });
                analyser = audioContext.createAnalyser();
                analyser.fftSize = 256;

                const source = audioContext.createMediaStreamSource(mediaStream);
                source.connect(analyser);

                const bufferSize = 4096;
                processor = audioContext.createScriptProcessor(bufferSize, 1, 1);
                source.connect(processor);
                processor.connect(audioContext.destination);

                processor.onaudioprocess = (e) => {
                    if (!isRecording || !isConnected) return;

                    const inputData = e.inputBuffer.getChannelData(0);
                    const pcm16 = new Int16Array(inputData.length);
                    for (let i = 0; i < inputData.length; i++) {
                        const s = Math.max(-1, Math.min(1, inputData[i]));
                        pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                    }

                    ws.send(pcm16.buffer);
                };

                isRecording = true;
                recordBtn.classList.add('recording');
                recordBtn.textContent = 'Recording...';

                drawVisualizer();
                log('Recording started', 'success');

            } catch (err) {
                log(`Microphone error: ${err.message}`, 'error');
            }
        }

        function stopRecording() {
            isRecording = false;

            if (animationId) {
                cancelAnimationFrame(animationId);
                animationId = null;
            }

            if (processor) {
                processor.disconnect();
                processor = null;
            }

            if (audioContext) {
                audioContext.close();
                audioContext = null;
            }

            if (mediaStream) {
                mediaStream.getTracks().forEach(track => track.stop());
                mediaStream = null;
            }

            recordBtn.classList.remove('recording');
            recordBtn.textContent = 'Start Recording';

            if (ws && isConnected) {
                ws.send(JSON.stringify({ type: 'done' }));
                log('Sent "done" signal', 'info');
            }

            log('Recording stopped', 'info');
        }

        recordBtn.onclick = () => {
            if (!isRecording) {
                startRecording();
            }
        };

        stopBtn.onclick = () => {
            stopRecording();
        };

        log('Ready. Click Connect to start.', 'info');
    </script>
</body>
</html>'''


# ============================================================================
# STARTUP & STATE
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize both TTS and ASR services on startup."""

    # Get configuration from environment
    kokoro_lang_codes = os.environ.get("KOKORO_LANG_CODES", "a,b,h,j").split(",")
    kokoro_device = os.environ.get("KOKORO_DEVICE", "cuda")
    whisper_device = os.environ.get("WHISPER_DEVICE", "cuda")
    whisper_model = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")

    print("=" * 60)
    print("  Unified Voice Server - Kokoro TTS + Whisper ASR")
    print("=" * 60)

    # Initialize Kokoro TTS
    print("\n[startup] Initializing Kokoro TTS...")
    tts_service = KokoroTTSService(lang_codes=kokoro_lang_codes, device=kokoro_device)
    tts_service.load()
    app.state.tts_service = tts_service
    app.state.tts_lang_codes = kokoro_lang_codes
    print(f"[startup] Kokoro TTS ready. Languages: {', '.join(tts_service.pipelines.keys())}")

    # Initialize Whisper ASR
    print("\n[startup] Initializing Whisper ASR...")
    asr_service = WhisperASRService(model_name=whisper_model, device=whisper_device)
    asr_service.load()
    app.state.asr_service = asr_service
    app.state.asr_device = whisper_device
    print("[startup] Whisper ASR ready.")

    print("\n" + "=" * 60)
    print("  Server ready!")
    print("  TTS endpoint:  WS /stream/tts")
    print("  ASR endpoint:  WS /stream/asr")
    print("  TTS client:    GET /tts")
    print("  ASR client:    GET /asr")
    print("=" * 60)


# ============================================================================
# HTTP ENDPOINTS
# ============================================================================

@app.get("/")
async def index():
    """Root endpoint - server info."""
    return {
        "service": "Unified Voice Server",
        "status": "running",
        "endpoints": {
            "tts_websocket": "/stream/tts",
            "asr_websocket": "/stream/asr",
            "tts_client": "/tts",
            "asr_client": "/asr",
            "config": "/config",
            "health": "/health",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "tts_loaded": hasattr(app.state, "tts_service") and app.state.tts_service is not None,
        "asr_loaded": hasattr(app.state, "asr_service") and app.state.asr_service is not None,
    }


@app.get("/config")
async def config():
    """Get server configuration."""
    cfg = {
        "tts": {
            "available": hasattr(app.state, "tts_service"),
            "languages": app.state.tts_lang_codes if hasattr(app.state, "tts_lang_codes") else [],
            "loaded_pipelines": list(app.state.tts_service.pipelines.keys()) if hasattr(app.state, "tts_service") and app.state.tts_service else [],
        },
        "asr": {
            "available": hasattr(app.state, "asr_service"),
            "device": app.state.asr_device if hasattr(app.state, "asr_device") else "unknown",
        },
    }
    return cfg


@app.get("/tts", response_class=HTMLResponse)
async def tts_client():
    """Serve Kokoro TTS HTML client."""
    return KOKORO_HTML


@app.get("/asr", response_class=HTMLResponse)
async def asr_client():
    """Serve Whisper ASR HTML client."""
    return WHISPER_HTML


@app.get("/languages")
async def get_supported_languages():
    """Get supported languages for TTS."""
    language_info = {
        "a": {"code": "a", "name": "American English", "flag": "🇺🇸"},
        "b": {"code": "b", "name": "British English", "flag": "🇬🇧"},
        "h": {"code": "h", "name": "Hindi", "flag": "🇮🇳"},
        "j": {"code": "j", "name": "Japanese", "flag": "🇯🇵"},
    }

    languages_list = []
    for code, info in language_info.items():
        languages_list.append({
            "code": info["code"],
            "name": info["name"],
            "flag": info["flag"],
        })

    return {
        "supported_languages": languages_list,
        "loaded_languages": list(app.state.tts_service.pipelines.keys()) if hasattr(app.state, "tts_service") and app.state.tts_service else [],
    }


# ============================================================================
# WEBSOCKET ENDPOINTS
# ============================================================================

@app.websocket("/stream/tts")
async def websocket_tts(ws: WebSocket) -> None:
    """WebSocket endpoint for Kokoro TTS streaming."""
    await ws.accept()

    service = app.state.tts_service if hasattr(app.state, "tts_service") else None
    if not service or not service.pipelines:
        await ws.send_json({"type": "error", "message": "TTS service not available"})
        await ws.close()
        return

    try:
        speed = float(ws.query_params.get("speed", 1.0))
        voice_param = ws.query_params.get("voice")
        lang_code = ws.query_params.get("lang_code")

        event_loop = asyncio.get_running_loop()
        PUNCTUATION_MARKS = {'.', ',', '!', '?', ';', ':', '\n'}

        text_buffer = ""
        generation_active = False
        generation_thread = None
        audio_queue: asyncio.Queue = asyncio.Queue()
        stop_signal = threading.Event()
        chunk_count = 0
        text_chunks_received = 0

        def generate(text_to_generate: str):
            nonlocal chunk_count
            try:
                for audio_chunk in service.stream(
                    text_to_generate,
                    voice=voice_param,
                    speed=speed,
                    lang_code=lang_code,
                    stop_event=stop_signal,
                ):
                    if stop_signal.is_set():
                        break
                    asyncio.run_coroutine_threadsafe(audio_queue.put(audio_chunk), event_loop)

                silence = np.zeros(int(0.03 * TTS_SAMPLE_RATE), dtype=np.float32)
                asyncio.run_coroutine_threadsafe(audio_queue.put(silence), event_loop)
            except Exception as e:
                print(f"[TTS ERROR] {e}")
            finally:
                asyncio.run_coroutine_threadsafe(audio_queue.put(None), event_loop)

        def should_trigger_generation(text: str) -> bool:
            if not text:
                return False
            stripped = text.rstrip()
            return bool(stripped) and stripped[-1] in PUNCTUATION_MARKS

        def start_generation(text: str):
            nonlocal generation_active, generation_thread, chunk_count
            if text.strip() and not generation_active:
                print(f"[TTS] Starting generation: \"{text[:50]}...\"")
                generation_active = True
                stop_signal.clear()
                chunk_count = 0
                generation_thread = threading.Thread(target=generate, args=(text,), daemon=True)
                generation_thread.start()

        await ws.send_json({"type": "ready"})

        while ws.client_state == WebSocketState.CONNECTED:
            try:
                audio = await asyncio.wait_for(audio_queue.get(), timeout=0.01)
                if audio is None:
                    print(f"[TTS] Generation complete - {chunk_count} audio chunks")
                    await ws.send_json({"type": "complete"})
                    generation_active = False
                    if generation_thread:
                        generation_thread.join(timeout=1)
                        generation_thread = None
                    stop_signal.clear()
                    chunk_count = 0
                    continue
                payload = service.chunk_to_pcm16(audio)
                await ws.send_bytes(payload)
                chunk_count += 1
            except asyncio.TimeoutError:
                pass

            try:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=0.01)
            except asyncio.TimeoutError:
                continue

            msg_type = msg.get("type")

            if msg_type == "text":
                chunk = msg.get("content", "")
                text_chunks_received += 1
                print(f"[TTS] Received text chunk #{text_chunks_received}: \"{chunk[:50]}...\"")
                text_buffer += chunk

                if should_trigger_generation(text_buffer):
                    start_generation(text_buffer)
                    text_buffer = ""

            elif msg_type == "done":
                print(f"[TTS] Received 'done' signal (total text chunks: {text_chunks_received})")
                if text_buffer.strip():
                    start_generation(text_buffer)
                    text_buffer = ""
                elif not generation_active:
                    await ws.send_json({"type": "complete"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[TTS ERROR] {e}")
        traceback.print_exc()
    finally:
        stop_signal.set()
        if generation_thread:
            generation_thread.join(timeout=1)
        try:
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.close()
        except:
            pass


@app.websocket("/stream/asr")
async def websocket_asr(ws: WebSocket) -> None:
    """WebSocket endpoint for Whisper ASR streaming."""
    await ws.accept()

    service = app.state.asr_service if hasattr(app.state, "asr_service") else None
    if not service or not service.model:
        await ws.send_json({"type": "error", "message": "ASR service not available"})
        await ws.close()
        return

    try:
        language = ws.query_params.get("language", "auto")
        temperature = float(ws.query_params.get("temperature", 0.0))

        bytes_per_sample = 2
        frame_duration_ms = 10
        frame_size = int(ASR_SAMPLE_RATE * frame_duration_ms / 1000)
        frame_bytes = frame_size * bytes_per_sample

        streaming_buffer = StreamingAudioBuffer(
            sample_rate=ASR_SAMPLE_RATE,
            buffer_duration_ms=1500,
            enable_silence_flush=True,
        )

        audio_buffer = bytearray()
        segment_count = 0

        await ws.send_json({
            "type": "ready",
            "sample_rate": ASR_SAMPLE_RATE,
            "channels": CHANNELS,
        })

        def is_silent(audio: np.ndarray, threshold: float = 0.008) -> bool:
            return np.sqrt(np.mean(audio**2)) < threshold

        while ws.client_state == WebSocketState.CONNECTED:
            try:
                data = await asyncio.wait_for(ws.receive(), timeout=0.1)

                if "bytes" in data:
                    audio_chunk = data["bytes"]
                    audio_buffer.extend(audio_chunk)

                    while len(audio_buffer) >= frame_bytes:
                        frame_bytes_data = bytes(audio_buffer[:frame_bytes])
                        audio_buffer = audio_buffer[frame_bytes:]

                        frame_int16 = np.frombuffer(frame_bytes_data, dtype=np.int16)
                        frame_float32 = frame_int16.astype(np.float32) / 32768.0

                        buffered_audio = streaming_buffer.add_frame(frame_float32)

                        if buffered_audio is not None:
                            segment_count += 1
                            duration = len(buffered_audio) / ASR_SAMPLE_RATE

                            if duration < 0.3 or is_silent(buffered_audio):
                                continue

                            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                            sf.write(temp_file.name, buffered_audio, ASR_SAMPLE_RATE)
                            temp_file.close()

                            result = service.transcribe(
                                audio_path=temp_file.name,
                                language=language,
                                temperature=temperature,
                            )

                            text = result.get("text", "").strip()
                            os.unlink(temp_file.name)

                            if text:
                                await ws.send_json({
                                    "type": "segment_complete",
                                    "text": text,
                                    "segment": segment_count,
                                })

                elif "text" in data:
                    try:
                        msg = json.loads(data["text"])
                        if msg.get("type") == "done":
                            break
                    except json.JSONDecodeError:
                        pass

            except asyncio.TimeoutError:
                continue

        # Flush remaining audio
        while len(audio_buffer) >= frame_bytes:
            frame_bytes_data = bytes(audio_buffer[:frame_bytes])
            audio_buffer = audio_buffer[frame_bytes:]

            frame_int16 = np.frombuffer(frame_bytes_data, dtype=np.int16)
            frame_float32 = frame_int16.astype(np.float32) / 32768.0
            streaming_buffer.add_frame(frame_float32)

        final_audio = streaming_buffer.flush()

        if final_audio is not None and len(final_audio) > 0 and not is_silent(final_audio):
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            sf.write(temp_file.name, final_audio, ASR_SAMPLE_RATE)
            temp_file.close()

            result = service.transcribe(
                audio_path=temp_file.name,
                language=language,
                temperature=temperature,
            )

            text = result.get("text", "").strip()
            os.unlink(temp_file.name)

            if text:
                await ws.send_json({
                    "type": "segment_complete",
                    "text": text,
                    "segment": "final",
                })

        await ws.send_json({"type": "complete"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ASR ERROR] {e}")
        traceback.print_exc()
    finally:
        try:
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.close()
        except:
            pass


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Unified Voice Server - Kokoro TTS + Whisper ASR")
    parser.add_argument("--host", type=str, default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8888")))

    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
