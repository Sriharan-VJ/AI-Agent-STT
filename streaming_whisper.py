"""
Whisper Large Turbo v3 - WebSocket Speech-to-Text Server

Single file implementation for real-time ASR using OpenAI Whisper Large v3 Turbo model.
Supports streaming audio via WebSocket with buffering and silence detection.

Based on the architecture from app.py (VibeVoice ASR), but uses Whisper instead.

Usage:
    # Set environment variables
    export WHISPER_DEVICE=cuda  # or cpu, mps
    export WHISPER_MODEL=openai/whisper-large-v3-turbo
    export WHISPER_COMPUTE_TYPE=float16  # or int8 for CPU

    # Run server
    python whisper_asr.py

    # Or specify model directly
    python whisper_asr.py --model openai/whisper-large-v3-turbo --device cuda

WebSocket Client Connection:
    ws://localhost:8000/stream/asr?language=en&temperature=0.0&buffer_duration_ms=1500

Query Parameters:
    - language: Language code (en, auto, zh, es, fr, de, ja, ko, etc.)
    - temperature: Sampling temperature (0.0 = greedy, 0.2-0.5 = more diverse)
    - buffer_duration_ms: Audio buffer size in milliseconds (default: 1500)
    - silence_flush: Enable/disable silence flush (true/false, default: true)
    - vad_threshold: Voice activity detection threshold (0.0-1.0, default: 0.5)
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Iterator

import numpy as np
import torch
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState
import uvicorn

# Try importing whisper
try:
    import whisper

    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("[WARNING] whisper not installed. Install with: pip install openai-whisper")

# Try importing faster-whisper (recommended for production)
try:
    from faster_whisper import WhisperModel

    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False
    print("[INFO] faster-whisper not installed. For better performance, install with:")
    print("       pip install faster-whisper")

# Try importing transformers (alternative backend)
try:
    from transformers import (
        AutoProcessor,
        AutoModelForSpeechSeq2Seq,
        pipeline,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[INFO] transformers not installed. Install with: pip install transformers")

# Try importing silero VAD for voice activity detection
try:
    from silero_vad import load_silero_vad, read_audio

    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False
    print("[INFO] silero-vad not installed. Install with: pip install silero-vad")

# Try importing DeepFilterNet for noise cancellation
try:
    from df.enhance import enhance, init_df

    DEEPFILTERNET_AVAILABLE = True
except ImportError:
    DEEPFILTERNET_AVAILABLE = False
    print("[INFO] deepfilternet not installed. Install with: pip install deepfilternet")

# Try importing SAM-Audio for source separation
try:
    from sam_audio.model import SAMAudio
    from sam_audio.processor import SAMAudioProcessor

    SAM_AUDIO_AVAILABLE = True
except ImportError:
    SAM_AUDIO_AVAILABLE = False
    print("[INFO] sam-audio not installed. Install with: pip install sam-audio")

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1


def get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    import datetime

    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


# ==============================================================================
# VOICE ACTIVITY DETECTION (VAD)
# ==============================================================================


class SimpleVAD:
    """
    Simple energy-based Voice Activity Detection.
    Alternative to Silero VAD when it's not available.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        threshold: float = 0.5,
        speech_pad_ms: int = 100,
    ):
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.threshold = threshold
        self.speech_pad_frames = int(speech_pad_ms / frame_duration_ms)
        self.speech_frames = 0

    def _compute_energy(self, audio: np.ndarray) -> float:
        """Compute RMS energy of audio frame."""
        rms = np.sqrt(np.mean(audio**2))
        return rms

    def is_speech(self, audio: np.ndarray) -> bool:
        """
        Detect if audio frame contains speech.
        Uses energy-based threshold with hysteresis.
        """
        energy = self._compute_energy(audio)

        # Normalize energy (typical speech RMS: 0.01-0.5)
        normalized_energy = min(energy * 5, 1.0)

        is_speech_frame = normalized_energy > self.threshold

        # Apply speech padding (hysteresis)
        if is_speech_frame:
            self.speech_frames = self.speech_pad_frames
        elif self.speech_frames > 0:
            self.speech_frames -= 1
            is_speech_frame = True

        return is_speech_frame

    def reset(self) -> None:
        """Reset VAD state."""
        self.speech_frames = 0


class SileroVAD:
    """
    Silero VAD wrapper for high-quality voice activity detection.
    More accurate than energy-based VAD.

    NOTE: Silero VAD requires at least 512 samples (32ms at 16kHz) to work.
    Shorter chunks are buffered until enough audio is accumulated.
    """

    # Minimum samples required by Silero VAD (32ms at 16kHz)
    MIN_SAMPLES = 512

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        speech_pad_ms: int = 100,
    ):
        if not VAD_AVAILABLE:
            raise RuntimeError(
                "Silero VAD not available. Install with: pip install silero-vad"
            )

        self.sample_rate = sample_rate
        self.threshold = threshold

        # Load Silero VAD model
        self.model = load_silero_vad()
        self.model.eval()

        if torch.cuda.is_available():
            self.model = self.model.cuda()

        self.speech_pad_samples = int(sample_rate * speech_pad_ms / 1000)
        self.speech_buffer = np.array([], dtype=np.float32)
        self.last_speech_result = False  # Cache last result for short chunks

    def is_speech(self, audio: np.ndarray) -> bool:
        """
        Detect if audio frame contains speech using Silero VAD.

        Buffers short audio chunks until MIN_SAMPLES (512) is accumulated,
        then runs VAD. Returns cached result for very short chunks.
        """
        # Ensure audio is float32 normalized [-1, 1]
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Handle int16 input
        if np.max(np.abs(audio)) > 1.0:
            audio = audio / 32768.0

        # Accumulate audio in buffer
        self.speech_buffer = np.concatenate([self.speech_buffer, audio])

        # If we don't have enough samples yet, return cached result or False
        if len(self.speech_buffer) < self.MIN_SAMPLES:
            return self.last_speech_result

        # We have enough samples - run VAD
        audio_to_process = self.speech_buffer[:self.MIN_SAMPLES]
        remaining_buffer = self.speech_buffer[self.MIN_SAMPLES:]

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio_to_process)

        if torch.cuda.is_available():
            audio_tensor = audio_tensor.cuda()

        # Get speech probability
        with torch.no_grad():
            prob = self.model(audio_tensor, self.sample_rate).item()

        self.last_speech_result = prob > self.threshold

        # Keep remaining samples for next call
        self.speech_buffer = remaining_buffer

        return self.last_speech_result

    def reset(self) -> None:
        """Reset VAD state."""
        self.speech_buffer = np.array([], dtype=np.float32)
        self.last_speech_result = False


# ==============================================================================
# NOISE FILTER (DeepFilterNet)
# ==============================================================================


class NoiseFilterService:
    """
    DeepFilterNet noise suppression service with stateful streaming.

    Each instance maintains its own state for proper streaming across
    audio frames. Model is globally shared, but state is per-instance.
    """

    _global_model = None
    _lock = threading.Lock()

    def __init__(self, enable: bool = True, device: str = "cuda"):
        self.enable = enable and DEEPFILTERNET_AVAILABLE
        self.device = device
        self.df_model = None
        self.df_state = None  # Per-connection state (NOT shared!)

        if not self.enable:
            return

        with self._lock:
            if NoiseFilterService._global_model is None:
                print("[NoiseFilter] Initializing DeepFilterNet model...")

                # Load model without state - state will be created per instance
                from df.enhance import init_df
                model, _, _ = init_df()

                # Move model to GPU if available
                if self.device == "cuda" and torch.cuda.is_available():
                    model = model.cuda()

                NoiseFilterService._global_model = model

                print("[NoiseFilter] DeepFilterNet initialized successfully")

        self.df_model = NoiseFilterService._global_model
        # Create fresh state for this instance
        self.reset_state()

    def reset_state(self) -> None:
        """Reset the internal state. Call for new sessions or when restarting."""
        if self.df_model is not None:
            # Create new state for this session
            from df.enhance import init_df
            _, self.df_state, _ = init_df()

    def filter(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """
        Apply DeepFilterNet enhancement to audio.

        Maintains internal state across calls for seamless streaming.
        Call reset_state() to start fresh (new session).
        """
        if not self.enable or self.df_model is None:
            return audio

        try:
            # Ensure float32 numpy
            audio = audio.astype(np.float32)

            # (T,) -> (T, 1)
            audio_tensor = torch.from_numpy(audio).unsqueeze(1)

            if self.device == "cuda" and torch.cuda.is_available():
                audio_tensor = audio_tensor.cuda(non_blocking=True)

            with torch.no_grad():
                # enhance() updates df_state in-place for streaming
                enhanced = enhance(
                    self.df_model,
                    self.df_state,
                    audio_tensor,
                )

            # IMPORTANT: move to CPU BEFORE numpy
            enhanced = enhanced.detach().cpu()

            return enhanced.squeeze(1).numpy()

        except Exception as e:
            print(f"[NoiseFilter ERROR] {e}")
            # fallback: return original audio
            return audio

# ==============================================================================
# SAM-AUDIO SERVICE
# ==============================================================================


class SAMAudioService:
    """
    SAM-Audio source separation wrapper.

    IMPORTANT:
    - Runs ONLY on buffered segments
    - Never per frame
    - Separates target speech from background noise
    """

    _global_model = None
    _global_processor = None
    _lock = threading.Lock()

    def __init__(self, device: str = "cuda", enable: bool = True):
        self.enable = enable
        self.device = device
        self.model = None
        self.processor = None

        if not self.enable:
            return

        try:
            with self._lock:
                if SAMAudioService._global_model is None:
                    print("[SAM-Audio] Loading model...")

                    from sam_audio.model import SAMAudio
                    from sam_audio.processor import SAMAudioProcessor
                    from sam_audio.model.config import SAMAudioConfig

                    # Load processor
                    processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")

                    # Manually load config and disable rankers (not needed for our use case)
                    from huggingface_hub import hf_hub_download
                    import json
                    import os

                    config_path = hf_hub_download(
                        repo_id="facebook/sam-audio-large",
                        filename="config.json",
                    )
                    with open(config_path) as f:
                        config_dict = json.load(f)

                    # Disable rankers and span_predictor to speed up loading
                    # We don't use reranking (reranking_candidates=1) or span prediction
                    config_dict["visual_ranker"] = None
                    config_dict["text_ranker"] = None
                    config_dict["span_predictor"] = None

                    config = SAMAudioConfig(**config_dict)
                    model = SAMAudio(config)

                    # Determine device
                    model_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
                    print(f"[SAM-Audio] Loading model on device: {model_device}")

                    # Load the checkpoint weights
                    checkpoint_path = hf_hub_download(
                        repo_id="facebook/sam-audio-large",
                        filename="checkpoint.pt",
                    )
                    state_dict = torch.load(
                        checkpoint_path,
                        weights_only=True,
                        map_location=model_device,
                    )
                    model.load_state_dict(state_dict, strict=False)

                    # Move model to device and set to eval mode
                    model = model.to(model_device)
                    model.eval()

                    SAMAudioService._global_model = model
                    SAMAudioService._global_processor = processor
                    print(f"[SAM-Audio] Model loaded on {model_device} (rankers disabled)")

            self.model = SAMAudioService._global_model
            self.processor = SAMAudioService._global_processor

        except Exception as e:
            print(f"[SAM-Audio ERROR] Failed to load model: {e}")
            import traceback
            traceback.print_exc()
            self.enable = False

    @torch.no_grad()
    def filter_speech(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Separate speech from background audio using SAM-Audio.

        Returns the separated speech (target audio).
        """
        if not self.enable:
            print("[SAM-Audio] Disabled (enable=False), returning original audio")
            return audio

        if self.model is None or self.processor is None:
            print("[SAM-Audio] Model or processor is None, returning original audio")
            return audio

        try:
            print(f"[SAM-Audio] Input audio shape: {audio.shape}, dtype: {audio.dtype}, SR: {sample_rate}Hz")

            # SAM-Audio expects audio at 48kHz with shape (channels, time)
            # Resample from current sample rate to 48kHz
            import torchaudio.functional as F

            # Convert to tensor: (T,) -> (1, T) - add channel dimension
            audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)

            # Resample to 48kHz (SAM-Audio requirement)
            target_sr = 48000
            if sample_rate != target_sr:
                audio_tensor = F.resample(
                    audio_tensor,
                    orig_freq=sample_rate,
                    new_freq=target_sr,
                )
                print(f"[SAM-Audio] Resampled from {sample_rate}Hz to {target_sr}Hz, new shape: {audio_tensor.shape}")

            # Use the processor to create the batch
            batch = self.processor(
                descriptions=[""],  # Empty description for basic speech separation
                audios=[audio_tensor],  # Pass as tensor list
            )

            # Get the actual device the model is on
            model_device = next(self.model.parameters()).device
            print(f"[SAM-Audio] Model device: {model_device}, Moving batch to same device")

            # Move batch to the same device as model
            batch = batch.to(model_device)

            # Run separation
            result = self.model.separate(
                batch=batch,
                reranking_candidates=1,
            )

            # Get the target (separated speech)
            separated = result.target[0]  # First (and only) batch item

            # Resample back to original sample rate
            if sample_rate != target_sr:
                separated = F.resample(
                    separated.unsqueeze(0),
                    orig_freq=target_sr,
                    new_freq=sample_rate,
                ).squeeze(0)

            # Convert back to numpy
            filtered = separated.cpu().numpy()

            # Ensure same length as input
            if len(filtered) != len(audio):
                if len(filtered) > len(audio):
                    filtered = filtered[:len(audio)]
                else:
                    filtered = np.pad(filtered, (0, len(audio) - len(filtered)))

            print(f"[SAM-Audio] Separated speech, output shape={filtered.shape}, SR: {sample_rate}Hz")
            return filtered.astype(np.float32)

        except Exception as e:
            print(f"[SAM-Audio ERROR] {e}")
            import traceback
            traceback.print_exc()
            return audio

# ==============================================================================
# STREAMING AUDIO BUFFER
# ==============================================================================


class StreamingAudioBuffer:
    """
    Real-time audio buffer for frame-by-frame processing.

    Implements semantic chunking with:
    - Maximum buffer duration
    - Silence detection for early flush
    - Voice activity detection (optional)
    """

    SILENCE_THRESHOLD = 0.01
    SILENCE_DURATION_MS = 400
    MIN_BUFFER_MS = 800

    def __init__(
        self,
        sample_rate: int = 16000,
        buffer_duration_ms: int = 1500,
        enable_silence_flush: bool = True,
        vad: Optional[Callable[[np.ndarray], bool]] = None,
        min_speech_duration_ms: int = 300,
    ):
        self.sample_rate = sample_rate
        self.buffer_size_samples = int(sample_rate * buffer_duration_ms / 1000)
        self.min_buffer_samples = int(sample_rate * self.MIN_BUFFER_MS / 1000)
        self.enable_silence_flush = enable_silence_flush

        # VAD settings
        self.vad = vad
        self.min_speech_samples = int(sample_rate * min_speech_duration_ms / 1000)
        self.speech_detected = False
        self.speech_samples = 0

        # Audio buffers
        self.buffer: np.ndarray = np.array([], dtype=np.float32)
        self.silence_buffer: np.ndarray = np.array([], dtype=np.float32)
        self.silence_frames = 0
        self.silence_frame_threshold = int(
            sample_rate * self.SILENCE_DURATION_MS / 1000
        )
        self.lock = threading.Lock()

    def _is_silence(self, audio: np.ndarray) -> bool:
        """Detect silence using RMS energy."""
        rms = np.sqrt(np.mean(audio**2))
        return rms < self.SILENCE_THRESHOLD

    def add_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Add an audio frame to the buffer.
        Returns accumulated audio when ready for processing.
        """
        with self.lock:
            self.buffer = np.concatenate([self.buffer, frame])

            # Check VAD if enabled
            if self.vad is not None:
                is_speech = self.vad(frame)  # vad is the is_speech method, call it directly
                if is_speech:
                    self.speech_detected = True
                    self.speech_samples += len(frame)

            # Check for silence after minimum buffer time
            if (
                self.enable_silence_flush
                and len(self.buffer) >= self.min_buffer_samples
            ):
                if self._is_silence(frame):
                    self.silence_buffer = np.concatenate([self.silence_buffer, frame])
                    self.silence_frames += len(frame)

                    if self.silence_frames >= self.silence_frame_threshold:
                        # Check if we have enough speech
                        has_speech = (
                            not self.vad
                            or self.speech_detected
                            or np.sqrt(
                                np.mean(self.buffer[: -self.silence_frames] ** 2)
                            )
                            > self.SILENCE_THRESHOLD
                        )

                        if has_speech:
                            # Flush buffer excluding silence tail
                            audio_to_process = self.buffer[
                                : -self.silence_frames
                            ].copy()
                            self.buffer = np.array([], dtype=np.float32)
                            self.silence_buffer = np.array([], dtype=np.float32)
                            self.silence_frames = 0
                            self.speech_detected = False
                            self.speech_samples = 0
                            return audio_to_process
                else:
                    # Not silence - reset silence tracking
                    self.silence_buffer = np.array([], dtype=np.float32)
                    self.silence_frames = 0

            # Buffer size threshold reached
            if len(self.buffer) >= self.buffer_size_samples:
                # Check if we have speech if VAD is enabled
                if self.vad and not self.speech_detected:
                    # No speech detected, skip this chunk
                    self.buffer = np.array([], dtype=np.float32)
                    self.silence_buffer = np.array([], dtype=np.float32)
                    self.silence_frames = 0
                    return None

                audio_to_process = self.buffer.copy()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                self.speech_detected = False
                self.speech_samples = 0
                return audio_to_process

            return None

    def flush(self) -> Optional[np.ndarray]:
        """Flush any remaining audio in the buffer."""
        with self.lock:
            if len(self.buffer) > 0:
                # Check if we have speech if VAD is enabled
                if self.vad and not self.speech_detected:
                    return None

                audio_to_process = self.buffer.copy()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                self.speech_detected = False
                self.speech_samples = 0
                return audio_to_process
            return None

    def reset(self) -> None:
        """Clear the buffer."""
        with self.lock:
            self.buffer = np.array([], dtype=np.float32)
            self.silence_buffer = np.array([], dtype=np.float32)
            self.silence_frames = 0
            self.speech_detected = False
            self.speech_samples = 0


# ==============================================================================
# WHISPER ASR SERVICE
# ==============================================================================


class WhisperASRService:
    """
    Speech-to-Text service using Whisper Large v3 Turbo model.

    Supports multiple backends:
    1. faster-whisper (recommended) - Fastest, lowest memory
    2. transformers - Good balance of speed and quality
    3. openai-whisper - Original implementation, slower
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        backend: str = "auto",
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.backend = backend

        # Model and processor
        self.model = None
        self.processor = None
        self.pipeline = None

        # Determine optimal backend
        self._selected_backend = self._determine_backend()

        print(f"[WhisperASR] Initializing with model: {model_name}")
        print(f"[WhisperASR] Device: {device}, Compute type: {compute_type}")
        print(f"[WhisperASR] Backend: {self._selected_backend}")

    def _determine_backend(self) -> str:
        """Determine the best available backend."""
        if self.backend != "auto":
            return self.backend

        # Priority: faster-whisper > transformers > whisper
        if FASTER_WHISPER_AVAILABLE:
            return "faster-whisper"
        elif TRANSFORMERS_AVAILABLE:
            return "transformers"
        elif WHISPER_AVAILABLE:
            return "whisper"
        else:
            raise RuntimeError(
                "No Whisper backend available. Install one of:\n"
                "  - pip install faster-whisper (recommended)\n"
                "  - pip install transformers torch\n"
                "  - pip install openai-whisper"
            )

    def load(self) -> None:
        """Load the Whisper model."""
        if self._selected_backend == "faster-whisper":
            self._load_faster_whisper()
        elif self._selected_backend == "transformers":
            self._load_transformers()
        elif self._selected_backend == "whisper":
            self._load_openai_whisper()

        print(f"[WhisperASR] Model loaded successfully!")

    def _load_faster_whisper(self) -> None:
        """Load faster-whisper model (recommended)."""
        # Device mapping for faster-whisper
        device_index = 0 if self.device == "cuda" else None

        # Compute type mapping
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

    def _load_transformers(self) -> None:
        """Load transformers Whisper model."""
        import huggingface_hub
        from transformers import utils

        # Log cache directory
        cache_dir = huggingface_hub.constants.HF_HUB_CACHE
        print(f"[WhisperASR] HuggingFace Cache: {cache_dir}")

        # Check what's cached
        from huggingface_hub import scan_cache_dir

        try:
            cache_info = scan_cache_dir()
            print(f"[WhisperASR] Cache size: {cache_info.size_on_disk_str}")
            print(f"[WhisperASR] Cached repos: {len(list(cache_info.repos))}")
        except:
            print(f"[WhisperASR] Cache scan skipped")

        # Disable progress bar spam, enable concise logging
        utils.logging.set_verbosity_info()

        print(f"[WhisperASR] Loading model: {self.model_name}")
        print(f"[WhisperASR] This may take a moment on first run...")

        # Torch dtype mapping
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self.compute_type, torch.float16)

        if self.device == "cpu":
            torch_dtype = torch.float32

        # Load model with local_files_only first to check cache
        try:
            print(f"[WhisperASR] Checking cache for {self.model_name}...")
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                use_safetensors=True,
                local_files_only=True,
            )
            print(f"[WhisperASR] Model loaded from cache!")
        except Exception:
            print(f"[WhisperASR] Downloading {self.model_name}...")
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                use_safetensors=True,
            )
            print(f"[WhisperASR] Model downloaded and cached!")

        # Move to device
        if self.device == "cuda":
            print(f"[WhisperASR] Moving model to CUDA...")
            self.model.to("cuda")
        elif self.device == "mps":
            print(f"[WhisperASR] Moving model to MPS...")
            self.model.to("mps")

        self.model.eval()

        # Load processor
        print(f"[WhisperASR] Loading processor...")
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                local_files_only=True,
            )
            print(f"[WhisperASR] Processor loaded from cache!")
        except Exception:
            print(f"[WhisperASR] Downloading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            print(f"[WhisperASR] Processor downloaded and cached!")

        # Create pipeline
        self.pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=self.device if self.device in ["cuda", "mps"] else "cpu",
            ignore_warning=True
        )

    def _load_openai_whisper(self) -> None:
        """Load OpenAI Whisper model."""
        import whisper

        # Map device names
        device_map = {
            "cuda": "cuda" if torch.cuda.is_available() else "cpu",
            "mps": "mps" if torch.backends.mps.is_available() else "cpu",
            "cpu": "cpu",
        }

        self.model = whisper.load_model(
            self.model_name.replace("openai/", ""),
            device=device_map.get(self.device, "cpu"),
        )

  

    def transcribe(
        self,
        audio_path: str,
        language: str = "auto",
        temperature: float = 0.0,
        initial_prompt: Optional[str] = None,
        vad_filter: bool = False,
    ) -> Dict[str, Any]:
        """
        Transcribe audio file using Whisper.

        Args:
            audio_path: Path to audio file (16kHz, mono, WAV)
            language: Language code or "auto" for auto-detection
            temperature: Sampling temperature (0.0 = greedy, higher = more diverse)
            initial_prompt: Optional text to guide transcription
            vad_filter: Apply VAD filter (faster-whisper only)

        Returns:
            Dictionary with transcription results
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call load() first.")

        try:
            

            if self._selected_backend == "faster-whisper":
                return self._transcribe_faster_whisper(
                    audio_path, language, temperature, initial_prompt, vad_filter
                )
            elif self._selected_backend == "transformers":
                return self._transcribe_transformers(
                    audio_path, language, temperature, initial_prompt
                )
            else:
                return self._transcribe_openai_whisper(
                    audio_path, language, temperature, initial_prompt
                )

        except Exception as e:
            print(f"[WhisperASR ERROR] {e}")
            traceback.print_exc()
            return {
                "type": "segment",
                "text": "",
                "segments": [],
                "error": str(e),
            }

    def _transcribe_faster_whisper(
        self,
        audio_path: str,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
        vad_filter: bool,
    ) -> Dict[str, Any]:
        """Transcribe using faster-whisper."""
        # Language handling
        lang = None if language == "auto" else language

        # Temperature handling - FIX: Use single temperature for stability
        temperatures = [temperature] if temperature >= 0 else [0.0, 0.2, 0.4]

        # Transcribe with hallucination suppression
        segments, info = self.model.transcribe(
            audio_path,
            language=lang,
            beam_size=5 if temperature > 0 else 1,
            temperature=temperatures,
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
            word_timestamps=False,
            # Hallucination suppression parameters
            compression_ratio_threshold=2.4,  # Filter out repetitive/gibberish text
            no_speech_threshold=0.6,  # Filter out silence/background noise
            condition_on_previous_text=True,  # Use previous context for consistency
        )

        # Collect results
        full_text = ""
        segment_list = []

        for segment in segments:
            full_text += segment.text + " "
            segment_list.append(
                {
                    "text": segment.text.strip(),
                    "start": segment.start,
                    "end": segment.end,
                }
            )

        return {
            "type": "segment",
            "text": full_text.strip(),
            "segments": segment_list,
            "language": info.language,
            "language_probability": info.language_probability,
        }

    def _transcribe_transformers(
        self,
        audio_path: str,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
    ) -> Dict[str, Any]:
        """Transcribe using transformers pipeline."""
        # Language handling for transformers
        lang = None if language == "auto" else language

        use_sampling = temperature is not None and temperature > 0.0

        generate_kwargs = {
            "temperature": temperature if use_sampling else 0.0,
            "do_sample": use_sampling,
            "language": lang,
            # Hallucination suppression
            "repetition_penalty": 1.0,  # Don't penalize repetition (model handles internally)
        }

        # Transcribe with hallucination suppression
        result = self.pipeline(
            audio_path,
            generate_kwargs=generate_kwargs,
            return_timestamps=True,
            chunk_length_s=30,
        )

        # Parse results
        full_text = result.get("text", "").strip()

        # Extract segments if timestamps available
        segments = []
        if "chunks" in result:
            for chunk in result["chunks"]:
                segments.append(
                    {
                        "text": chunk.get("text", "").strip(),
                        "start": chunk.get("timestamp", [None, None])[0],
                        "end": chunk.get("timestamp", [None, None])[1],
                    }
                )

        return {
            "type": "segment",
            "text": full_text,
            "segments": segments,
        }

    def _transcribe_openai_whisper(
        self,
        audio_path: str,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
    ) -> Dict[str, Any]:
        """Transcribe using OpenAI Whisper."""
        # Language handling
        lang = None if language == "auto" else language

        # Transcribe with hallucination suppression
        result = self.model.transcribe(
            audio_path,
            language=lang,
            temperature=temperature if temperature > 0 else 0.0,
            initial_prompt=initial_prompt,
            # Hallucination suppression
            fp16=self.device == "cuda",  # Use FP16 on CUDA for better quality
            best_of=5 if temperature > 0 else None,  # Sample multiple candidates when using temperature
        )

        # Extract segments
        segments = []
        for seg in result.get("segments", []):
            segments.append(
                {
                    "text": seg.get("text", "").strip(),
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                }
            )

        return {
            "type": "segment",
            "text": result.get("text", "").strip(),
            "segments": segments,
            "language": result.get("language"),
        }


# ==============================================================================
# NON-SPEECH LABEL FILTER
# ==============================================================================


def filter_non_speech_labels(text: str) -> str:
    """
    Filter out non-speech labels from ASR transcription.
    Removes: [Music], [Noise], [Laughter], [Cough], etc.
    KEEPS: [Unintelligible] - so users know speech was detected but unclear

    This function helps reduce hallucinations from Whisper when it detects
    background noise or non-speech audio as content.
    """
    import re

    if not text:
        return text

    # List of non-speech labels to filter
    # NOTE: [Unintelligible] is intentionally NOT filtered - show it to users so they know speech happened
    non_speech_patterns = [
        r'\[Music\]',
        r'\[Noise\]',
        r'\[Laughter\]',
        r'\[Cough\]',
        r'\[Sigh\]',
        r'\[Breath\]',
        r'\[Clears Throat\]',
        r'\[Background Noise\]',
        r'\[Silence\]',
        r'\[Pause\]',
        r'\[Background\]',
        r'\[Applause\]',
        r'\[Footsteps\]',
        r'\[Door\]',
        r'\[Bell\]',
        r'\[Ring\]',
        # r'\[Unintelligible[^\]]*\]',  # DISABLED: Keep [Unintelligible] visible
    ]

    filtered_text = text
    for pattern in non_speech_patterns:
        filtered_text = re.sub(pattern, '', filtered_text, flags=re.IGNORECASE)

    # Clean up extra spaces and punctuation
    filtered_text = re.sub(r'\s+', ' ', filtered_text)  # Multiple spaces to single space
    filtered_text = re.sub(r'\s+[.,;!?:]\s+', ' ', filtered_text)  # Remove orphaned punctuation
    filtered_text = filtered_text.strip()

    # If result is empty or just punctuation, return empty string
    if not filtered_text or filtered_text in ['.', ',', '!', '?', ';', ':']:
        return ''

    return filtered_text


# ==============================================================================
# FASTAPI APPLICATION
# ==============================================================================

app = FastAPI(title="Whisper Large v3 Turbo ASR Server")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global state
@app.on_event("startup")
async def startup_event():
    """Initialize the Whisper ASR service on startup."""
    # Configure HuggingFace cache directory
    hf_cache = os.environ.get("HF_HOME", os.environ.get("HUGGINGFACE_HUB_CACHE", None))
    if hf_cache:
        os.environ["HF_HOME"] = hf_cache
        print(f"[startup] HuggingFace Cache: {hf_cache}")

    model_path = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
    device = os.environ.get(
        "WHISPER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
    )
    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
    backend = os.environ.get("WHISPER_BACKEND", "auto")

    print(f"[startup] Initializing Whisper ASR Service")
    print(f"[startup] Model: {model_path}")
    print(f"[startup] Device: {device}")
    print(f"[startup] Compute Type: {compute_type}")
    print(f"[startup] Backend: {backend}")

    # Create service
    asr_service = WhisperASRService(
        model_name=model_path,
        device=device,
        compute_type=compute_type,
        backend=backend,
    )

    # Load model
    asr_service.load()

    app.state.asr_service = asr_service
    app.state.device = device

    print(f"[startup] Whisper ASR Service ready!")

    # Pre-load SAM-Audio model (runs in worker process, not main process)
    if SAM_AUDIO_AVAILABLE:
        print("[startup] Pre-loading SAM-Audio model...")
        try:
            sam_audio_service = SAMAudioService(device=device, enable=True)
            if sam_audio_service.model is not None:
                print("[startup] SAM-Audio model pre-loaded successfully")
                app.state.sam_audio_service = sam_audio_service
            else:
                print("[startup] SAM-Audio failed to pre-load")
        except Exception as e:
            print(f"[startup] SAM-Audio pre-load error: {e}")
    else:
        print("[startup] SAM-Audio not available")


@app.get("/")
async def index():
    """Root endpoint."""
    return {
        "service": "Whisper Large v3 Turbo ASR",
        "status": "running",
        "model": os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo"),
        "device": app.state.device if hasattr(app.state, "device") else "unknown",
        "endpoints": {
            "websocket": "/stream/asr",
            "health": "/health",
            "config": "/config",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": app.state.asr_service is not None,
        "device": app.state.device if hasattr(app.state, "device") else "unknown",
    }


@app.get("/config")
async def config():
    """Get server configuration."""
    service: WhisperASRService = app.state.asr_service

    return {
        "model": service.model_name,
        "device": service.device,
        "compute_type": service.compute_type,
        "backend": service._selected_backend,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "vad_available": VAD_AVAILABLE,
        "deepfilternet_available": DEEPFILTERNET_AVAILABLE,
    }


# ==============================================================================
# WEBSOCKET ASR ENDPOINT
# ==============================================================================


@app.websocket("/stream/asr")
async def websocket_asr(ws: WebSocket) -> None:
    """
    WebSocket endpoint for streaming speech-to-text.

    Receives: PCM16 audio bytes at 16kHz
    Sends: JSON messages with transcriptions

    Query Parameters:
        - language: Language code (en, auto, zh, es, fr, de, ja, ko, etc.)
        - temperature: Sampling temperature (0.0-1.0, default: 0.2)
        - buffer_duration_ms: Buffer size in milliseconds (default: 1500)
        - silence_flush: Enable silence flush (true/false, default: true)
        - vad_threshold: VAD threshold (0.0-1.0, default: 0.5)
        - vad_enabled: Enable VAD (true/false, default: true)
        - noise_filter: Enable DeepFilterNet noise cancellation (true/false, default: true)
        - initial_prompt: Optional initial text prompt
        - debug: Enable debug mode to see raw unfiltered output (true/false, default: false)
    """
    client_host = ws.client.host if ws.client else "unknown"
    print(f"[ASR] WebSocket connection request from {client_host}")
    await ws.accept()
    print(f"[ASR] WebSocket connection ACCEPTED from {client_host}")

    service: WhisperASRService = app.state.asr_service
    if not service:
        print(f"[ASR] ERROR: ASR service not available")
        await ws.send_json({"type": "error", "message": "ASR service not available"})
        await ws.close(code=1011, reason="ASR not available")
        return

    # Parse query parameters
    language = ws.query_params.get("language", "auto")
    temperature = float(ws.query_params.get("temperature", 0.2))  # FIX: 0.2 default for better stability (like app.py)
    buffer_duration_ms = int(ws.query_params.get("buffer_duration_ms", 1500))
    enable_silence_flush = (
        ws.query_params.get("silence_flush", "true").lower() == "true"
    )
    vad_enabled = ws.query_params.get("vad_enabled", "true").lower() == "true"  # FIX: Default TRUE for better accuracy
    vad_threshold = float(ws.query_params.get("vad_threshold", 0.5))
    noise_filter_enabled = (
        ws.query_params.get("noise_filter", "true").lower() == "true"  # FIX: Default TRUE for noise cancellation
    )
    initial_prompt = ws.query_params.get("initial_prompt", None)
    debug_mode = ws.query_params.get("debug", "false").lower() == "true"
    sam_audio_enabled = (
        ws.query_params.get("sam_audio", "false").lower() == "true"
    )

    print(f"[ASR] Session params:")
    print(f"  - language: {language}")
    print(f"  - temperature: {temperature}")
    print(f"  - buffer_duration_ms: {buffer_duration_ms}")
    print(f"  - silence_flush: {enable_silence_flush}")
    print(f"  - vad_enabled: {vad_enabled}, vad_threshold: {vad_threshold}")
    print(f"  - noise_filter_enabled: {noise_filter_enabled}")
    print(f"  - sam_audio_enabled: {sam_audio_enabled}")
    print(f"  - debug_mode: {debug_mode}")

    sys.stdout.flush()

    # Initialize VAD if enabled
    vad = None
    if vad_enabled:
        if VAD_AVAILABLE:
            try:
                vad = SileroVAD(
                    sample_rate=SAMPLE_RATE,
                    threshold=vad_threshold,
                )
                print(f"[ASR] Silero VAD enabled")
            except Exception as e:
                print(f"[ASR] Failed to load Silero VAD: {e}")
                # Fall back to simple VAD
                vad = SimpleVAD(
                    sample_rate=SAMPLE_RATE,
                    threshold=vad_threshold,
                )
                print(f"[ASR] Using simple energy-based VAD")
        else:
            # Use simple VAD
            vad = SimpleVAD(
                sample_rate=SAMPLE_RATE,
                threshold=vad_threshold,
            )
            print(f"[ASR] Using simple energy-based VAD")

    # Initialize Noise Filter if enabled
    noise_filter = None
    if noise_filter_enabled:
        device_for_filter = app.state.device if hasattr(app.state, "device") else "cuda"
        noise_filter = NoiseFilterService(
            enable=True,
            device=device_for_filter,
        )
        # Reset state for fresh session (per-connection state)
        noise_filter.reset_state()
        print(f"[ASR] DeepFilterNet enabled with fresh state")

    # Initialize SAM-Audio if enabled
    sam_audio = None
    print(f"[ASR] SAM-Audio toggle from client: sam_audio_enabled={sam_audio_enabled}")
    if sam_audio_enabled:
        # Use pre-loaded service from startup
        if hasattr(app.state, "sam_audio_service") and app.state.sam_audio_service is not None:
            sam_audio = app.state.sam_audio_service
            print("[ASR] SAM-Audio enabled (using pre-loaded model)")
        else:
            print("[ASR] SAM-Audio not available - not loaded at startup")
    else:
        print("[ASR] SAM-Audio toggle is OFF")

    # Audio buffer configuration
    bytes_per_sample = 2  # PCM16
    frame_duration_ms = 10  # Process in 10ms frames
    frame_size = int(SAMPLE_RATE * frame_duration_ms / 1000)  # 160 samples
    frame_bytes = frame_size * bytes_per_sample  # 320 bytes

    # Streaming buffer
    streaming_buffer = StreamingAudioBuffer(
        sample_rate=SAMPLE_RATE,
        buffer_duration_ms=buffer_duration_ms,
        enable_silence_flush=enable_silence_flush,
        vad=vad.is_speech if vad else None,
    )

    # Raw audio buffer
    audio_buffer = bytearray()

    segment_count = 0

    # Send ready message
    await ws.send_json(
        {
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS,
            "frame_size_ms": frame_duration_ms,
            "buffer_duration_ms": buffer_duration_ms,
            "silence_flush_enabled": enable_silence_flush,
            "vad_enabled": vad is not None,
            "noise_filter_enabled": noise_filter is not None,
            "sam_audio_enabled": sam_audio is not None,
        }
    )
    print(f"[ASR] SENT JSON: {{'type': 'ready'}}")

    def is_silent(audio: np.ndarray, threshold: float = 0.008) -> bool:
        rms = np.sqrt(np.mean(audio**2))
        return rms < threshold
    try:
        while ws.client_state == WebSocketState.CONNECTED:
            try:
                data = await asyncio.wait_for(ws.receive(), timeout=0.1)

                if "bytes" in data:
                    audio_chunk = data["bytes"]
                    audio_buffer.extend(audio_chunk)

                    # Process audio in frames
                    while len(audio_buffer) >= frame_bytes:
                        # Extract one frame
                        frame_bytes_data = bytes(audio_buffer[:frame_bytes])
                        audio_buffer = audio_buffer[frame_bytes:]

                        # Convert PCM16 to float32
                        frame_int16 = np.frombuffer(frame_bytes_data, dtype=np.int16)
                        frame_float32 = frame_int16.astype(np.float32) / 32768.0

                        # Add to streaming buffer
                        buffered_audio = streaming_buffer.add_frame(frame_float32)

                        if buffered_audio is not None:
                            segment_count += 1
                            duration = len(buffered_audio) / SAMPLE_RATE
                            print(f"[ASR] Processing segment #{segment_count} ({duration:.2f}s)")

                            # Skip short segments ONLY when VAD is disabled
                            # When VAD is enabled, trust it to capture valid speech (allow shorter utterances like "yes", "no")
                            min_duration = 0.3 if vad_enabled else 0.6
                            if duration < min_duration:
                                print(f"[ASR] Segment too short (< {min_duration}s), skipping")
                                continue

                            audio_to_transcribe = buffered_audio

                            # ====================================================================
                            # AUDIO PROCESSING PIPELINE
                            # ====================================================================
                            print(f"[PIPELINE] Input: {len(buffered_audio)} samples @ {SAMPLE_RATE}Hz = {len(buffered_audio)/SAMPLE_RATE:.2f}s")

                            # 1. DeepFilterNet (Noise Suppression)
                            if noise_filter is not None:
                                print(f"[DeepFilterNet] ===== STEP 1: Noise Suppression =====")
                                print(f"[DeepFilterNet] Input: {len(audio_to_transcribe)} samples")
                                before_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                                print(f"[DeepFilterNet] Input RMS: {before_rms:.5f}")

                                audio_to_transcribe = noise_filter.filter(audio_to_transcribe, SAMPLE_RATE)

                                after_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                                print(f"[DeepFilterNet] Output RMS: {after_rms:.5f}")
                                print(f"[DeepFilterNet] RMS change: {(after_rms-before_rms)/before_rms*100:+.1f}%")
                                print(f"[DeepFilterNet] ===== Noise Suppression Complete =====")

                            # 2. SAM-Audio (Speech Source Separation)
                            if sam_audio is not None:
                                print(f"[SAM-Audio] ===== STEP 2: Speech Source Separation =====")
                                print(f"[SAM-Audio] Input: {len(audio_to_transcribe)} samples @ {SAMPLE_RATE}Hz")
                                before_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                                print(f"[SAM-Audio] Input RMS: {before_rms:.5f}")

                                audio_to_transcribe = sam_audio.filter_speech(
                                    audio_to_transcribe, SAMPLE_RATE
                                )

                                after_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                                print(f"[SAM-Audio] Output RMS: {after_rms:.5f}")
                                print(f"[SAM-Audio] RMS change: {(after_rms-before_rms)/before_rms*100:+.1f}%")
                                print(f"[SAM-Audio] ===== Speech Separation Complete =====")

                            print(f"[PIPELINE] Final: {len(audio_to_transcribe)} samples @ {SAMPLE_RATE}Hz = {len(audio_to_transcribe)/SAMPLE_RATE:.2f}s")
                            print(f"[PIPELINE] Audio processing complete")
                            # ====================================================================

                            if is_silent(audio_to_transcribe):
                                print("[ASR] Skipping silent segment")
                                continue

                            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                            temp_path = temp_file.name
                            sf.write(temp_path, audio_to_transcribe, SAMPLE_RATE)
                            temp_file.close()

                            # FIX: Always pass temperature (0.0 for greedy decoding, None causes issues)
                            temp_for_whisper = temperature

                            result = service.transcribe(
                                audio_path=temp_path,
                                language=language,
                                temperature=temp_for_whisper,
                                initial_prompt=initial_prompt,
                            )

                            raw_text = result.get("text", "").strip()

                            if not raw_text:
                                print("[ASR] Empty transcription, skipping")
                                os.unlink(temp_path)
                                continue

                            # Apply non-speech label filtering (unless in debug mode)
                            if debug_mode:
                                filtered_text = raw_text
                                print(f"[ASR] DEBUG MODE: raw=\"{raw_text}\"")
                            else:
                                filtered_text = filter_non_speech_labels(raw_text)
                                print(f'[ASR] Segment {segment_count}: raw="{raw_text}" -> filtered="{filtered_text}"')

                            # Only send if we have meaningful text (or in debug mode)
                            if filtered_text or debug_mode:
                                await ws.send_json({
                                    "type": "segment_complete",
                                    "text": filtered_text,
                                    "segment": segment_count,
                                    "language": result.get("language"),
                                })

                            os.unlink(temp_path)

                elif "text" in data:
                    try:
                        msg = json.loads(data["text"])
                        print(f"[ASR] RECEIVED JSON: {msg}")

                        if msg.get("type") == "done":
                            break
                        elif msg.get("type") == "reset":
                            streaming_buffer.reset()
                            if vad:
                                vad.reset()
                            if noise_filter:
                                noise_filter.reset_state()
                            await ws.send_json(
                                {"type": "status", "message": "Reset complete"}
                            )

                    except json.JSONDecodeError:
                        pass

            except asyncio.TimeoutError:
                continue

    except WebSocketDisconnect as e:
        print(f"[ASR] WebSocket disconnected - code: {e.code}, reason: {e.reason}")

    except Exception as e:
        print(f"[ASR ERROR] {e}")
        traceback.print_exc()

    finally:
        # Process remaining audio
        print(f"[ASR] Processing remaining audio...")
        sys.stdout.flush()

        while len(audio_buffer) >= frame_bytes:
            frame_bytes_data = bytes(audio_buffer[:frame_bytes])
            audio_buffer = audio_buffer[frame_bytes:]

            frame_int16 = np.frombuffer(frame_bytes_data, dtype=np.int16)
            frame_float32 = frame_int16.astype(np.float32) / 32768.0
            streaming_buffer.add_frame(frame_float32)

        # Flush buffer
        final_audio = streaming_buffer.flush()

        if final_audio is not None and len(final_audio) > 0:
            temp_path = None
            try:
                duration = len(final_audio) / SAMPLE_RATE
                print(f"[ASR] Processing final segment ({duration:.2f}s)")

                # Skip if segment is too short (conditional on VAD)
                min_duration = 0.3 if vad else 0.6
                if duration < min_duration:
                    print(f"[ASR] Final segment too short (< {min_duration}s), skipping")
                # Check if segment is silent
                elif is_silent(final_audio):
                    print("[ASR] Final segment is silent, skipping")
                else:
                    # Apply noise filtering if enabled
                    audio_to_transcribe = final_audio

                    # ====================================================================
                    # AUDIO PROCESSING PIPELINE (FINAL SEGMENT)
                    # ====================================================================
                    print(f"[PIPELINE] Starting audio processing for FINAL segment")
                    print(f"[PIPELINE] Input: {len(final_audio)} samples @ {SAMPLE_RATE}Hz = {duration:.2f}s")

                    # 1. DeepFilterNet (Noise Suppression)
                    if noise_filter is not None:
                        print(f"[DeepFilterNet] ===== STEP 1: Noise Suppression =====")
                        print(f"[DeepFilterNet] Input: {len(audio_to_transcribe)} samples")
                        before_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                        print(f"[DeepFilterNet] Input RMS: {before_rms:.5f}")

                        audio_to_transcribe = noise_filter.filter(audio_to_transcribe, SAMPLE_RATE)

                        after_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                        print(f"[DeepFilterNet] Output RMS: {after_rms:.5f}")
                        print(f"[DeepFilterNet] RMS change: {(after_rms-before_rms)/before_rms*100:+.1f}%")
                        print(f"[DeepFilterNet] ===== Noise Suppression Complete =====")

                    # 2. SAM-Audio (Speech Source Separation)
                    if sam_audio is not None:
                        print(f"[SAM-Audio] ===== STEP 2: Speech Source Separation =====")
                        print(f"[SAM-Audio] Input: {len(audio_to_transcribe)} samples @ {SAMPLE_RATE}Hz")
                        before_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                        print(f"[SAM-Audio] Input RMS: {before_rms:.5f}")

                        audio_to_transcribe = sam_audio.filter_speech(
                            audio_to_transcribe, SAMPLE_RATE
                        )

                        after_rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                        print(f"[SAM-Audio] Output RMS: {after_rms:.5f}")
                        print(f"[SAM-Audio] RMS change: {(after_rms-before_rms)/before_rms*100:+.1f}%")
                        print(f"[SAM-Audio] ===== Speech Separation Complete =====")

                    print(f"[PIPELINE] Final: {len(audio_to_transcribe)} samples @ {SAMPLE_RATE}Hz = {len(audio_to_transcribe)/SAMPLE_RATE:.2f}s")
                    print(f"[PIPELINE] Audio processing complete")
                    # ====================================================================

                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                    temp_path = temp_file.name
                    sf.write(temp_path, audio_to_transcribe, SAMPLE_RATE)
                    temp_file.close()

                    result = service.transcribe(
                        audio_path=temp_path,
                        language=language,
                        temperature=temperature,
                        initial_prompt=initial_prompt,
                    )

                    raw_text = result.get("text", "")

                    # Apply non-speech label filtering (unless in debug mode)
                    if debug_mode:
                        filtered_text = raw_text
                    else:
                        filtered_text = filter_non_speech_labels(raw_text)

                    if filtered_text or debug_mode:
                        await ws.send_json(
                            {
                                "type": "segment_complete",
                                "text": filtered_text,
                                "segment": "final",
                            }
                        )
                        print(f'[ASR] Final segment: raw="{raw_text}" -> filtered="{filtered_text}"')

            except Exception as e:
                print(f"[ASR] Error processing final segment: {e}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except:
                        pass

        # Send complete message
        await ws.send_json({"type": "complete"})
        print(f"[ASR] SENT JSON: {{'type': 'complete'}}")

        try:
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.close()
        except:
            pass

    print(f"[ASR] Connection closed")
    sys.stdout.flush()


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================


def main():
    """Main entry point for running the server."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Whisper Large v3 Turbo ASR WebSocket Server"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("HOST", "0.0.0.0"),
        help="Host to bind to",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8002")),
        help="Port to bind to",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo"),
        help="Whisper model name",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.environ.get(
            "WHISPER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        ),
        choices=["cuda", "cpu", "mps", "auto"],
        help="Device to use for inference",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default=os.environ.get("WHISPER_COMPUTE_TYPE", "float16"),
        choices=["float16", "float32", "int8", "int8_float16", "bfloat16"],
        help="Compute type for inference",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=os.environ.get("WHISPER_BACKEND", "auto"),
        choices=["auto", "faster-whisper", "transformers", "whisper"],
        help="Whisper backend to use",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=os.environ.get("HF_HOME", None),
        help="HuggingFace cache directory (default: ~/.cache/huggingface)",
    )

    args = parser.parse_args()

    # Set environment variables
    os.environ["WHISPER_MODEL"] = args.model
    os.environ["WHISPER_DEVICE"] = args.device
    os.environ["WHISPER_COMPUTE_TYPE"] = args.compute_type
    os.environ["WHISPER_BACKEND"] = args.backend
    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir

    # Print banner
    print("=" * 60)
    print("  Whisper Large v3 Turbo ASR WebSocket Server")
    print("=" * 60)
    print(f"  Model:  {args.model}")
    print(f"  Device: {args.device}")
    print(f"  Compute Type: {args.compute_type}")
    print(f"  Backend: {args.backend}")
    if args.cache_dir:
        print(f"  Cache:  {args.cache_dir}")
    print("=" * 60)
    print()

    # Run server
    uvicorn.run(
        "streaming_whisper:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
