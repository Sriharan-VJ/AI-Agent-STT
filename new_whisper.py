"""
Whisper Large Turbo v3 - WebSocket Speech-to-Text Server

Single file implementation for real-time ASR using OpenAI Whisper Large v3 Turbo model.
Supports streaming audio via WebSocket with buffering and silence detection.

Based on the architecture from app.py (VibeVoice ASR), but uses Whisper instead.

Usage:
    # Configure via .env file (recommended) or environment variables
    # Create .env with:
    # WHISPER_DEVICE=cuda
    # WHISPER_BACKEND=transformers
    # WHISPER_COMPUTE_TYPE=float16
    # WHISPER_MODEL=openai/whisper-large-v3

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
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Iterator

# Load .env file if it exists
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass  # .env is optional

import numpy as np
import torch
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState
from starlette.responses import FileResponse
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

# Try importing WebRTC Audio Processing for noise suppression
try:
    import webrtc_audio_processing as ap
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False
    print("[INFO] webrtc-audio-processing not installed. Install with: pip install webrtc-audio-processing")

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

        is_speech = prob > self.threshold
        self.last_speech_result = is_speech

        # Keep remaining samples for next call
        self.speech_buffer = remaining_buffer

        return is_speech

    def reset(self) -> None:
        """Reset VAD state."""
        self.speech_buffer = np.array([], dtype=np.float32)
        self.last_speech_result = False


# ==============================================================================
# NOISE FILTER (DeepFilterNet)
# ==============================================================================


class NoiseFilterClient:
    """
    WebRTC Audio Processing noise suppression wrapper.

    Uses webrtc-audio-processing for real-time noise suppression.
    Optimized for streaming with frame-by-frame processing.
    """

    # WebRTC requires 10ms frames (160 samples at 16kHz)
    FRAME_SIZE = 160  # 10ms at 16kHz (WebRTC only supports 10ms chunks)
    MIN_AUDIO_DURATION_MS = 1500  # Only process audio >= 1500ms
    MIN_RMS_THRESHOLD = 0.1  # Minimum audio level - only process clear/close-mic audio

    def __init__(self, enable: bool = True, ns_level: int = 2, agc: bool = True):
        """
        Initialize the WebRTC noise filter.

        Args:
            enable: Whether to enable noise filtering
            ns_level: Noise suppression level (0=Low, 1=Moderate, 2=High, 3=Very High)
            agc: Enable automatic gain control
        """
        self.enable = enable and WEBRTC_AVAILABLE
        self.ns_level = ns_level
        self.agc = agc
        self.sample_rate = 16000
        self.processor = None

        if not self.enable:
            print("[NoiseFilter] Disabled")
            return

        if not WEBRTC_AVAILABLE:
            print("[NoiseFilter] webrtc-audio-processing not installed")
            return

        self._init_processor()
        print(f"[NoiseFilter] WebRTC enabled (ns_level={ns_level}, agc={agc})")

    def _init_processor(self):
        """Initialize WebRTC AudioProcessing."""
        try:
            # Create AP instance with noise suppression enabled
            # AP(aec_type=0, enable_ns=False, agc_type=0, enable_vad=False)
            self.processor = ap.AP(
                aec_type=0,
                enable_ns=True,   # Enable noise suppression
                agc_type=1 if self.agc else 0,  # AGC type 1 = fixed, 0 = disabled
                enable_vad=False
            )
            # Set stream format (sample_rate, channels)
            self.processor.set_stream_format(self.sample_rate, 1)
            # Set noise suppression level (0=Low, 1=Moderate, 2=High, 3=Very High)
            self.processor.set_ns_level(self.ns_level)
            if self.agc:
                # Set AGC target level (default: 3 = 18dB)
                self.processor.set_agc_level(3)
        except Exception as e:
            print(f"[NoiseFilter] Failed to initialize WebRTC: {e}")
            self.processor = None
            self.enable = False

    def reset_state(self) -> None:
        """Reset noise filter state by reinitializing the processor."""
        if self.processor:
            print("[NoiseFilter] Resetting state...")
            self._init_processor()

    def filter(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """
        Apply WebRTC noise suppression to audio.

        Args:
            audio: Input audio as float32 numpy array
            sample_rate: Sample rate of the audio

        Returns:
            Enhanced audio as float32 numpy array
        """
        if not self.enable or self.processor is None:
            return audio

        import time

        start_time = time.time()

        try:
            num_samples = len(audio)
            duration_ms = (num_samples / sample_rate) * 1000

            # Calculate input RMS
            input_rms = np.sqrt(np.mean(audio ** 2))

            # Removed bypass conditions - WebRTC processes all audio for consistent filtering
            # This allows proper comparison between raw and cleaned audio

            # Convert float32 to int16 for WebRTC
            audio_int16 = (audio * 32768.0).astype(np.int16)

            # Process through WebRTC (frame by frame)
            enhanced_int16 = self._process_stream(audio_int16)

            # Convert back to float32
            enhanced_audio = enhanced_int16.astype(np.float32) / 32768.0

            # Calculate output RMS
            output_rms = np.sqrt(np.mean(enhanced_audio ** 2))
            rms_change = ((output_rms - input_rms) / input_rms * 100) if input_rms > 0 else 0.0

            processing_time = (time.time() - start_time) * 1000
            print(f"[WebRTC] input_rms: {input_rms:.5f} → output_rms: {output_rms:.5f} ({rms_change:+.1f}%) | latency: {processing_time:.1f}ms")

            return enhanced_audio

        except Exception as e:
            print(f"[WebRTC ERROR] {e}")
            return audio

    def _process_stream(self, audio: np.ndarray) -> np.ndarray:
        """
        Process audio stream through WebRTC frame by frame.

        WebRTC requires 10ms frames (160 samples at 16kHz) as bytes.
        Each sample is 2 bytes (int16), so 10ms = 320 bytes.

        Args:
            audio: Audio samples as int16

        Returns:
            Enhanced audio as int16
        """
        # Ensure audio is 1D
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.int16)

        num_samples = len(audio)

        # WebRTC requires 10ms frames (160 samples at 16kHz)
        FRAME_SAMPLES = 160  # 10ms at 16kHz
        FRAME_BYTES = FRAME_SAMPLES * 2  # 320 bytes for int16

        num_frames = num_samples // FRAME_SAMPLES
        remainder = num_samples % FRAME_SAMPLES

        # Process complete frames
        enhanced_frames = []
        for i in range(num_frames):
            start_idx = i * FRAME_SAMPLES
            end_idx = start_idx + FRAME_SAMPLES
            frame = audio[start_idx:end_idx]

            # Convert to bytes (WebRTC expects bytes/string)
            frame_bytes = frame.tobytes()

            # WebRTC processes the frame and returns bytes
            processed_bytes = self.processor.process_stream(frame_bytes)

            # Convert back to numpy array
            processed = np.frombuffer(processed_bytes, dtype=np.int16)
            enhanced_frames.append(processed)

        # Handle remainder (pass through as-is)
        if remainder > 0:
            enhanced_frames.append(audio[-remainder:])

        return np.concatenate(enhanced_frames)

    def close(self):
        """Cleanup resources."""
        self.processor = None


# Keep the old class name for compatibility
NoiseFilterService = NoiseFilterClient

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

    Model sizes:
    - small: facebook/sam-audio-small (fastest, lower quality)
    - base: facebook/sam-audio-base (balanced)
    - large: facebook/sam-audio-large (slowest, highest quality)
    """

    _global_models = {}  # Store multiple models by size
    _global_processors = {}
    _lock = threading.Lock()

    # Model mapping
    MODEL_IDS = {
        "small": "facebook/sam-audio-small",
        "base": "facebook/sam-audio-base",
        "large": "facebook/sam-audio-large",
    }

    def __init__(self, device: str = "cuda", enable: bool = True, model_size: str = "large"):
        self.enable = enable
        self.device = device
        self.model_size = model_size
        self.model = None
        self.processor = None

        if model_size not in self.MODEL_IDS:
            print(f"[SAM-Audio] Unknown model size '{model_size}', using 'large'")
            model_size = "large"

        if not self.enable:
            return

        try:
            with self._lock:
                if model_size not in SAMAudioService._global_models:
                    print(f"[SAM-Audio] Loading {model_size} model...")

                    from sam_audio.model import SAMAudio
                    from sam_audio.processor import SAMAudioProcessor
                    from sam_audio.model.config import SAMAudioConfig

                    model_id = self.MODEL_IDS[model_size]

                    # Load processor
                    processor = SAMAudioProcessor.from_pretrained(model_id)

                    # Manually load config and disable rankers (not needed for our use case)
                    from huggingface_hub import hf_hub_download
                    import json
                    import os

                    config_path = hf_hub_download(
                        repo_id=model_id,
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
                    print(f"[SAM-Audio] Loading {model_size} model on device: {model_device}")

                    # Load the checkpoint weights
                    checkpoint_path = hf_hub_download(
                        repo_id=model_id,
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

                    SAMAudioService._global_models[model_size] = model
                    SAMAudioService._global_processors[model_size] = processor
                    print(f"[SAM-Audio] {model_size} model loaded on {model_device} (rankers disabled)")

            self.model = SAMAudioService._global_models[model_size]
            self.processor = SAMAudioService._global_processors[model_size]

        except Exception as e:
            print(f"[SAM-Audio ERROR] Failed to load model: {e}")
            import traceback
            traceback.print_exc()
            self.enable = False

    @torch.no_grad()
    def filter_speech(self, audio: np.ndarray, sample_rate: int, description: str = "speech") -> np.ndarray:
        """
        Separate speech from background audio using SAM-Audio.

        Args:
            audio: Input audio array
            sample_rate: Sample rate of the audio
            description: Text description to guide separation (e.g., "speech", "person speaking", "dog barking")

        Returns the separated speech (target audio).
        """
        if not self.enable:
            return audio

        if self.model is None or self.processor is None:
            return audio

        try:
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

            # Use the processor to create the batch
            batch = self.processor(
                descriptions=[description],  # Use the provided description
                audios=[audio_tensor],  # Pass as tensor list
            )

            # Get the actual device the model is on
            model_device = next(self.model.parameters()).device

            # Move batch to the same device as model
            batch = batch.to(model_device)

            # Run separation
            result = self.model.separate(
                batch=batch,
                reranking_candidates=1,
            )

            # FIX: Always use target for speech separation
            # In SAM-Audio: target = the requested class (speech), residual = everything else (noise)
            # We should NEVER use residual for speech extraction
            target = result.target[0]
            separated = target

            # Log energy for debugging (but don't use it for selection)
            target_energy = torch.mean(target ** 2).item()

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

            # CRITICAL FIX: Normalize output to a reasonable level
            # SAM-Audio outputs audio at different scales - normalize to target RMS
            # Use a fixed target RMS instead of matching input to avoid over-scaling
            input_rms = np.sqrt(np.mean(audio ** 2))
            output_rms = np.sqrt(np.mean(filtered ** 2))

            # Target RMS for speech (approximately -25dB FS)
            target_rms = 0.05

            # Only scale if output is significantly too quiet or too loud
            if output_rms > 1e-6:
                # Use target RMS as reference, but respect input level if it's reasonable
                if input_rms > 0.01 and input_rms < 0.1:
                    # Input level is reasonable, match it
                    scale_factor = min(input_rms / output_rms, 3.0)  # Cap at 3x boost, 0.33x reduction
                else:
                    # Input level is weird, use target RMS
                    scale_factor = min(target_rms / output_rms, 3.0)

                filtered = filtered * scale_factor

            # Calculate final RMS for logging
            final_rms = np.sqrt(np.mean(filtered ** 2))
            rms_change = ((final_rms - input_rms) / input_rms * 100) if input_rms > 0 else 0
            print(f"[SAM-Audio] input_rms: {input_rms:.5f} → output_rms: {final_rms:.5f} ({rms_change:+.1f}%) | energy: {target_energy:.6f}")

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
    - Two-stage silence detection for interim/final results
    """

    SILENCE_THRESHOLD = 0.08  # Default - can be overridden via silence_threshold parameter
    SILENCE_DURATION_MS = 400
    MIN_BUFFER_MS = 800

    def __init__(
        self,
        sample_rate: int = 16000,
        buffer_duration_ms: int = 1500,
        enable_silence_flush: bool = True,
        vad: Optional[Callable[[np.ndarray], bool]] = None,
        min_speech_duration_ms: int = 300,
        silence_threshold: float = 0.08,  # Configurable from HTML
        final_silence_threshold_ms: int = 2000,  # Time to wait before marking as "final"
    ):
        self.sample_rate = sample_rate
        self.buffer_size_samples = int(sample_rate * buffer_duration_ms / 1000)
        self.min_buffer_samples = int(sample_rate * self.MIN_BUFFER_MS / 1000)
        self.enable_silence_flush = enable_silence_flush
        self.silence_threshold = silence_threshold
        self.final_silence_threshold_ms = final_silence_threshold_ms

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

        # Track last speech time for two-stage silence detection
        self.last_speech_time = None
        self.last_flush_time = None
        self.segment_start_time = None

    def _is_silence(self, audio: np.ndarray) -> bool:
        """Detect silence using RMS energy."""
        rms = np.sqrt(np.mean(audio**2))
        return rms < self.silence_threshold

    def add_frame(self, frame: np.ndarray) -> Optional[tuple]:
        """
        Add an audio frame to the buffer.
        Returns tuple (audio, is_final) when ready for processing, or None.
        - audio: numpy array of audio to process
        - is_final: True if this should be marked as "final" (user done speaking)
        """
        with self.lock:
            self.buffer = np.concatenate([self.buffer, frame])

            # Check VAD if enabled
            current_time = time.time()
            if self.vad is not None:
                is_speech = self.vad(frame)
                if is_speech:
                    self.speech_detected = True
                    self.speech_samples += len(frame)
                    # Mark when we first detected speech in this segment
                    if self.segment_start_time is None:
                        self.segment_start_time = current_time
                    # Track when speech was last heard (for debugging/logging)
                    self.last_speech_time = current_time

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
                            
                            # Check if this should be marked as "final"
                            # Calculate: time since segment start
                            # If (current_time - segment_start_time) >= final_silence_threshold, mark as final
                            is_final = False
                            if self.segment_start_time is not None:
                                segment_duration_ms = (current_time - self.segment_start_time) * 1000
                                silence_duration_ms = self.silence_frames / self.sample_rate * 1000
                                # Add the accumulated silence frames
                                total_time_with_silence = segment_duration_ms + silence_duration_ms
                                if total_time_with_silence >= self.final_silence_threshold_ms:
                                    is_final = True
                            
                            self.last_flush_time = current_time
                            self.buffer = np.array([], dtype=np.float32)
                            self.silence_buffer = np.array([], dtype=np.float32)
                            self.silence_frames = 0
                            self.speech_detected = False
                            self.speech_samples = 0
                            # Only reset segment_start_time if this was a final flush
                            if is_final:
                                self.segment_start_time = None
                                self.last_speech_time = None
                            return (audio_to_process, is_final)
                else:
                    # Not silence - reset silence tracking
                    self.silence_buffer = np.array([], dtype=np.float32)
                    self.silence_frames = 0
                    # Don't reset last_speech_time here - we want to know when speech ended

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
                self.last_flush_time = time.time()
                self.buffer = np.array([], dtype=np.float32)
                self.silence_buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                self.speech_detected = False
                self.speech_samples = 0
                # Don't reset segment_start_time - keep tracking for final silence detection
                return (audio_to_process, False)  # Buffer full is not final

            return None

    def flush(self) -> Optional[tuple]:
        """Flush any remaining audio in the buffer. Returns (audio, is_final) or None."""
        with self.lock:
            if len(self.buffer) > 0:
                # Check if we have speech if VAD is enabled
                if self.vad and not self.speech_detected:
                    return None

                audio_to_process = self.buffer.copy()
                is_final = True  # Always mark flushed audio as final
                self.buffer = np.array([], dtype=np.float32)
                self.silence_buffer = np.array([], dtype=np.float32)
                self.silence_frames = 0
                self.speech_detected = False
                self.speech_samples = 0
                self.segment_start_time = None
                return (audio_to_process, is_final)
            return None

    def reset(self) -> None:
        """Clear the buffer."""
        with self.lock:
            self.buffer = np.array([], dtype=np.float32)
            self.silence_buffer = np.array([], dtype=np.float32)
            self.silence_frames = 0
            self.speech_detected = False
            self.speech_samples = 0
            self.last_speech_time = None
            self.last_flush_time = None
            self.segment_start_time = None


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

        # ═══════════════════════════════════════════════════════════════
        # Whisper ASR - Model Loaded
        # ═══════════════════════════════════════════════════════════════
        print()
        print("╔══════════════════════════════════════════════════════════════╗")
        print("║           Whisper ASR - Model Loaded Successfully            ║")
        print("╠══════════════════════════════════════════════════════════════╣")
        print(f"║  Model:        {self.model_name:<50} ║")
        print(f"║  Backend:      {self._selected_backend:<50} ║")
        print(f"║  Device:       {self.device:<50} ║")
        print(f"║  Compute:      {self.compute_type:<50} ║")
        print("╚══════════════════════════════════════════════════════════════╝")
        print()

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
        audio_path: str = None,
        audio: np.ndarray = None,
        language: str = "auto",
        temperature: float = 0.0,
        initial_prompt: Optional[str] = None,
        vad_filter: bool = False,
    ) -> Dict[str, Any]:
        """
        Transcribe audio using Whisper.

        Args:
            audio_path: Path to audio file (16kHz, mono, WAV) - use this OR audio
            audio: Audio as numpy float32 array (16kHz, mono) - FASTER, no disk I/O
            language: Language code or "auto" for auto-detection
            temperature: Sampling temperature (0.0 = greedy, higher = more diverse)
            initial_prompt: Optional text to guide transcription
            vad_filter: Apply VAD filter (faster-whisper only)

        Returns:
            Dictionary with transcription results
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call load() first.")

        # Prefer numpy array over file path (faster, no disk I/O)
        if audio is not None:
            return self._transcribe_array(
                audio, language, temperature, initial_prompt, vad_filter
            )
        elif audio_path is not None:
            return self._transcribe_path(
                audio_path, language, temperature, initial_prompt, vad_filter
            )
        else:
            raise ValueError("Must provide either audio_path or audio")

    def _transcribe_path(
        self,
        audio_path: str,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
        vad_filter: bool,
    ) -> Dict[str, Any]:
        """Transcribe from file path."""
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

    def _transcribe_array(
        self,
        audio: np.ndarray,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
        vad_filter: bool,
    ) -> Dict[str, Any]:
        """Transcribe from numpy array directly (NO DISK I/O - much faster!)."""
        try:
            if self._selected_backend == "faster-whisper":
                return self._transcribe_faster_whisper_array(
                    audio, language, temperature, initial_prompt, vad_filter
                )
            elif self._selected_backend == "transformers":
                return self._transcribe_transformers_array(
                    audio, language, temperature, initial_prompt
                )
            else:
                return self._transcribe_openai_whisper_array(
                    audio, language, temperature, initial_prompt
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
            beam_size=1,
            temperature=temperatures,
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
            word_timestamps=False,
            # Hallucination suppression parameters (STRICTER)
            compression_ratio_threshold=2.2,  # Filter out repetitive/gibberish text (was 2.4)
            no_speech_threshold=0.98,  # Much stricter - filter more silence (was 0.7)
            condition_on_previous_text=False,
            log_prob_threshold=-0.5  # Disable to reduce error propagation
        )

        # Filter out background noise based on language probability
        # Background noise typically: 0.2-0.4, Real speech: 0.8-0.99
        
        if info.language_probability < 0.85:
            return {
                "type": "segment",
                "text": "",
                "segments": [],
                "language": info.language,
                "language_probability": info.language_probability,
            }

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

    def _transcribe_faster_whisper_array(
        self,
        audio: np.ndarray,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
        vad_filter: bool,
    ) -> Dict[str, Any]:
        """Transcribe using faster-whisper with numpy array (NO DISK I/O)."""
        # Language handling
        lang = None if language == "auto" else language

        # Temperature handling - FIX: Use single temperature for stability
        temperatures = [temperature] if temperature >= 0 else [0.0, 0.2, 0.4]

        # faster-whisper accepts numpy arrays directly!
        # Audio should be float32, 16kHz, mono
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Transcribe with hallucination suppression
        segments, info = self.model.transcribe(
            audio,  # Pass numpy array directly!
            language=lang,
            beam_size=1,
            temperature=temperatures,
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
            word_timestamps=False,
            # Hallucination suppression parameters (STRICTER)
            compression_ratio_threshold=2.2,  # Filter out repetitive/gibberish text (was 2.4)
            no_speech_threshold=0.98,  # Much stricter - filter more silence (was 0.7)
            condition_on_previous_text=False,
            log_prob_threshold=-0.5,  # Disable to reduce error propagation
        )

        # Filter out background noise based on language probability
        # Background noise typically: 0.2-0.4, Real speech: 0.8-0.99
        if info.language_probability < 0.85:
            return {
                "type": "segment",
                "text": "",
                "segments": [],
                "language": info.language,
                "language_probability": info.language_probability,
            }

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

    def _transcribe_transformers_array(
        self,
        audio: np.ndarray,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
    ) -> Dict[str, Any]:
        """Transcribe using transformers pipeline with numpy array (NO DISK I/O)."""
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

        # Transformers pipeline accepts numpy arrays directly!
        # Audio should be float32, 16kHz, mono
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Reshape if needed (transformers expects (samples,) for mono)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Transcribe with hallucination suppression
        result = self.pipeline(
            audio,  # Pass numpy array directly!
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
            "language": lang if lang else "auto",
        }

    def _transcribe_openai_whisper_array(
        self,
        audio: np.ndarray,
        language: str,
        temperature: float,
        initial_prompt: Optional[str],
    ) -> Dict[str, Any]:
        """Transcribe using OpenAI Whisper with numpy array (NO DISK I/O)."""
        # Language handling
        lang = None if language == "auto" else language

        # OpenAI Whisper accepts numpy arrays directly!
        # Audio should be float32, 16kHz, mono
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Reshape if needed (whisper expects (samples,) for mono)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Transcribe with hallucination suppression
        result = self.model.transcribe(
            audio,  # Pass numpy array directly!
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


def filter_hallucinations(text: str) -> str:
    """
    Filter out common hallucination patterns from Whisper transcription.

    Detects and removes:
    - "..." (common background noise hallucination)
    - Repetitive text (e.g., "the the the", "hello hello hello hello")
    - Excessive repeated characters (e.g., "aaaaaah", "nooooooo")
    - Common gibberish patterns
    - Very short tokens that are likely noise

    Returns empty string if hallucination is detected.
    """
    import re

    if not text or len(text) < 2:
        return ""

    text_stripped = text.strip()

    # Check 0: "..." is a common background noise hallucination
    if text_stripped == "..." or text_stripped == ".." or re.match(r'^\.+$', text_stripped):
        return ""

    # Convert to lowercase for pattern matching
    text_lower = text_stripped.lower()

    # Check 1: Excessive repeated characters (3+ same chars in a row)
    if re.search(r'(.)\1{3,}', text_stripped):
        return ""  # "aaaaah", "nooooo", etc.

    # Check 2: Same word repeated 3+ times
    words = text_lower.split()
    if len(words) >= 3:
        # Check if first 3 words are the same
        if words[0] == words[1] == words[2]:
            return ""  # "hello hello hello"

    # Check 3: Same word appears 4+ times in the text
    from collections import Counter
    word_counts = Counter(words)
    if word_counts:
        most_common_word, count = word_counts.most_common(1)[0]
        if count >= 4 and len(most_common_word) > 1:
            # If a non-trivial word appears 4+ times, likely hallucination
            return ""

    # Check 4: Very short text with single character (likely noise)
    if len(text_stripped) == 1 and text_stripped.isalpha():
        return ""  # "a", "i", etc.

    # Check 5: Text with mostly repeated patterns
    # If the text has too few unique characters relative to length
    if len(text_stripped) >= 10:
        unique_chars = set(text_lower)
        unique_ratio = len(unique_chars) / len(text_stripped)
        if unique_ratio < 0.2:  # Less than 20% unique chars
            return ""  # "lalalalalala", "hahahahaha"

    # Check 6: Common gibberish/nonsense patterns
    gibberish_patterns = [
        r'^[hj]+$',  # Just "h" or "j" repeated
        r'^[hm]{2,}$',  # "hmmmm", "hmmmhmm"
        r'^[ah]+$',  # Just "a" and "h"
        r'^[ou]+$',  # Just "o" and "u"
        r'^(mm|mmmm|mmm)+$',  # Just mumbling
    ]
    for pattern in gibberish_patterns:
        if re.match(pattern, text_lower):
            return ""

    return text_stripped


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

    # ═══════════════════════════════════════════════════════════════
    # Whisper ASR - Starting
    # ═══════════════════════════════════════════════════════════════
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║              Whisper ASR Service - Starting                  ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Model:        {model_path:<50} ║")
    print(f"║  Device:       {device:<50} ║")
    print(f"║  Compute:      {compute_type:<50} ║")
    print(f"║  Backend:      {backend:<50} ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print("[startup] Loading model...")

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

    # Server info
    host = os.environ.get("HOST", "0.0.0.0")
    port = os.environ.get("PORT", "8004")
    ws_url = f"ws://localhost:{port}/stream/asr"

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║            Whisper ASR Service - Ready!                       ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  WebSocket:    {ws_url:<49} ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()

    # SAM-Audio pre-loading disabled - will be loaded on-demand if enabled
    print("[startup] SAM-Audio pre-load disabled (load on-demand only)")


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
# AUDIO DEBUG ENDPOINTS
# ==============================================================================

# Directory for storing debug audio files
DEBUG_AUDIO_DIR = Path("debug_audio")
DEBUG_AUDIO_DIR.mkdir(exist_ok=True)


def save_debug_audio(audio: np.ndarray, sample_rate: int, label: str, session_id: str) -> Optional[str]:
    """
    Save audio as WAV file for debugging and return the download URL.

    Args:
        audio: Audio data as numpy array (float32)
        sample_rate: Sample rate in Hz
        label: Label for the audio (e.g., "original", "cleaned", "segment_1")
        session_id: Unique session identifier

    Returns:
        Download URL for the saved audio file, or None if saving failed
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{session_id}_{label}_{timestamp}.wav"
        filepath = DEBUG_AUDIO_DIR / filename

        # Convert float32 [-1, 1] to int16 for WAV
        audio_int16 = (audio * 32767).astype(np.int16)
        sf.write(str(filepath), audio_int16, sample_rate)

        # Return download URL
        return f"/debug-audio/{filename}"
    except Exception as e:
        print(f"[DEBUG AUDIO] Failed to save audio: {e}")
        return None


@app.get("/debug-audio/{filename}")
async def get_debug_audio(filename: str):
    """Download a debug audio file."""
    filepath = DEBUG_AUDIO_DIR / filename
    if filepath.exists():
        return FileResponse(filepath, media_type="audio/wav", filename=filename)
    return {"error": "File not found"}


@app.get("/debug-audio")
async def list_debug_audio():
    """List all debug audio files."""
    files = []
    for filepath in DEBUG_AUDIO_DIR.glob("*.wav"):
        files.append({
            "filename": filepath.name,
            "url": f"/debug-audio/{filepath.name}",
            "size": filepath.stat().st_size,
            "created": datetime.fromtimestamp(filepath.stat().st_ctime).isoformat()
        })
    return {"files": files}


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
        - final_silence_threshold_ms: Time in ms to wait before marking as "final" (default: 2000)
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
    buffer_duration_ms = 4000  # FIXED: 4000ms (not from query params)
    enable_silence_flush = (
        ws.query_params.get("silence_flush", "true").lower() == "true"
    )
    vad_enabled = False  # TEMPORARY: Disabled for testing (forcefully, no query param)
    # VAD disabled - vad_threshold not used
    noise_filter_enabled = False  # TEMPORARY: Disabled for testing (was: True)
    # RMS threshold parameters (configurable from HTML)
    min_rms_threshold = float(ws.query_params.get("min_rms_threshold", 0.07))
    silence_threshold = float(ws.query_params.get("silence_threshold", 0.08))
    final_silence_threshold_ms = int(ws.query_params.get("final_silence_threshold_ms", 2000))

    # Confidence prompt - tells Whisper to only transcribe when confident
    confidence_prompt = "Only transcribe if you are confident about the audio. If uncertain or if the audio is unclear, return empty text instead of guessing."
    user_initial_prompt = ws.query_params.get("initial_prompt", None)

    # Combine user prompt with confidence prompt
    if user_initial_prompt:
        initial_prompt = f"{confidence_prompt} {user_initial_prompt}"
    else:
        initial_prompt = confidence_prompt
    debug_mode = ws.query_params.get("debug", "false").lower() == "true"
    sam_audio_enabled = (
        ws.query_params.get("sam_audio", "false").lower() == "true"
    )
    sam_audio_description = ws.query_params.get("sam_audio_description", "speech").strip()
    sam_audio_model = ws.query_params.get("sam_audio_model", "large").strip()

    print(f"[ASR] Session params:")
    print(f"  - language: {language}")
    print(f"  - temperature: {temperature}")
    print(f"  - buffer_duration_ms: {buffer_duration_ms}")
    print(f"  - silence_flush: {enable_silence_flush}")
    print(f"  - vad_enabled: {vad_enabled} (forcefully disabled)")
    print(f"  - noise_filter_enabled: {noise_filter_enabled} (TEMPORARY DISABLED)")
    print(f"  - min_rms_threshold: {min_rms_threshold} (skip transcribing below this)")
    print(f"  - silence_threshold: {silence_threshold} (VAD silence detection)")
    print(f"  - final_silence_threshold_ms: {final_silence_threshold_ms} (two-stage silence detection)")
    print(f"  - confidence_prompt: {initial_prompt[:100]}...")
    print(f"  - sam_audio_enabled: {sam_audio_enabled}, description: '{sam_audio_description}', model: '{sam_audio_model}'")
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
                print(f"[VAD] Using Silero VAD (threshold={vad_threshold})")
            except Exception as e:
                print(f"[VAD] Failed to load Silero VAD: {e}")
                # Fall back to simple VAD
                vad = SimpleVAD(
                    sample_rate=SAMPLE_RATE,
                    threshold=vad_threshold,
                )
                print(f"[VAD] Using Simple energy-based VAD (threshold={vad_threshold})")
        else:
            # Use simple VAD
            vad = SimpleVAD(
                sample_rate=SAMPLE_RATE,
                threshold=vad_threshold,
            )
            print(f"[VAD] Using Simple energy-based VAD (threshold={vad_threshold})")
    else:
        print(f"[VAD] Disabled")

    # Noise filter initialization (TEMPORARY DISABLED)
    noise_filter = None
    if noise_filter_enabled:
        print(f"[WebRTC] Initializing noise cancellation...")
        noise_filter = NoiseFilterService(enable=True)
        # Reset state for fresh session (per-connection state)
        noise_filter.reset_state()
        if WEBRTC_AVAILABLE and noise_filter.enable:
            print(f"[WebRTC] Enabled (noise suppression)")
        else:
            print("[WARNING] WebRTC noise filter requested but not available!")
            print("[WARNING] Install with: pip install webrtc-audio-processing")
    else:
        print("[WebRTC] Noise filter DISABLED (temporary for testing)")

    # Initialize SAM-Audio if enabled
    sam_audio = None
    if sam_audio_enabled:
        # Create SAM-Audio service with requested model size
        # This will use the global model cache if already loaded, or load it on-demand
        try:
            sam_audio = SAMAudioService(
                device=device_for_filter,
                enable=True,
                model_size=sam_audio_model
            )
            if sam_audio.model is not None:
                print(f"[SAM-Audio] Enabled (model: '{sam_audio_model}')")
            else:
                print(f"[SAM-Audio] Failed to load model '{sam_audio_model}'")
                sam_audio = None
        except Exception as e:
            print(f"[SAM-Audio] Initialization error: {e}")
            sam_audio = None
    else:
        print("[SAM-Audio] Disabled")
    if sam_audio_enabled:
        # Create SAM-Audio service with requested model size
        # This will use the global model cache if already loaded, or load it on-demand
        try:
            sam_audio = SAMAudioService(
                device=device_for_filter,
                enable=True,
                model_size=sam_audio_model
            )
            if sam_audio.model is not None:
                print(f"[ASR] SAM-Audio enabled with model: '{sam_audio_model}'")
            else:
                print(f"[ASR] SAM-Audio failed to load model '{sam_audio_model}'")
                sam_audio = None
        except Exception as e:
            print(f"[ASR] SAM-Audio initialization error: {e}")
            sam_audio = None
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
        silence_threshold=silence_threshold,  # Configurable from HTML
        final_silence_threshold_ms=final_silence_threshold_ms,  # Two-stage silence detection
    )

    # Raw audio buffer
    audio_buffer = bytearray()

    # Session audio accumulators (for complete session recording)
    session_raw_audio = []  # Accumulate all raw audio frames
    session_cleaned_audio = []  # Accumulate all cleaned audio frames

    segment_count = 0
    # Generate unique session ID for this connection (for debug audio files)
    session_id = str(uuid.uuid4())[:8]
    print(f"[ASR] Session ID: {session_id}")
    
    # Track continuous silence for final is_final detection
    last_segment_time = None
    final_silence_deadline = None
    
    # Track consecutive skipped segments due to low RMS
    skip_start_time = None
    SKIP_TIMEOUT_MS = 2000  # Send is_final after 2000ms of consecutive skips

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

                        # Accumulate raw audio frame for complete session recording
                        session_raw_audio.append(frame_float32)

                        # Add to streaming buffer
                        result = streaming_buffer.add_frame(frame_float32)

                        if result is not None:
                            buffered_audio, is_final = result
                            segment_count += 1
                            duration = len(buffered_audio) / SAMPLE_RATE
                            segment_start_time = time.time()

                            # Skip short segments ONLY when VAD is disabled
                            # When VAD is enabled, trust it to capture valid speech (allow shorter utterances like "yes", "no")
                            min_duration = 0.3 if vad_enabled else 0.6
                            if duration < min_duration:
                                print(f"[SEGMENT #{segment_count}] skipped (too short: {duration:.2f}s < {min_duration}s)")
                                continue

                            audio_to_transcribe = buffered_audio

                            # Check RMS before transcription - skip very quiet segments (likely background noise)
                            rms = np.sqrt(np.mean(audio_to_transcribe ** 2))
                            if rms < min_rms_threshold:
                                current_time = time.time()
                                
                                # Track consecutive skips
                                if skip_start_time is None:
                                    skip_start_time = current_time
                                    print(f"[SEGMENT #{segment_count}] skipped (too quiet: RMS={rms:.5f} < {min_rms_threshold}) - tracking consecutive skips")
                                else:
                                    skip_duration_ms = (current_time - skip_start_time) * 1000
                                    print(f"[SEGMENT #{segment_count}] skipped (too quiet: RMS={rms:.5f} < {min_rms_threshold}) - consecutive skips for {skip_duration_ms:.0f}ms")
                                    
                                    # If we've been skipping for 2000ms, send is_final trigger to client
                                    if skip_duration_ms >= SKIP_TIMEOUT_MS:
                                        await ws.send_json({
                                            "type": "segment_complete",
                                            "text": "",
                                            "segment": segment_count,
                                            "language": None,
                                            "latency_ms": 0,
                                            "is_final": True,
                                        })
                                        print(f"[SEGMENT #{segment_count}] sent is_final=True trigger ({skip_duration_ms:.0f}ms of consecutive RMS skips)")
                                        skip_start_time = None  # Reset after sending trigger
                                
                                # If this was a final segment from buffer, also send trigger
                                if is_final:
                                    await ws.send_json({
                                        "type": "segment_complete",
                                        "text": "",
                                        "segment": segment_count,
                                        "language": None,
                                        "latency_ms": 0,
                                        "is_final": True,
                                    })
                                    print(f"[SEGMENT #{segment_count}] sent is_final=True trigger (segment was final)")
                                continue

                            # Reset skip tracking on successful segment
                            skip_start_time = None
                            
                            # ====================================================================
                            # AUDIO PROCESSING PIPELINE
                            # ====================================================================
                            pipeline_start = time.time()

                            # 1. Noise Suppression (WebRTC)
                            dfn_time = 0
                            if noise_filter is not None:
                                dfn_start = time.time()
                                audio_to_transcribe = noise_filter.filter(audio_to_transcribe, SAMPLE_RATE)
                                dfn_time = time.time() - dfn_start
                            else:
                                dfn_time = 0

                            # 2. SAM-Audio (Speech Source Separation)
                            sam_time = 0
                            if sam_audio is not None:
                                sam_start = time.time()
                                audio_to_transcribe = sam_audio.filter_speech(
                                    audio_to_transcribe, SAMPLE_RATE, sam_audio_description
                                )
                                sam_time = time.time() - sam_start

                            pipeline_time = time.time() - pipeline_start

                            # Accumulate cleaned audio for complete session recording
                            # Pad/cleaned audio to match the length of raw segment
                            session_cleaned_audio.append(audio_to_transcribe)

                            if is_silent(audio_to_transcribe):
                                print(f"[SEGMENT #{segment_count}] skipped (silent) after pipeline")
                                continue

                            # FIX: Always pass temperature (0.0 for greedy decoding, None causes issues)
                            temp_for_whisper = temperature

                            # Whisper Transcription
                            whisper_start = time.time()
                            result = service.transcribe(
                                audio=audio_to_transcribe,  # Pass numpy array directly - NO DISK I/O!
                                language=language,
                                temperature=temp_for_whisper,
                                initial_prompt=initial_prompt,
                            )
                            whisper_time = time.time() - whisper_start

                            raw_text = result.get("text", "").strip()

                            if not raw_text:
                                total_latency = time.time() - segment_start_time
                                print(f"[SEGMENT #{segment_count}] empty transcription")
                                continue

                            # Apply non-speech label filtering (unless in debug mode)
                            if debug_mode:
                                filtered_text = raw_text
                                print(f"[SEGMENT #{segment_count}] DEBUG: raw=\"{raw_text}\"")
                            else:
                                filtered_text = filter_hallucinations(filter_non_speech_labels(raw_text))

                            # Only send if we have meaningful text (or in debug mode)
                            if filtered_text or debug_mode:
                                total_latency = time.time() - segment_start_time
                                overhead = max(0, total_latency - duration - pipeline_time - whisper_time)

                                # Clean, structured output
                                print(f"[SEGMENT #{segment_count}] text: \"{filtered_text}\"")
                                print(f"[LATENCY] total: {total_latency*1000:.1f}ms | audio: {duration*1000:.1f}ms | pipeline: {pipeline_time*1000:.1f}ms | whisper: {whisper_time*1000:.1f}ms | overhead: {overhead*1000:.1f}ms")

                                await ws.send_json({
                                    "type": "segment_complete",
                                    "text": filtered_text,
                                    "segment": segment_count,
                                    "language": result.get("language"),
                                    "latency_ms": round(total_latency * 1000, 1),
                                    "is_final": is_final,
                                })
                                
                                # Track segment timing for final silence detection
                                if not is_final:
                                    last_segment_time = time.time()
                                    final_silence_deadline = last_segment_time + (final_silence_threshold_ms / 1000.0)
                                else:
                                    last_segment_time = None
                                    final_silence_deadline = None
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

            # Accumulate remaining raw audio
            session_raw_audio.append(frame_float32)
            streaming_buffer.add_frame(frame_float32)

        # Flush buffer
        flush_result = streaming_buffer.flush()

        if flush_result is not None:
            final_audio, is_final = flush_result
            if len(final_audio) > 0:
                try:
                    duration = len(final_audio) / SAMPLE_RATE
                    print(f"[FINAL SEGMENT] {duration:.2f}s")
    
                    # Skip if segment is too short (conditional on VAD)
                    min_duration = 0.3 if vad else 0.6
                    if duration < min_duration:
                        print(f"[FINAL SEGMENT] skipped (too short: {duration:.2f}s < {min_duration}s)")
                    # Check if segment is silent
                    elif is_silent(final_audio):
                        print("[FINAL SEGMENT] skipped (silent)")
                    else:
                        # Apply noise filtering if enabled
                        audio_to_transcribe = final_audio
    
                        # 1. Noise Suppression (WebRTC)
                        if noise_filter is not None:
                            audio_to_transcribe = noise_filter.filter(audio_to_transcribe, SAMPLE_RATE)
    
                        # 2. SAM-Audio (Speech Source Separation)
                        if sam_audio is not None:
                            audio_to_transcribe = sam_audio.filter_speech(
                                audio_to_transcribe, SAMPLE_RATE, sam_audio_description
                            )
    
                        # Accumulate cleaned final segment
                        session_cleaned_audio.append(audio_to_transcribe)
    
                        result = service.transcribe(
                            audio=audio_to_transcribe,  # Pass numpy array directly - NO DISK I/O!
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
                                    "is_final": True,
                                }
                            )
                            print(f'[FINAL SEGMENT] text: "{filtered_text}"')
    
                except Exception as e:
                    print(f"[ASR] Error processing final segment: {e}")

        # ====================================================================
        # SAVE COMPLETE SESSION AUDIO
        # ====================================================================
        raw_audio_url = None
        cleaned_audio_url = None

        # Concatenate and save complete raw audio
        if session_raw_audio:
            complete_raw = np.concatenate(session_raw_audio)
            raw_duration = len(complete_raw) / SAMPLE_RATE
            raw_audio_url = save_debug_audio(
                complete_raw,
                SAMPLE_RATE,
                "raw_audio_complete_session",
                session_id
            )
            if raw_audio_url:
                print(f"[DEBUG AUDIO] Saved complete raw audio: {raw_audio_url} ({raw_duration:.2f}s)")

        # Concatenate and save complete cleaned audio
        if session_cleaned_audio:
            complete_cleaned = np.concatenate(session_cleaned_audio)
            cleaned_duration = len(complete_cleaned) / SAMPLE_RATE
            cleaned_audio_url = save_debug_audio(
                complete_cleaned,
                SAMPLE_RATE,
                "cleaned_audio_complete_session",
                session_id
            )
            if cleaned_audio_url:
                print(f"[DEBUG AUDIO] Saved complete cleaned audio: {cleaned_audio_url} ({cleaned_duration:.2f}s)")

        # Send complete message with audio URLs
        await ws.send_json({
            "type": "complete",
            "raw_audio_url": raw_audio_url,
            "cleaned_audio_url": cleaned_audio_url,
        })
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
        default=int(os.environ.get("PORT", "8004")),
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
        "new_whisper:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
