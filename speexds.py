#!/usr/bin/env python3
"""
SpeexDSP WebSocket Service
A standalone service for audio noise suppression using SpeexDSP.

Run this separately from the main ASR service.
"""

import asyncio
import io
import json
import logging
import time
import numpy as np
from pathlib import Path
from typing import Optional

import websockets

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s [%(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Try importing SpeexDSP
try:
    import speexdsp
    SPEEXDSP_AVAILABLE = True
    logger.info("SpeexDSP imported successfully")
except ImportError as e:
    SPEEXDSP_AVAILABLE = False
    logger.error(f"SpeexDSP not available: {e}")
    logger.error("Install with: pip install speexdsp")
    raise


class SpeexDSPService:
    """SpeexDSP noise suppression service."""

    # SpeexDSP requires specific frame sizes based on sample rate
    FRAME_SIZE_MS = 20  # 20ms frames

    def __init__(self, sample_rate: int = 16000, noise_suppression_db: int = -25):
        """
        Initialize SpeexDSP processor.

        Args:
            sample_rate: Audio sample rate (8000, 16000, 32000, 48000)
            noise_suppression_db: Noise suppression level in dB (-30 to 0)
        """
        if not SPEEXDSP_AVAILABLE:
            raise RuntimeError("SpeexDSP is not installed")

        self.sample_rate = sample_rate
        self.noise_suppression_db = noise_suppression_db
        self.frame_size = self._calculate_frame_size()
        self.processor = None
        self._init_processor()

    def _calculate_frame_size(self) -> int:
        """Calculate frame size based on sample rate."""
        # SpeexDSP frame size = sample_rate * frame_size_ms / 1000
        return int(self.sample_rate * self.FRAME_SIZE_MS / 1000)

    def _init_processor(self):
        """Initialize SpeexDSP processor."""
        try:
            logger.info(f"Initializing SpeexDSP processor (sr={self.sample_rate}, frame_size={self.frame_size})")
            self.processor = speexdsp.SpeexPreprocess(self.frame_size, self.sample_rate)
            self.processor.set_noise_suppression(self.noise_suppression_db)
            logger.info("SpeexDSP processor initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize SpeexDSP: {e}")
            self.processor = None
            raise

    def process_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000
    ) -> tuple[bytes, float, float]:
        """
        Process audio bytes through SpeexDSP noise suppression.

        Args:
            audio_bytes: Raw audio data (PCM16, mono)
            sample_rate: Sample rate of the audio

        Returns:
            Tuple of (enhanced_audio_bytes, processing_time_ms, rms_change_percent)
        """
        if self.processor is None:
            return audio_bytes, 0.0, 0.0

        start_time = time.time()

        try:
            # Convert bytes to numpy array (PCM16 -> float32)
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)

            num_samples = len(audio_int16)
            duration_ms = (num_samples / sample_rate) * 1000

            # Calculate input RMS
            input_rms = np.sqrt(np.mean(audio_int16.astype(np.float32) ** 2))

            # Only process if audio >= 1500ms and has meaningful content
            MIN_AUDIO_DURATION_MS = 1500
            MIN_RMS_THRESHOLD = 100.0  # Minimum audio level (int16 scale)

            if duration_ms < MIN_AUDIO_DURATION_MS:
                logger.debug(f"[SpeexDSP] Audio too short ({duration_ms:.1f}ms), bypassing")
                return audio_bytes, 0.0, 0.0

            if input_rms < MIN_RMS_THRESHOLD:
                logger.debug(f"[SpeexDSP] Audio too quiet (RMS={input_rms:.1f}), bypassing")
                return audio_bytes, 0.0, 0.0

            # Convert to float32 for processing
            audio_float32 = audio_int16.astype(np.float32)

            # Process audio frame by frame
            enhanced_audio = self._apply_noise_suppression(audio_float32, sample_rate)

            # Calculate output RMS
            output_rms = np.sqrt(np.mean(enhanced_audio ** 2))

            # Calculate RMS change
            rms_change = ((output_rms - input_rms) / input_rms * 100) if input_rms > 0 else 0.0

            # Convert back to PCM16
            enhanced_int16 = enhanced_audio.astype(np.int16)
            enhanced_bytes = enhanced_int16.tobytes()

            processing_time = (time.time() - start_time) * 1000  # Convert to ms

            return enhanced_bytes, processing_time, rms_change

        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            return audio_bytes, 0.0, 0.0

    def _apply_noise_suppression(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply SpeexDSP noise suppression frame by frame.

        Args:
            audio: Audio samples as float32
            sample_rate: Sample rate

        Returns:
            Enhanced audio
        """
        try:
            # If sample rate changed, reinitialize
            if sample_rate != self.sample_rate:
                self.sample_rate = sample_rate
                self.frame_size = self._calculate_frame_size()
                self._init_processor()

            # Ensure audio is 1D
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            # Convert to int16 for SpeexDSP (it works with int16)
            audio_int16 = audio.astype(np.int16)

            # Process frame by frame
            enhanced_frames = []
            num_frames = len(audio_int16) // self.frame_size

            for i in range(num_frames):
                start_idx = i * self.frame_size
                end_idx = start_idx + self.frame_size
                frame = audio_int16[start_idx:end_idx].copy()

                # SpeexDSP processes in-place
                self.processor.run(frame)
                enhanced_frames.append(frame)

            # Handle remaining samples (last partial frame)
            remainder = len(audio_int16) % self.frame_size
            if remainder > 0:
                # Pad the last frame
                last_frame = np.zeros(self.frame_size, dtype=np.int16)
                last_frame[:remainder] = audio_int16[-remainder:]
                self.processor.run(last_frame)
                enhanced_frames.append(last_frame[:remainder])

            # Concatenate all frames
            enhanced = np.concatenate(enhanced_frames)

            return enhanced.astype(np.float32)

        except Exception as e:
            logger.error(f"SpeexDSP noise suppression failed: {e}")
            return audio


async def handle_client(websocket, service: SpeexDSPService):
    """Handle individual WebSocket client connection."""
    client_addr = websocket.remote_address
    logger.info(f"Client connected: {client_addr}")

    try:
        async for message in websocket:
            try:
                # Parse message format: {"audio": base64_encoded_audio, "sample_rate": 16000}
                import base64

                data = json.loads(message)

                # Decode audio
                audio_bytes = base64.b64decode(data.get("audio", ""))
                sample_rate = data.get("sample_rate", 16000)

                # Process audio
                enhanced_bytes, proc_time, rms_change = service.process_audio(
                    audio_bytes,
                    sample_rate
                )

                # Send response
                response = {
                    "audio": base64.b64encode(enhanced_bytes).decode('utf-8'),
                    "processing_time_ms": round(proc_time, 2),
                    "rms_change_percent": round(rms_change, 1),
                    "sample_rate": sample_rate,
                    "processed": rms_change != 0.0  # Indicate if processing was actually applied
                }

                await websocket.send(json.dumps(response))

            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON from {client_addr}")
            except Exception as e:
                logger.error(f"Error processing message: {e}")

    except websockets.exceptions.ConnectionClosed:
        logger.info(f"Client disconnected: {client_addr}")
    except Exception as e:
        logger.error(f"Error handling client: {e}")


async def main():
    """Main server entry point."""
    # Configuration
    HOST = "localhost"
    PORT = 8778

    # Start WebSocket server
    logger.info(f"Starting SpeexDSP WebSocket server on {HOST}:{PORT}")

    async def handler(websocket):
        """Create a new service instance for each client connection."""
        # Create a unique service instance per client (for isolated state)
        service = SpeexDSPService()
        await handle_client(websocket, service)

    async with websockets.serve(
        handler,
        HOST,
        PORT,
        max_size=50 * 1024 * 1024,  # 50MB max message size
        ping_interval=20,
        ping_timeout=20
    ):
        logger.info("Server ready, waiting for connections...")
        await asyncio.Future()  # Run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Shutting down...")
