#!/usr/bin/env python3
"""
DeepFilterNet WebSocket Service
A standalone service for audio noise suppression using DeepFilterNet.

Run this separately from the main ASR service.
"""

import asyncio
import io
import logging
import time
import torch
import torchaudio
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

# Try importing DeepFilterNet
try:
    from df.enhance import enhance, init_df
    DEEPFILTERNET_AVAILABLE = True
    logger.info("DeepFilterNet imported successfully")
except ImportError as e:
    DEEPFILTERNET_AVAILABLE = False
    logger.error(f"DeepFilterNet not available: {e}")
    logger.error("Install with: pip install deepfilternet torchaudio")
    raise


class DeepFilterService:
    """DeepFilterNet noise suppression service."""

    def __init__(self, model_dir: Optional[Path] = None):
        """Initialize DeepFilterNet model."""
        if not DEEPFILTERNET_AVAILABLE:
            raise RuntimeError("DeepFilterNet is not installed")

        self.df_model = None
        self.model_dir = model_dir
        self._init_model()

    def _init_model(self):
        """Initialize DeepFilterNet model (lazy loading)."""
        try:
            logger.info("Loading DeepFilterNet model...")
            # init_df() returns: model, state, df_config
            # Some versions return 2 values, some return 3
            result = init_df()
            if len(result) == 2:
                self.df_model, self.df_state = result
            else:
                self.df_model, self.df_state, _ = result
            logger.info("DeepFilterNet model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load DeepFilterNet: {e}")
            self.df_model = None
            self.df_state = None
            raise

    def process_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000
    ) -> tuple[bytes, float, float]:
        """
        Process audio bytes through DeepFilterNet.

        Args:
            audio_bytes: Raw audio data (PCM16, mono)
            sample_rate: Sample rate of the audio

        Returns:
            Tuple of (enhanced_audio_bytes, processing_time_ms, rms_change_percent)
        """
        if self.df_model is None:
            # Return original audio if model not loaded
            return audio_bytes, 0.0, 0.0

        start_time = time.time()

        try:
            # Convert bytes to numpy array (PCM16 -> float32)
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0

            # Calculate input RMS
            input_rms = np.sqrt(np.mean(audio_float32 ** 2))

            # Auto-gain boost for quiet audio
            # DeepFilterNet works best with audio levels around 0.05-0.15 RMS
            MIN_TARGET_RMS = 0.05
            gain_applied = 1.0

            if input_rms < MIN_TARGET_RMS and input_rms > 0.0001:
                # Calculate needed gain (cap at 10x to avoid over-amplification)
                gain_applied = min(MIN_TARGET_RMS / input_rms, 10.0)
                audio_float32 = audio_float32 * gain_applied
                logger.debug(f"[DeepFilterNet] Applied {gain_applied:.2f}x gain boost (input RMS: {input_rms:.5f})")

            # Process at 16kHz directly (DeepFilterNet works fine at 16kHz)
            enhanced = self._apply_deepfilter(audio_float32, sample_rate)

            # Calculate output RMS (from boosted audio perspective)
            output_rms = np.sqrt(np.mean(enhanced ** 2))

            # Calculate RMS change (compared to boosted input for accuracy)
            boosted_input_rms = input_rms * gain_applied
            rms_change = ((output_rms - boosted_input_rms) / boosted_input_rms * 100) if boosted_input_rms > 0 else 0.0

            # Convert back to PCM16
            enhanced_int16 = (enhanced * 32768.0).astype(np.int16)
            enhanced_bytes = enhanced_int16.tobytes()

            processing_time = (time.time() - start_time) * 1000  # Convert to ms

            return enhanced_bytes, processing_time, rms_change

        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            return audio_bytes, 0.0, 0.0

    def _resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate using torchaudio."""
        try:
            # Convert to tensor first, add batch dimension
            audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
            resampled = torchaudio.functional.resample(
                audio_tensor,
                orig_freq=orig_sr,
                new_freq=target_sr
            )
            return resampled.squeeze(0).numpy()
        except Exception as e:
            logger.warning(f"Resampling failed: {e}, using original audio")
            return audio

    def _apply_deepfilter(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply DeepFilterNet enhancement."""
        try:
            # Ensure audio is 1D
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            # Convert to torch tensor and add channel dimension: (samples,) -> (samples, 1)
            audio_tensor = torch.from_numpy(audio).float().unsqueeze(1)

            # Run DeepFilterNet (sr parameter is not supported, uses model's default)
            enhanced_tensor = enhance(
                self.df_model,
                self.df_state,
                audio_tensor
            )

            # Convert back to numpy and remove channel dimension: (samples, 1) -> (samples,)
            enhanced = enhanced_tensor.squeeze(1).cpu().numpy()
            return enhanced
        except Exception as e:
            logger.error(f"DeepFilterNet enhancement failed: {e}")
            return audio


async def handle_client(websocket, service: DeepFilterService):
    """Handle individual WebSocket client connection."""
    client_addr = websocket.remote_address
    logger.info(f"Client connected: {client_addr}")

    try:
        async for message in websocket:
            try:
                # Parse message format: {"audio": base64_encoded_audio, "sample_rate": 16000}
                import json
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
                    "sample_rate": sample_rate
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
    PORT = 8777

    # Start WebSocket server
    logger.info(f"Starting DeepFilterNet WebSocket server on {HOST}:{PORT}")

    async def handler(websocket):
        """Create a new service instance for each client connection."""
        # Create a unique service instance per client (for isolated state)
        service = DeepFilterService()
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
