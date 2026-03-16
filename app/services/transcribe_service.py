import os
import tempfile
from fastapi import UploadFile, File

from config.whisper_model import model
from schemas.transcribe_schema import TranscribeResponse


async def transcribe_audio_file(file: UploadFile = File(...), lang: str | None = None):
    audio_bytes = await file.read()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        audio_path = tmp.name

    options = {
        "task": "transcribe",
        "language": "English",  # TODO: lang support
        "fp16": True,
        "temperature": 0.0,
        "beam_size": 1,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.3,
        "logprob_threshold": -1.0,
        "compression_ratio_threshold": 2.4,
    }

    result = model.transcribe(audio_path, **options)

    print("Model recognized language:", result["language"])

    os.remove(audio_path)

    print("Transcription result:", result["text"])

    return TranscribeResponse(transcription=result["text"])
