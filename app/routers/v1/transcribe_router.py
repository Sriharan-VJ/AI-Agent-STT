from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
import time
from config.logger import logger

# from dependencies.auth import get_current_user
from schemas.transcribe_schema import TranscribeResponse
from exceptions.custom_errors import InternalServerError
from services.transcribe_service import transcribe_audio_file


transcribe_router = APIRouter(tags=["transcribe"])


@transcribe_router.post(
    "/transcribe",
    response_model=TranscribeResponse,
    # dependencies=[Depends(get_current_user)],
)
async def transcribe_audio(file: UploadFile = File(...), lang: str | None = None):
    try:
        t0 = time.perf_counter()
        transcription = await transcribe_audio_file(file, lang)
        t5 = time.perf_counter()
        print(
            f"""
        Text: {transcription.transcription}
        
        ⏱️ STT TIMING: {(t5 - t0)*1000:.2f} ms
        """
        )
        return transcription
    except HTTPException as e:
        logger.exception(e)
        raise e
    except Exception as e:
        logger.exception(e)
        raise InternalServerError(
            "Sorry something went wrong on our end!, Please try again later"
        )


@transcribe_router.websocket("/ws/transcribe")
async def websocket_transcribe():
        pass