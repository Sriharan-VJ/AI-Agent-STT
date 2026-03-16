from fastapi import APIRouter

from .web_st import ws_transcribe_router

router = APIRouter()

# Only use ws_transcribe_router which has both WebSocket and file upload endpoints
router.include_router(ws_transcribe_router)