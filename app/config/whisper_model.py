import torch
import whisper
from config.logger import logger
from config.settings import MODEL_DEVICE, MODEL_PATH

def load_model():
    torch.backends.cudnn.benchmark = True  # GPU optimization

    model = whisper.load_model(
        MODEL_PATH,
        device=MODEL_DEVICE,
    )

    logger.info("Whisper large-v3 loaded successfully")
    return model

model = load_model()
