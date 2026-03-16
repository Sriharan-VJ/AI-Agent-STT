import socket
import logging


def configure_logging():
    log_level = logging.INFO
    log_format = '{"level":"%(levelname)s","time":"%(asctime)s","name":"FastAPI Python Server For Copper AI Agent STT","msg":"%(message)s"}'
    date_format = "%a %b %d %Y %H:%M:%S %Z%z"
    logging.basicConfig(level=log_level, format=log_format, datefmt=date_format)
    logger = logging.getLogger(__name__)
    hostname = socket.gethostname()
    logger = logging.LoggerAdapter(logger, {"hostname": hostname})
    return logger


logger = configure_logging()
