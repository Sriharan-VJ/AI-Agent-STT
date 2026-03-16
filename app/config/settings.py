import os

from starlette.config import Config

current_dir = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.abspath(os.path.join(current_dir, "../../.env"))

config = Config(ENV_PATH)

####################################
# SERVER CONFIG
####################################

PORT = config("PORT", cast=int, default=5555)
HOST = config("HOST", cast=str, default="localhost")
ENVIRONMENT = config("ENVIRONMENT", cast=str, default="development")
DATABASE_URL = config("DATABASE_URL", cast=str)

####################################
# CORS
####################################

ALLOWED_ORIGIN = config("ALLOWED_ORIGIN", cast=str, default="*")

####################################
# CORS
####################################

MODEL_PATH = config("MODEL_PATH", cast=str, default="")
MODEL_DEVICE = config("MODEL_DEVICE", cast=str, default="")

####################################
# JWT
####################################
SECRET_KEY = config("SECRET_KEY", cast=str, default="your-secret-key")
ALGORITHM = config("ALGORITHM", cast=str, default="HS256")

TRANSLATE_TEXT = config("TRANSLATE_TEXT", cast=str, default="")