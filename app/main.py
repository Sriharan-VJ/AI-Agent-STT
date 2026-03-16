import uvicorn
from fastapi import FastAPI

from routers.v1 import router
from config.logger import logger
from config.cors_options import configure_cors
from exceptions.http_exception_filter import register_exception_handlers
from config.settings import (
    HOST,
    PORT,
    ENVIRONMENT,
)

app = FastAPI()
configure_cors(app)
register_exception_handlers(app)
app.include_router(router=router)


def main():
    # should_enable_reload = False if ENVIRONMENT == "production" else True
    logger.info(f"Server listening at http://{HOST}:{PORT}")
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        log_level="info",
        # reload=True, This will run another process which may cause issues with GPU memory allocation
        use_colors=True,
    )


if __name__ == "__main__":
    print(
        """
░██╗░░░░░░░██╗██╗░░██╗██╗░██████╗██████╗░███████╗██████╗░  ░██████╗████████╗████████╗
░██║░░██╗░░██║██║░░██║██║██╔════╝██╔══██╗██╔════╝██╔══██╗  ██╔════╝╚══██╔══╝╚══██╔══╝
░╚██╗████╗██╔╝███████║██║╚█████╗░██████╔╝█████╗░░██████╔╝  ╚█████╗░░░░██║░░░░░░██║░░░
░░████╔═████║░██╔══██║██║░╚═══██╗██╔═══╝░██╔══╝░░██╔══██╗  ░╚═══██╗░░░██║░░░░░░██║░░░
░░╚██╔╝░╚██╔╝░██║░░██║██║██████╔╝██║░░░░░███████╗██║░░██║  ██████╔╝░░░██║░░░░░░██║░░░
░░░╚═╝░░░╚═╝░░╚═╝░░╚═╝╚═╝╚═════╝░╚═╝░░░░░╚══════╝╚═╝░░╚═╝  ╚═════╝░░░░╚═╝░░░░░░╚═╝░░░"""
    )
    main()
