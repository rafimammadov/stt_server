from fastapi import FastAPI

from app.api.stt import router
from app.models.loader import get_model

app = FastAPI(title="Azerbaijani Whisper STT API")


@app.on_event("startup")
def startup():
    # Preload Whisper on startup so the first Open WebUI request is not slow.
    get_model()


app.include_router(router)
