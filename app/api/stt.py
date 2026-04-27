from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from app.core.engine import transcribe

router = APIRouter()


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "large-v2", "object": "model", "owned_by": "local"},
            {"id": "whisper-1", "object": "model", "owned_by": "local"},
        ],
    }


@router.post("/v1/audio/transcriptions")
async def openai_stt(
    file: UploadFile = File(...),
    model: str = Form(default="large-v2"),
    language: Optional[str] = Form(default="az"),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: Optional[float] = Form(default=None),
):
    result = await transcribe(
        file=file,
        language=language or "az",
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
    )

    if response_format == "text":
        return PlainTextResponse(result["text"])

    if response_format == "verbose_json":
        return JSONResponse(result)

    return JSONResponse({"text": result["text"]})
