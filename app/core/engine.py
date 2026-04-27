import os
import tempfile
from typing import Optional

from fastapi import UploadFile

from app.models.loader import get_model

DEFAULT_AZ_PROMPT = (
    "Bu səs yazısı Azərbaycan dilindədir. "
    "Danışığı dəqiq Azərbaycan dilində transkripsiya et."
)

BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
VAD_FILTER = os.getenv("WHISPER_VAD_FILTER", "true").lower() == "true"


async def transcribe(
    file: UploadFile,
    language: str = "az",
    prompt: Optional[str] = None,
    response_format: str = "json",
    temperature: Optional[float] = None,
):
    model = get_model()

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        segments, info = model.transcribe(
            tmp_path,
            language=language,
            initial_prompt=prompt or DEFAULT_AZ_PROMPT,
            beam_size=BEAM_SIZE,
            vad_filter=VAD_FILTER,
            temperature=temperature if temperature is not None else 0.0,
        )

        text_parts = []
        segment_list = []

        for index, segment in enumerate(segments):
            segment_text = segment.text.strip()
            text_parts.append(segment_text)
            segment_list.append(
                {
                    "id": index,
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment_text,
                }
            )

        full_text = " ".join(text_parts).strip()

        return {
            "task": "transcribe",
            "language": info.language,
            "duration": info.duration,
            "text": full_text,
            "segments": segment_list,
        }

    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
