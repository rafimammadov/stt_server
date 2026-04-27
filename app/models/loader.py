import os

from faster_whisper import WhisperModel

_model = None


def get_model():
    global _model

    if _model is None:
        model_name = os.getenv("WHISPER_MODEL", "large-v2")
        device = os.getenv("WHISPER_DEVICE", "cuda")
        compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "float16")

        print(f"Loading Whisper model: {model_name}")
        print(f"Device: {device}")
        print(f"Compute type: {compute_type}")

        _model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

    return _model
