import sys
import os
import json
import gc
import contextlib
import inspect


# Configurar entorno ANTES de importar torch, whisperx o pyannote
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import pandas as pd
import whisperx
from pyannote.audio import Pipeline

DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
MODEL_NAME = os.getenv("WHISPER_MODEL", "medium")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "float16")
LANGUAGE = "es"
VAD_METHOD = "silero"
BATCH_SIZE = 4


def free_memory(*objects):
    """Elimina referencias y libera memoria RAM y VRAM."""
    for obj in objects:
        del obj
    gc.collect()
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    # 1. Validar argumentos y archivo de entrada rápido
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No se proporcionó la ruta del archivo de audio."}))
        sys.exit(1)

    audio_file_path = sys.argv[1]
    if not os.path.isfile(audio_file_path):
        print(json.dumps({"error": f"El archivo no existe: {audio_file_path}"}))
        sys.exit(1)

    # 2. Validar token de Hugging Face
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token or hf_token == "YOUR_HUGGING_FACE_TOKEN":
        print(json.dumps({"error": "La variable de entorno HF_TOKEN no está configurada."}))
        sys.exit(1)

    model = None
    model_a = None
    diarize_model = None

    try:
        with contextlib.redirect_stdout(sys.stderr):
            # Paso 1: Transcripción con WhisperX
            model = whisperx.load_model(
                MODEL_NAME,
                DEVICE,
                compute_type=COMPUTE_TYPE,
                language=LANGUAGE,
                vad_method=VAD_METHOD,
            )
            audio = whisperx.load_audio(audio_file_path)
            result = model.transcribe(audio, batch_size=BATCH_SIZE, language=LANGUAGE)
            
            free_memory(model)
            model = None

            # Paso 2: Alineación de marcas de tiempo por palabra
            model_a, metadata = whisperx.load_align_model(
                language_code=result.get("language", LANGUAGE),
                device=DEVICE
            )
            result = whisperx.align(
                result["segments"],
                model_a,
                metadata,
                audio,
                DEVICE,
                return_char_alignments=False,
            )
            
            free_memory(model_a)
            model_a = None

            # Paso 3: Diarización de hablantes con Pyannote 3.1
            # Cargar el pipeline de diarización compatible con pyannote 3.x y 4.x
            sig = inspect.signature(Pipeline.from_pretrained)
            auth_param = "token" if "token" in sig.parameters else "use_auth_token"

            diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                **{auth_param: hf_token}
            )
            if DEVICE == "cuda":
                diarize_model.to(torch.device("cuda"))

            waveform = torch.from_numpy(audio).unsqueeze(0)
            audio_input = {"waveform": waveform, "sample_rate": 16000}
            diarize_output = diarize_model(audio_input)

            annotation = (
                diarize_output.speaker_diarization
                if hasattr(diarize_output, "speaker_diarization")
                else diarize_output
            )

            records = [
                {"start": segment.start, "end": segment.end, "speaker": speaker}
                for segment, _, speaker in annotation.itertracks(yield_label=True)
            ]
            diarize_df = pd.DataFrame(records)

            free_memory(diarize_model)
            diarize_model = None

            # Paso 4: Asignar hablantes a los segmentos
            if not diarize_df.empty:
                result = whisperx.assign_word_speakers(diarize_df, result)

        # Salida JSON limpia hacia Node.js
        print(json.dumps(result, ensure_ascii=False))

    except Exception as e:
        free_memory(model, model_a, diarize_model)
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()