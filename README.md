# Python-Whisperx-Transcription-Script

# Technical Documentation: Transcription, Alignment, and Diarization Pipeline with WhisperX and Pyannote

---

## 1. Overview

This Python script implements a complete, sequential **Automatic Speech Recognition (ASR)** pipeline designed to run as a managed child process from an external application (such as **Node.js**).

The workflow ingests an audio or video file, transcribes speech to text, aligns every word to the millisecond against the audio waveform, and identifies which speaker is talking in each segment. Finally, it outputs a clean **JSON object via standard output (`stdout`)**, while redirecting all internal library logs and warnings to `stderr` to avoid corrupting the IPC channel with the parent process.

---

## 2. Architecture and Execution Flow

The script follows a linear architecture divided into three AI inference stages with strict VRAM memory management:

```
[CLI Input: audio_path, language, speaker_00, speaker_01]
       │
       ▼
[Parameter & Environment Variable Validation (HF_TOKEN)]
       │
       ▼
[Redirect stdout -> stderr]
       │
       ├──► STAGE 1: Transcription (WhisperX + Silero VAD)
       │       └──► Model Unload + VRAM Flush
       │
       ├──► STAGE 2: Phonetic Alignment (Wav2Vec2)
       │       └──► Model Unload + VRAM Flush
       │
       ├──► STAGE 3: Speaker Diarization (Pyannote 3.1)
       │       └──► Model Unload + VRAM Flush
       │
       ▼
[Speaker Assignment & Custom Name Mapping]
       │
       ▼
[Structured JSON Output via stdout]
```

---

## 3. Requirements and Dependencies

### 3.1. Python Libraries
* **Standard Library:** `contextlib`, `gc`, `inspect`, `json`, `os`, `sys`.
* **AI & Data Processing:**
  * `torch`: Tensor engine and CUDA GPU management.
  * `whisperx`: High-speed transcription (Faster-Whisper backend) and phonetic alignment.
  * `pyannote.audio`: Speaker segmentation and diarization (`pyannote/speaker-diarization-3.1`).
  * `pandas`: Tabular manipulation of diarization time intervals.

### 3.2. System & API Prerequisites
* **FFmpeg:** Required under the hood by `whisperx.load_audio()` to decode multimedia formats and resample audio to 16 kHz mono.
* **Hugging Face Token (`HF_TOKEN`):** Mandatory to download and authenticate weights for `pyannote/speaker-diarization-3.1` (requires accepting model user conditions on Hugging Face).
* **NVIDIA GPU (Recommended):** CUDA support for `float16` execution.

---

## 4. Configuration and Environment Variables

### 4.1. Critical PyTorch Memory Configuration
```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```
* **Purpose:** Set **before** importing `torch`. Enables expandable segments in the CUDA memory allocator, drastically reducing VRAM fragmentation when multiple heavy models are loaded and unloaded sequentially.

### 4.2. Supported Environment Variables

| Variable | Required | Default Value | Description |
| :--- | :---: | :---: | :--- |
| `HF_TOKEN` | **Yes** | — | Hugging Face read access token used to authenticate Pyannote. |
| `WHISPER_DEVICE` | No | `"cuda"` | Compute device (`"cuda"` or `"cpu"`). |
| `WHISPER_MODEL` | No | `"medium"` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`). |
| `WHISPER_COMPUTE` | No | `"float16"` | Compute precision (`"float16"`, `"int8"`, `"float32"`). |

### 4.3. Internal Constants
* `ALLOWED_LANGUAGES = {"es", "en", "de", "fr"}`: Strict allowlist of supported languages (Spanish, English, German, and French).
* `VAD_METHOD = "silero"`: Uses **Silero VAD** (Voice Activity Detection) to filter out silence prior to transcription, preventing Whisper hallucinations.
* `BATCH_SIZE = 4`: Balanced inference batch size to maximize throughput without exhausting mid-range GPU VRAM.

---

## 5. Command-Line Interface (CLI) Usage

The script accepts positional arguments via `sys.argv`:

```bash
python transcribe.py <audio_path> [language] [speaker_00_name] [speaker_01_name]
```

### Parameters

1. **`sys.argv[1]` (`audio_file_path` - Required):** Local path to the audio or video file (`.mp3`, `.wav`, `.mp4`, `.m4a`, etc.).
2. **`sys.argv[2]` (`language` - Optional):** ISO language code (`es`, `en`, `de`, `fr`) or `"auto"` for automatic detection. Defaults to auto-detection if omitted.
3. **`sys.argv[3]` (`speaker_00_name` - Optional):** Custom name to replace the `SPEAKER_00` label.
4. **`sys.argv[4]` (`speaker_01_name` - Optional):** Custom name to replace the `SPEAKER_01` label.

### Execution Example
```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
python transcribe.py "/audios/meeting.mp3" "en" "Alice" "Bob"
```

---

## 6. Function Reference

### `flush_gpu_memory()`
* **Description:** Forces Python garbage collection (`gc.collect()`) and releases all cached, unused VRAM back to the system via `torch.cuda.empty_cache()`.
* **Safety:** Includes a defensive guard (`DEVICE == "cuda" and torch.cuda.is_available()`) to prevent runtime errors on CPU-only environments.

### `apply_speaker_names(result, speaker_00_name=None, speaker_01_name=None)`
* **Parameters:**
  * `result` (`dict`): WhisperX output dictionary after speaker assignment.
  * `speaker_00_name` (`str | None`): Replacement label for `SPEAKER_00`.
  * `speaker_01_name` (`str | None`): Replacement label for `SPEAKER_01`.
* **Behavior:** Iterates through every segment in `result["segments"]` and every word inside `segment["words"]`, replacing `SPEAKER_00` and `SPEAKER_01` keys with custom names when provided.
* **Returns:** The updated `result` dictionary.

### `main()`
Orchestrates input validation, sequential execution of the three AI models, error handling, and final JSON serialization.

---

## 7. Detailed Pipeline Breakdown (`main`)

### 7.1. Initial Validation
Before initializing any AI model, the script verifies:
1. `sys.argv[1]` is provided and points to an existing file on disk (`os.path.isfile`).
2. The requested language (if not `"auto"`) belongs to `ALLOWED_LANGUAGES`.
3. The `HF_TOKEN` environment variable is set and non-empty.

If any check fails, it prints a JSON object containing an `"error"` key and exits with status code `1`.

### 7.2. Log Isolation (`redirect_stdout`)
```python
with contextlib.redirect_stdout(sys.stderr):
```
Deep learning libraries frequently emit progress bars or warnings to `stdout`. This context manager redirects all such output to `sys.stderr`, ensuring `stdout` remains strictly clean for the final JSON payload consumed by Node.js.

### 7.3. Stage 1: Transcription with WhisperX
1. Loads the configured Whisper model with integrated Silero VAD filtering.
2. `whisperx.load_audio()` invokes FFmpeg under the hood to decode the input into a mono **16 kHz** NumPy array.
3. Executes batched inference via `model.transcribe()` (`BATCH_SIZE = 4`).
4. **Immediate cleanup:** Deletes the model reference (`del model`), calls `flush_gpu_memory()`, and sets `model = None` to reclaim VRAM before loading the next model.
5. **Auto-detected language validation:** If Whisper's detected language is not in `ALLOWED_LANGUAGES`, a `ValueError` is raised.
6. **Fast exit:** If `result.get("segments")` is empty (silent audio or no speech detected), Stages 2 and 3 are skipped entirely to save compute time and memory.

### 7.4. Stage 2: Word-Level Phonetic Alignment
1. Loads a language-specific acoustic model (typically **Wav2Vec2**-based) via `whisperx.load_align_model()`.
2. Runs `whisperx.align()` with `return_char_alignments=False` (skips character-level timestamps to reduce processing latency and JSON payload size).
3. Populates precise millisecond-level timestamps (`start` and `end` in seconds) for every word inside `segment["words"]`.
4. **Immediate cleanup:** Unloads `model_a` from VRAM.

### 7.5. Stage 3: Speaker Diarization with Pyannote 3.1
1. **Cross-version compatibility:** Uses `inspect.signature(Pipeline.from_pretrained)` to dynamically determine whether the installed `pyannote.audio` version expects `token` (v3.1+/v4.x) or `use_auth_token` (older versions).
2. Loads `pyannote/speaker-diarization-3.1` and moves it to CUDA if available.
3. **In-memory I/O optimization:** Instead of passing the disk file path (which would force Pyannote to re-decode the file via FFmpeg), it reuses the `audio` NumPy array already in RAM, reshapes it into a `(1, samples)` PyTorch tensor, and passes `{"waveform": waveform, "sample_rate": 16000}` directly.
4. **Output compatibility:** Extracts the `Annotation` object whether returned directly or wrapped inside `.speaker_diarization`.
5. Converts speaker turns into a `pandas.DataFrame` with columns `["start", "end", "speaker"]`.
6. **Immediate cleanup:** Unloads `diarize_model` from VRAM.
7. Maps diarization intervals onto aligned words using `whisperx.assign_word_speakers()` and applies custom labels via `apply_speaker_names()`.

---

## 8. Output Format and Error Handling

### 8.1. Successful Output (`stdout`, exit code `0`)
Outputs a single-line JSON string with `ensure_ascii=False` (preserving accented and non-ASCII characters):

```json
{
  "segments": [
    {
      "start": 0.52,
      "end": 3.84,
      "text": " Hello, welcome to today's meeting.",
      "speaker": "Alice",
      "words": [
        {"word": "Hello,", "start": 0.52, "end": 0.91, "score": 0.89, "speaker": "Alice"},
        {"word": "welcome", "start": 0.98, "end": 1.65, "score": 0.94, "speaker": "Alice"}
      ]
    }
  ],
  "language": "en"
}
```

### 8.2. Error Output (`stdout`, exit code `1`)
Upon any validation failure or runtime exception, the `except Exception as e:` block cleans up residual model references, flushes CUDA cache, and prints a structured JSON error:

```json
{
  "error": "Detailed description of the error that occurred."
}
```



# Virtual Environment Setup Guide (`.venv`)

This guide provides step-by-step instructions to recreate the `.venv` virtual environment, install the exact required dependencies (`PyTorch` with CUDA, `WhisperX`, `Pyannote.audio`), and configure credentials to run the transcription and diarization pipeline.

---

## 1. System Prerequisites

Before creating the virtual environment, ensure the following OS-level tools are installed:

1. **Python 3.10 or 3.11** (recommended for maximum compatibility with PyTorch, WhisperX, and Pyannote).
2. **FFmpeg:** Required under the hood by `whisperx.load_audio()` to decode audio and video files.
3. **NVIDIA Drivers and CUDA Toolkit** (if running with `WHISPER_DEVICE="cuda"`).

### Installing FFmpeg
* **Ubuntu / Debian:**
  ```bash
  sudo apt update && sudo apt install -y ffmpeg python3-venv
  ```
* **macOS (Homebrew):**
  ```bash
  brew install ffmpeg
  ```
* **Windows (Winget):**
  ```powershell
  winget install Gyan.FFmpeg
  ```

---

## 2. Creating and Activating the Virtual Environment (`.venv`)

Navigate to the project root directory and run the commands for your operating system:

### Linux / macOS
```bash
# 1. Create the virtual environment inside the .venv directory
python3 -m venv .venv

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Upgrade core packaging tools
pip install --upgrade pip setuptools wheel
```

### Windows (PowerShell)
```powershell
# 1. Create the virtual environment inside the .venv directory
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade core packaging tools
python -m pip install --upgrade pip setuptools wheel
```

> **Git Note:** Make sure to add `.venv/` to your `.gitignore` file so heavy binary dependencies are not committed to the repository.

---

## 3. Installing Dependencies (Recommended Order)

To avoid conflicts between CPU and GPU builds of PyTorch, install **PyTorch first**, followed by `whisperx` and `pyannote.audio`.

### Option A: NVIDIA GPU Support (CUDA 12.1 / 12.4 - Recommended)
```bash
# 1. Install PyTorch and Torchaudio with CUDA support
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. Install WhisperX, Pyannote.audio, and Pandas
pip install whisperx pyannote.audio pandas
```

### Option B: CPU Only (No NVIDIA GPU)
```bash
# 1. Install CPU-only PyTorch and Torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2. Install WhisperX, Pyannote.audio, and Pandas
pip install whisperx pyannote.audio pandas
```
*(Remember to set `export WHISPER_DEVICE="cpu"` and `export WHISPER_COMPUTE="int8"` or `"float32"` when running in CPU mode).*

---

## 4. Hugging Face Configuration (`HF_TOKEN`)

The `pyannote/speaker-diarization-3.1` model is a gated repository on Hugging Face. To allow the script to download it:

1. Create an account on [Hugging Face](https://huggingface.co/).
2. Accept the user conditions on the following model pages:
   * `pyannote/speaker-diarization-3.1`
   * `pyannote/segmentation-3.0`
3. Generate an **Access Token** with `Read` permissions under *Settings -> Access Tokens*.
4. Export the token as an environment variable before running the script (or add it to your Node.js `.env` file):

```bash
# Linux / macOS
export HF_TOKEN="hf_your_token_here"

# Windows (PowerShell)
$env:HF_TOKEN="hf_your_token_here"
```

---

## 5. Verifying the Installation

With `.venv` activated, run this quick verification command to confirm Python finds all libraries and detects your GPU:

```bash
python -c "import torch, whisperx, pyannote.audio, pandas; print('CUDA available:', torch.cuda.is_available())"
```

If everything is properly configured, you should see:
```text
CUDA available: True
```

---

## 6. Freezing Dependencies for GitHub (`requirements.txt`)

If you already have a working `.venv` on your machine and want to snapshot the exact package versions to commit to GitHub:

```bash
# With .venv activated:
pip freeze > requirements.txt
```

Any other developer (or your future self) can then recreate the exact environment by running:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```


===========================================================================================


# Documentación Técnica: Pipeline de Transcripción, Alineación y Diarización con WhisperX y Pyannote

---

## 1. Resumen General

Este script en Python implementa un pipeline completo y secuencial de **procesamiento automático del habla (ASR)** diseñado para ejecutarse como un subproceso controlado desde una aplicación externa (como **Node.js**).

El flujo de trabajo toma un archivo de audio o vídeo, lo transcribe a texto, alinea cada palabra a nivel de milisegundos con la onda sonora e identifica qué locutor interviene en cada segmento. Finalmente, emite un objeto **JSON limpio a través de la salida estándar (`stdout`)**, redirigiendo cualquier registro interno o advertencia de las librerías hacia `stderr` para evitar corromper el canal de comunicación con el proceso padre.

---

## 2. Arquitectura y Flujo de Ejecución

El script sigue una arquitectura lineal dividida en tres fases de inferencia de IA con gestión estricta de memoria VRAM:

```
[Entrada CLI: ruta_audio, idioma, locutor_00, locutor_01]
       │
       ▼
[Validación de Parámetros y Variables de Entorno (HF_TOKEN)]
       │
       ▼
[Redirección stdout -> stderr]
       │
       ├──► FASE 1: Transcripción (WhisperX + Silero VAD)
       │       └──► Liberación de modelo + Limpieza VRAM
       │
       ├──► FASE 2: Alineación Fonética (Wav2Vec2)
       │       └──► Liberación de modelo + Limpieza VRAM
       │
       ├──► FASE 3: Diarización de Locutores (Pyannote 3.1)
       │       └──► Liberación de modelo + Limpieza VRAM
       │
       ▼
[Asignación de Locutores y Nombres Personalizados]
       │
       ▼
[Salida JSON estructurada por stdout]
```

---

## 3. Requisitos y Dependencias

### 3.1. Librerías de Python
* **Estándar:** `contextlib`, `gc`, `inspect`, `json`, `os`, `sys`.
* **Procesamiento de datos e IA:**
  * `torch`: Motor de tensores y gestión de GPU CUDA.
  * `whisperx`: Transcripción rápida (basada en Faster-Whisper) y alineación fonética.
  * `pyannote.audio`: Segmentación y diarización de locutores (`pyannote/speaker-diarization-3.1`).
  * `pandas`: Manipulación tabular de los intervalos de diarización.

### 3.2. Requisitos de Sistema y API
* **FFmpeg:** Requerido internamente por `whisperx.load_audio()` para decodificar múltiples formatos multimedia y remuestrear a 16 kHz mono.
* **Token de Hugging Face (`HF_TOKEN`):** Obligatorio para descargar y autenticar los pesos del modelo `pyannote/speaker-diarization-3.1` (requiere haber aceptado las condiciones de uso en Hugging Face).
* **GPU NVIDIA (Recomendado):** Soporte CUDA para ejecución en `float16`.

---

## 4. Configuración y Variables de Entorno

### 4.1. Configuración Crítica de Memoria PyTorch
```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```
* **Propósito:** Se define **antes** de importar `torch`. Permite que el asignador de memoria de CUDA utilice segmentos expandibles, reduciendo drásticamente la fragmentación de VRAM cuando se cargan y descargan múltiples modelos pesados de forma secuencial.

### 4.2. Variables de Entorno Soportadas

| Variable | Obligatoria | Valor por Defecto | Descripción |
| :--- | :---: | :---: | :--- |
| `HF_TOKEN` | **Sí** | — | Token de acceso de lectura de Hugging Face para autenticar Pyannote. |
| `WHISPER_DEVICE` | No | `"cuda"` | Dispositivo de cómputo (`"cuda"` o `"cpu"`). |
| `WHISPER_MODEL` | No | `"medium"` | Tamaño del modelo Whisper (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`). |
| `WHISPER_COMPUTE` | No | `"float16"` | Precisión numérica (`"float16"`, `"int8"`, `"float32"`). |

### 4.3. Constantes Internas
* `ALLOWED_LANGUAGES = {"es", "en", "de", "fr"}`: Conjunto estricto de idiomas permitidos (español, inglés, alemán y francés).
* `VAD_METHOD = "silero"`: Utiliza **Silero VAD** (Voice Activity Detection) para filtrar silencios antes de transcribir, evitando alucinaciones de Whisper.
* `BATCH_SIZE = 4`: Tamaño de lote de inferencia equilibrado para optimizar velocidad sin saturar GPUs de gama media.

---

## 5. Uso por Línea de Comandos (CLI)

El script recibe sus argumentos posicionales a través de `sys.argv`:

```bash
python transcribe.py <ruta_audio> [idioma] [nombre_locutor_00] [nombre_locutor_01]
```

### Parámetros

1. **`sys.argv[1]` (`audio_file_path` - Obligatorio):** Ruta local al archivo de audio o vídeo (`.mp3`, `.wav`, `.mp4`, `.m4a`, etc.).
2. **`sys.argv[2]` (`language` - Opcional):** Código ISO del idioma (`es`, `en`, `de`, `fr`) o `"auto"` para autodetección. Si se omite, asume autodetección.
3. **`sys.argv[3]` (`speaker_00_name` - Opcional):** Nombre real para reemplazar la etiqueta `SPEAKER_00`.
4. **`sys.argv[4]` (`speaker_01_name` - Opcional):** Nombre real para reemplazar la etiqueta `SPEAKER_01`.

### Ejemplo de Ejecución
```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
python transcribe.py "/audios/reunion.mp3" "es" "Ana" "Carlos"
```

---

## 6. Referencia de Funciones

### `flush_gpu_memory()`
* **Descripción:** Fuerza la recolección de basura de Python (`gc.collect()`) y libera toda la memoria caché reservada en la VRAM mediante `torch.cuda.empty_cache()`.
* **Seguridad:** Incluye una comprobación defensiva (`DEVICE == "cuda" and torch.cuda.is_available()`) para evitar excepciones si el script se ejecuta en entornos sin GPU.

### `apply_speaker_names(result, speaker_00_name=None, speaker_01_name=None)`
* **Parámetros:**
  * `result` (`dict`): Diccionario de salida generado por WhisperX tras asignar locutores.
  * `speaker_00_name` (`str | None`): Nombre sustituto para `SPEAKER_00`.
  * `speaker_01_name` (`str | None`): Nombre sustituto para `SPEAKER_01`.
* **Comportamiento:** Recorre cada segmento en `result["segments"]` y cada palabra dentro de `segment["words"]`, reemplazando las claves `SPEAKER_00` y `SPEAKER_01` por los nombres personalizados si fueron proporcionados.
* **Retorno:** El diccionario `result` modificado.

### `main()`
Orquesta la validación de entradas, la ejecución secuencial de los tres modelos, el manejo de errores y la serialización final a JSON.

---

## 7. Desglose Detallado del Pipeline (`main`)

### 7.1. Validación Inicial
Antes de inicializar cualquier modelo de IA, el script verifica:
1. Que se haya pasado `sys.argv[1]` y que el archivo exista en disco (`os.path.isfile`).
2. Que el idioma (si no es `"auto"`) pertenezca a `ALLOWED_LANGUAGES`.
3. Que la variable `HF_TOKEN` esté definida y no esté vacía.

Si alguna validación falla, imprime un JSON con la clave `"error"` y termina con código de salida `1`.

### 7.2. Aislamiento de Logs (`redirect_stdout`)
```python
with contextlib.redirect_stdout(sys.stderr):
```
Las librerías de aprendizaje profundo suelen imprimir barras de progreso o advertencias en `stdout`. Este bloque desvía todo ese ruido hacia `sys.stderr`, garantizando que `stdout` quede reservado exclusivamente para el resultado JSON final que leerá Node.js.

### 7.3. Fase 1: Transcripción con WhisperX
1. Carga el modelo Whisper configurado con filtro VAD Silero integrado.
2. `whisperx.load_audio()` invoca FFmpeg internamente para convertir el archivo en un array NumPy mono a **16 kHz**.
3. Ejecuta `model.transcribe()` por lotes (`BATCH_SIZE = 4`).
4. **Limpieza inmediata:** Elimina la referencia (`del model`), ejecuta `flush_gpu_memory()` y asigna `None` para liberar la VRAM antes de cargar el siguiente modelo.
5. **Validación de idioma autodetectado:** Si el idioma detectado por Whisper no está en `ALLOWED_LANGUAGES`, lanza un `ValueError`.
6. **Salida rápida (Fast Exit):** Si `result.get("segments")` está vacío (audio sin voz o silencio absoluto), omite las Fases 2 y 3 para ahorrar tiempo y recursos.

### 7.4. Fase 2: Alineación Fonética a Nivel de Palabra
1. Carga un modelo acústico específico para el idioma detectado (generalmente basado en **Wav2Vec2**) mediante `whisperx.load_align_model()`.
2. Ejecuta `whisperx.align()` con `return_char_alignments=False` (omite marcas de tiempo por carácter individual para reducir latencia y peso del JSON).
3. Añade marcas de tiempo (`start` y `end` en segundos) exactas para cada palabra dentro de `segment["words"]`.
4. **Limpieza inmediata:** Descarga `model_a` de la VRAM.

### 7.5. Fase 3: Diarización de Locutores con Pyannote 3.1
1. **Compatibilidad de versiones:** Usa `inspect.signature(Pipeline.from_pretrained)` para detectar dinámicamente si la versión instalada de `pyannote.audio` espera el parámetro `token` (v3.1+/v4.x) o `use_auth_token` (versiones anteriores).
2. Carga `pyannote/speaker-diarization-3.1` y lo transfiere a CUDA si está disponible.
3. **Optimización de E/S en memoria:** En lugar de pasar la ruta del archivo en disco (lo que obligaría a Pyannote a decodificar el audio de nuevo con FFmpeg), reutiliza el array NumPy `audio` ya cargado en RAM, lo convierte a tensor PyTorch de forma `(1, muestras)` y lo pasa directamente como diccionario `{"waveform": waveform, "sample_rate": 16000}`.
4. **Compatibilidad de salida:** Extrae el objeto `Annotation` tanto si se devuelve directamente como si viene encapsulado en `.speaker_diarization`.
5. Convierte los turnos de palabra en un `pandas.DataFrame` con columnas `["start", "end", "speaker"]`.
6. **Limpieza inmediata:** Descarga `diarize_model` de la VRAM.
7. Cruza las marcas temporales de diarización con las palabras alineadas mediante `whisperx.assign_word_speakers()` y aplica los nombres personalizados con `apply_speaker_names()`.

---

## 8. Formato de Salida y Manejo de Errores

### 8.1. Salida Exitosa (`stdout`, código de salida `0`)
Devuelve una única línea JSON con `ensure_ascii=False` (preservando tildes y caracteres especiales):

```json
{
  "segments": [
    {
      "start": 0.52,
      "end": 3.84,
      "text": " Hola, bienvenidos a la reunión de hoy.",
      "speaker": "Ana",
      "words": [
        {"word": "Hola,", "start": 0.52, "end": 0.91, "score": 0.89, "speaker": "Ana"},
        {"word": "bienvenidos", "start": 0.98, "end": 1.65, "score": 0.94, "speaker": "Ana"}
      ]
    }
  ],
  "language": "es"
}
```

### 8.2. Salida de Error (`stdout`, código de salida `1`)
Ante cualquier validación fallida o excepción en tiempo de ejecución, el bloque `except Exception as e:` limpia los modelos residuales en memoria, vacía la caché de CUDA e imprime un JSON estructurado:

```json
{
  "error": "Descripción detallada del error ocurrido."
}
```


# Guía de Configuración del Entorno Virtual (`.venv`) / Virtual Environment Setup Guide

Esta guía documenta paso a paso cómo recrear el entorno virtual `.venv` e instalar todas las dependencias del sistema y de Python necesarias para ejecutar el pipeline de **WhisperX + Pyannote**.

---

## 1. Requisitos Previos del Sistema / System Prerequisites

Antes de crear el entorno virtual en Python, asegúrate de tener instaladas las siguientes herramientas a nivel de sistema operativo:

1. **Python 3.10 o 3.11** (recomendado para máxima compatibilidad entre `torch`, `whisperx` y `pyannote.audio`).
2. **FFmpeg:** Necesario para que `whisperx.load_audio()` decodifique archivos de audio/vídeo.
   * **Ubuntu / Debian:**
     ```bash
     sudo apt update && sudo apt install -y ffmpeg python3-venv
     ```
   * **macOS (Homebrew):**
     ```bash
     brew install ffmpeg
     ```
   * **Windows (Winget):**
     ```powershell
     winget install Gyan.FFmpeg
     ```
3. **Drivers NVIDIA + CUDA Toolkit** (solo si vas a ejecutar con `WHISPER_DEVICE=cuda`). Puedes comprobar tu versión de CUDA con:
   ```bash
   nvidia-smi
   ```

---

## 2. Creación y Activación del Entorno Virtual (`.venv`)

Sitúate en la raíz del proyecto y ejecuta los siguientes comandos:

### Linux / macOS
```bash
# 1. Crear el entorno virtual en la carpeta .venv
python3 -m venv .venv

# 2. Activar el entorno virtual
source .venv/bin/activate

# 3. Actualizar herramientas base de empaquetado
pip install --upgrade pip setuptools wheel
```

### Windows (PowerShell)
```powershell
# 1. Crear el entorno virtual en la carpeta .venv
python -m venv .venv

# 2. Activar el entorno virtual
.\.venv\Scripts\Activate.ps1

# 3. Actualizar herramientas base de empaquetado
pip install --upgrade pip setuptools wheel
```

> **Nota:** Sabrás que el entorno está activo porque aparecerá `(.venv)` al principio de la línea de comandos de tu terminal.

---

## 3. Instalación de Dependencias de Python

El orden de instalación es importante para evitar que `pip` instale la versión CPU de PyTorch por defecto cuando dispones de una GPU NVIDIA.

### Paso 3.1: Instalar PyTorch (GPU CUDA vs. CPU)

* **Opción A — Con GPU NVIDIA (Recomendado, CUDA 12.1 / 12.4):**
  ```bash
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
  ```
* **Opción B — Solo CPU (sin tarjeta gráfica NVIDIA):**
  ```bash
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  ```

### Paso 3.2: Instalar WhisperX, Pyannote y Pandas

Con PyTorch ya instalado, instala el resto de librerías del script:

```bash
pip install whisperx pyannote.audio pandas
```

### Paso 3.3: Exportar dependencias fijadas (Opcional para Git)

Para congelar las versiones exactas instaladas en tu máquina y subirlas al repositorio:

```bash
pip freeze > requirements.txt
```

Para reinstalar desde ese archivo en otro equipo en el futuro:

```bash
pip install -r requirements.txt
```

---

## 4. Configuración de Hugging Face (`HF_TOKEN`)

El modelo `pyannote/speaker-diarization-3.1` requiere autenticación y aceptación previa de sus condiciones de uso:

1. Crea una cuenta en [Hugging Face](https://huggingface.co/).
2. Acepta los términos de uso en las páginas de los siguientes modelos:
   * `pyannote/speaker-diarization-3.1`
   * `pyannote/segmentation-3.0`
3. Genera un **Access Token** con permisos de lectura (`Read`) en **Settings > Access Tokens**.
4. Configura la variable de entorno antes de ejecutar el script:
   * **Linux / macOS:**
     ```bash
     export HF_TOKEN="hf_tu_token_aqui"
     ```
   * **Windows (PowerShell):**
     ```powershell
     $env:HF_TOKEN="hf_tu_token_aqui"
     ```

---

## 5. Verificación del Entorno y `.gitignore`

### 5.1. Comprobar que CUDA y las librerías funcionan
Ejecuta este comando rápido con el entorno `.venv` activado:

```bash
python -c "import torch, whisperx, pyannote.audio, pandas; print('CUDA disponible:', torch.cuda.is_available())"
```

### 5.2. Ignorar `.venv` en Git
Asegúrate de incluir `.venv/` en tu archivo `.gitignore` para no subir gigabytes de librerías binarias a GitHub:

```gitignore
# Entorno virtual de Python
.venv/
__pycache__/
*.pyc
.env
```

### 5.3. Ejecución desde Node.js usando `.venv`
Si invocas este script desde Node.js, apunta directamente al binario de Python dentro de `.venv` para no depender de activar el entorno manualmente:

* **Linux / macOS:** `./.venv/bin/python`
* **Windows:** `.\.venv\Scripts\python.exe`
