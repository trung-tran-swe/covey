# Covey

Covey is a desktop application for transcribing, diarizing, and summarizing meeting and lecture recordings locally. It is intended to be used in an environment where data should not leave the network.

It runs Whisper locally through [faster-whisper](https://github.com/SYSTRAN/faster-whisper), optionally identifies speakers with [pyannote.audio](https://github.com/pyannote/pyannote-audio), and generates summaries through any OpenAI-compatible LLM endpoint. Audio and transcript stay paired, transcription can be synchronuously played back, speaker labels can be updated, and the transcription can be summarized in different manners based on the meeting.

## Features

- **Local transcription** with Whisper model sizes `tiny`, `base`, `small`, `medium`, and `large-v3`. CUDA is used when available, with automatic CPU fallback.
- **Local by default.** Transcription and diarization run on the local machine. Only transcript text sent for summarization leaves it, and only to the endpoint you configure.
- **Speaker diarization** through pyannote.audio. Each segment is labeled with a speaker; speakers can be renamed across the whole transcript or per segment, and the transcription can be filtered by speaker. This requires a Hugging Face account and API key.
- **Timestamp playback.** Click a timestamp to play from that point. The active segment stays highlighted and in view during playback.
- **Auto transcript pairing.** Results are saved automatically as `.covey` JSON (schema v1.0, with segment timing, confidence, and speaker labels) in the same directory as the recording. Opening an audio file also loads its matching `.covey` transcript, and vice versa.
- **LLM summaries.** Four prompt types ship by default: topical outline, timeline, meeting notes, and lecture notes. Prompts are editable, summaries render as Markdown, and each is saved in the same transcript directory. Summaries are auto-saved and reloaded automatically.
- **Broad audio support.** WAV, MP3, M4A, FLAC, OGG, Opus, AAC, and WMA are decoded through FFmpeg.


## Setup

### Prerequisites

- Python 3.10 or newer.
- FFmpeg with `ffprobe` available on `PATH`.
- Optional: an NVIDIA GPU with a compatible CUDA runtime for faster transcription and diarization.
- Optional: a Hugging Face account for speaker diarization.

Install FFmpeg with one of the following:

- **Windows:** `winget install Gyan.FFmpeg`
- **macOS:** `brew install ffmpeg`
- **Debian/Ubuntu:** `sudo apt install ffmpeg`

### Install

```bash
git clone https://github.com/trung-tran-swe/covey.git
cd covey
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Windows (PowerShell):

```powershell
git clone https://github.com/trung-tran-swe/covey.git
cd covey
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

For speaker diarization, install the optional dependencies as well. This installs Covey together with `pyannote.audio`, PyTorch, and SciPy:

```bash
python -m pip install -e ".[diarization]"
```

### Configure

Covey creates `.env` automatically on first start if it is missing, using `.env.example` when available. Set the credentials you need:

```dotenv
COVEY_HF_TOKEN=hf_...
COVEY_LLM_API_KEY=sk-...
```

`config.toml` contains the model, audio, transcription, and LLM defaults. Both `config.toml` and `.env` are read from the main working directory. 

## Running Covey

From the repository root:

```bash
./covey.sh
```

`covey.sh` activates the project virtual environment, verifies that `config.toml` is present, and starts the app.

Alternatively, run the module directly with the source tree on `PYTHONPATH`:

```bash
PYTHONPATH=src python -m covey
```

When the package is installed in the active environment, the `covey` command is also available.

Start Covey from the directory that contains `config.toml`; settings, `.env`, and logging are resolved relative to the working directory. On Windows PowerShell, use `$env:PYTHONPATH='src'; python -m covey` — `covey.sh` is a bash script.

### Workflow

1. **File → Open** selects a recording and loads its matching `.covey` transcript when one exists. **File → Import** loads a `.covey` or `.txt` transcript and pairs it with a same-named audio file when one exists. Imported `.txt` files use the `<speaker> (mm:ss)` header format (for example, `Alice (00:12)`) and are converted to `.covey`.
2. **Start** runs the pipeline: audio loading, transcription, and — when a Hugging Face token is configured — diarization and speaker alignment.
3. **Playback** Click a timestamp to play the audio from that point.
4. **Update speakers** Click a speaker label to rename it, and use the speaker selector to filter the view.
5. **File → Summarize** generates a summary from the current transcript and saves it as Markdown.

The first transcription downloads the selected Whisper model. The first diarization downloads the pyannote pipeline. Both are cached for later runs.

### Output files

- `<recording>.covey` — transcript JSON, written next to the recording after transcription and kept in sync after speaker renames.
- `<recording>.<summary-type>.md` — summary Markdown next to the recording or transcript, with spaces in the summary type replaced by dashes (for example, `<recording>.Meeting-notes.md`).
- `logs/covey.log` — runtime log. Logging behavior is configured in `logging.yml`.

### Settings

Changes made in Preferences are saved to `config.toml`, except the Hugging Face token and LLM API key, which are saved to `.env`.

| Setting | Default | Set in | Notes |
| --- | --- | --- | --- |
| Whisper model | `large-v3` | Preferences UI, `config.toml`, `COVEY_MODEL_SIZE` | `tiny`, `base`, `small`, `medium`, or `large-v3`. |
| Device | `auto` | Preferences UI, `config.toml`, `COVEY_MODEL_DEVICE` | `auto`, `cpu`, or `cuda`. `auto` uses CUDA when it is available. |
| Hugging Face token | not set | Preferences UI, `.env` (`COVEY_HF_TOKEN`) | Required for diarization. |
| LLM base URL | `http://localhost:8888/v1` | Preferences UI, `config.toml`, `COVEY_LLM_BASE_URL` | Any OpenAI-compatible endpoint. |
| LLM model | `gemma-4-12B-it-GGUF` | Preferences UI, `config.toml`, `COVEY_LLM_MODEL` | Model name passed to the endpoint. |
| LLM API key | not set | Preferences UI, `.env` (`COVEY_LLM_API_KEY`) | Bearer token for the endpoint. |
| Summary prompts | four presets | Preferences UI, `config.toml` | Prompt text per summary type; the type name is used in the output filename. |
| Compute type | `auto` | `config.toml`, `COVEY_MODEL_COMPUTE_TYPE` | `auto`, `float16`, `int8_float16`, or `int8`. `auto` selects `float16` on CUDA and `int8` on CPU. |
| Language | `auto` | `config.toml`, `COVEY_TRANSCRIPTION_LANGUAGE` | Language code (for example `en`) or `auto` for detection. |
| Beam size | `5` | `config.toml`, `COVEY_TRANSCRIPTION_BEAM_SIZE` | 1–10. Higher values are slower and can improve accuracy. |
| Sample rate | `16000` | `config.toml`, `COVEY_AUDIO_SAMPLE_RATE` | 8000–48000 Hz. Audio is downmixed to mono at this rate. |
| VAD filter | `true` | `config.toml`, `COVEY_AUDIO_VAD_FILTER` | Removes silence before transcription. |

Defaults are the values shipped in `config.toml`. Environment variables override `config.toml`. The shipped LLM base URL and model target a local OpenAI-compatible server; replace them with values for your provider.

Additional behavior:

- If the resolved device is CPU and the model is `large-v3`, Covey uses `medium` with `int8` and reports the change in the status bar. If a CUDA model load fails, Covey falls back to CPU and reports the reason.
- Local LLM servers that do not enforce authentication still require a non-empty API key value.
- Diarization uses the same device as transcription.

### Hugging Face diarization requirements

Speaker diarization is optional. It requires all of the following:

1. **Diarization dependencies.** Install them with:

   ```bash
   python -m pip install -e ".[diarization]"
   ```

2. **A Hugging Face account and access token.** Create a user access token with read permission at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

3. **Access to the gated pyannote models.** Accept the terms for each model while signed in to the same account:
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

   The exact set depends on the installed pyannote version. Accept the terms for every gated repository the pipeline uses.

4. **The token configured in Covey.** Enter it in **Settings → Preferences → Diarization settings → HuggingFace token**, or set `COVEY_HF_TOKEN` in `.env`.

Notes:

- The first diarization run downloads the pipeline weights and requires network access. Later runs use the Hugging Face cache.
- Without a token, diarization is skipped and transcription completes without speaker labels.
- If the token is invalid or model access has not been granted, diarization is skipped for that run. The reason is recorded in `logs/covey.log`.
- For GPU diarization, the installed PyTorch build must support CUDA. The `[diarization]` extra installs the default PyPI `torch` wheel; install a matching build from [pytorch.org](https://pytorch.org/get-started/locally/) first if needed.
- pyannote models are subject to their own terms on Hugging Face.


## Donations

[![GitHub Sponsors](https://img.shields.io/github/sponsors/trung-tran-swe?style=social)](https://github.com/sponsors/trung-tran-swe)

[<img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="BuyMeACoffee" width="100">](https://buymeacoffee.com/trung.tran.swe)

[![Paypal](https://img.shields.io/badge/paypal-ttran7977-yellow?style=social&logo=paypal)](https://www.paypal.com/paypalme/ttran7977)


## License

Covey may be used free of charge, as-is, for personal, non-commercial purposes. No other rights are granted, and the software may not be redistributed, sublicensed, or sold without prior written permission.

Commercial use of any kind requires a paid license. This includes use by a business, use in internal business operations, and inclusion in a product or service offered for payment. To obtain a commercial license, contact the maintainer via [GitHub](https://github.com/trung-tran-swe).

The software is provided "as is", without warranty of any kind, express or implied. Third-party dependencies, models, and assets remain subject to their own licenses.