# sigtext

Transcribes voice messages (and audio files in general) with Whisper via
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). For every audio file
that does not have a transcript yet, a `.txt` file with the same name is written
next to it (`message.m4a` → `message.txt`).

The main use case is Swiss German (Bernese). Note that Whisper does not write
dialect: it transcribes Swiss German into more or less **Standard German**.

## Features

- Scans a directory, or with `-r` also all subdirectories (hidden ones are skipped)
- Skips files that already have a non-empty `.txt`; `--force` re-transcribes them
- Formats: m4a, mp3, wav, ogg, opus, flac, aac, amr, webm, … (change with `--ext`); no separate ffmpeg install needed
- Writes transcripts atomically, so an interrupted run leaves no partial `.txt` behind
- A broken file is reported and does not stop the rest

## Setup

Install [uv](https://docs.astral.sh/uv/) once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# then open a new terminal, or: source ~/.local/bin/env
```

That's all. The script declares its dependencies inline, and `uv run` installs
them automatically into a cached environment on first use.

## Usage

```bash
uv run transcribe.py ~/voice-messages              # this directory only
uv run transcribe.py ~/voice-messages -r           # including subdirectories
uv run transcribe.py ~/voice-messages -n           # dry run: list what would be transcribed
uv run transcribe.py . -t                          # timestamps per segment
uv run transcribe.py . -s                          # also print all transcripts at the end
uv run transcribe.py . --prompt "Names: Res, Vreni, Thun"   # helps with proper nouns
uv run transcribe.py --help                        # all options
```

| Option | Default | Description |
|---|---|---|
| `-r`, `--recursive` | off | also search subdirectories |
| `-m`, `--model` | `large-v3` | model name, Hugging Face repo (CTranslate2 format) or local path |
| `-l`, `--language` | `de` | language code, or `auto` |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--compute-type` | automatic | e.g. `int8` (fast on CPU), `float16` (GPU) |
| `--beam-size` | `5` | beam search width |
| `--prompt` | – | initial prompt with names/terms that occur in the audio |
| `-t`, `--timestamps` | off | prefix each line with a timestamp |
| `--ext` | see above | comma-separated list of file extensions |
| `-f`, `--force` | off | re-transcribe files that already have a `.txt` |
| `-n`, `--dry-run` | off | only list pending files |
| `-s`, `--show` | off | print all transcripts (existing and new) at the end |

### Choosing a model

- `large-v3` (default, ~3 GB): best quality for dialect, but slow on CPU
  (roughly real time or slower).
- `turbo` with `--compute-type int8`: much faster, slightly less accurate.
- `small` / `medium`: fine for quick tests, noticeably worse on Swiss German.
- Whisper models fine-tuned on Swiss German exist on Hugging Face; if one is
  available in CTranslate2 format, pass it with `--model <repo-or-path>`.

Models are downloaded on first use and cached in `~/.cache/huggingface/`.
