#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["faster-whisper>=1.1", "av"]
# ///
"""
Transcribe audio files (voice messages etc.) with Whisper (faster-whisper).

Looks for audio files in the given directory (recursively with -r) that do not
yet have a matching .txt file, and writes the transcript as <name>.txt right
next to the audio file.

Examples:
    uv run transcribe.py ~/voice-messages
    uv run transcribe.py . --recursive
    uv run transcribe.py . --model large-v3 --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_EXTENSIONS = (
    "m4a", "mp3", "wav", "ogg", "oga", "opus", "flac", "aac",
    "wma", "webm", "amr", "3gp", "caf", "aiff", "aif",
)


def find_audio(root: Path, recursive: bool, extensions: set[str]) -> list[Path]:
    """All audio files below root (or root itself, if it is a file)."""
    if root.is_file():
        candidates = [root]
    elif recursive:
        candidates = []
        for dirpath, dirnames, filenames in os.walk(root):
            # skip hidden directories (.git, .cache, ...)
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            candidates.extend(Path(dirpath) / f for f in sorted(filenames))
    else:
        candidates = sorted(p for p in root.iterdir() if p.is_file())

    return [
        p for p in candidates
        if not p.name.startswith(".") and p.suffix.lower().lstrip(".") in extensions
    ]


def has_transcript(audio: Path) -> bool:
    txt = audio.with_suffix(".txt")
    return txt.exists() and txt.stat().st_size > 0


def show_transcripts(audio_files: list[Path]) -> None:
    """Print the transcript of every audio file that has one."""
    shown = [a for a in audio_files if has_transcript(a)]
    if not shown:
        print("No transcripts to show.")
        return
    for audio in shown:
        text = audio.with_suffix(".txt").read_text(encoding="utf-8").strip()
        print(f"\n=== {audio} ===")
        print(text or "(empty)")


def write_atomic(path: Path, text: str) -> None:
    """Write to a temp file first, then rename: an interrupted run never leaves
    a partial .txt behind that the next run would treat as done."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


SAMPLE_RATE = 16000  # what Whisper expects


def load_audio(path: Path):
    """Decode any audio format to 16 kHz mono float32 with PyAV.

    faster-whisper's own decoder calls av.open(..., metadata_errors=...),
    which PyAV >= 15 no longer accepts, so we decode ourselves and hand the
    samples over as an array."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush buffered samples
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise RuntimeError("no audio stream found")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def resolved_device(model) -> str:
    """The device CTranslate2 actually picked for device='auto'."""
    device = getattr(model.model, "device", None)
    if device is None:  # fallback: 'auto' means CUDA if a GPU is visible
        import ctranslate2
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    return device


def fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Transcribe audio files and write <name>.txt next to each one.",
    )
    ap.add_argument("path", nargs="?", default=".", type=Path,
                    help="directory (or a single file), default: current directory")
    ap.add_argument("--recursive", "-r", action="store_true",
                    help="also search subdirectories")
    ap.add_argument("--model", "-m", default="large-v3",
                    help="Whisper model: a name (tiny, base, small, medium, large-v3, turbo, ...), "
                         "a Hugging Face repo with a CTranslate2 conversion, or a local path "
                         "(default: large-v3)")
    ap.add_argument("--language", "-l", default="de",
                    help="language code, or 'auto' for automatic detection (default: de)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--compute-type", default="default",
                    help="e.g. int8 (fast on CPU), float16 (GPU), int8_float16 (default: automatic)")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--prompt", default=None,
                    help="initial prompt, e.g. names or technical terms that occur in the audio")
    ap.add_argument("--timestamps", "-t", action="store_true",
                    help="prefix each segment in the .txt with a timestamp")
    ap.add_argument("--ext", default=",".join(DEFAULT_EXTENSIONS),
                    help="comma-separated list of file extensions")
    ap.add_argument("--force", "-f", action="store_true",
                    help="re-transcribe files that already have a transcript")
    ap.add_argument("--dry-run", "-n", action="store_true",
                    help="only list the files that would be transcribed")
    ap.add_argument("--show", "-s", action="store_true",
                    help="print the transcripts (existing and newly created) at the end")
    args = ap.parse_args()

    root = args.path.expanduser()
    if not root.exists():
        print(f"Path does not exist: {root}", file=sys.stderr)
        return 2

    extensions = {e.strip().lower().lstrip(".") for e in args.ext.split(",") if e.strip()}
    audio_files = find_audio(root, args.recursive, extensions)
    pending = [a for a in audio_files if args.force or not has_transcript(a)]

    status = transcribe_all(pending, args)
    if args.show and status != 130:
        show_transcripts(audio_files)
    return status


def transcribe_all(pending: list[Path], args: argparse.Namespace) -> int:
    if not pending:
        print("Nothing to do: all audio files are already transcribed.")
        return 0

    print(f"{len(pending)} file(s) to transcribe.")
    if args.dry_run:
        for p in pending:
            print(f"  {p}")
        return 0

    # imported here so --help and --dry-run work without the dependency
    from faster_whisper import WhisperModel

    print(f"Loading model '{args.model}' ({args.device}) ...", flush=True)
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    if args.device == "auto":
        print(f"Auto-selected device: {resolved_device(model)}", flush=True)

    language = None if args.language == "auto" else args.language
    failed = 0
    for i, audio in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {audio}", flush=True)
        t0 = time.monotonic()
        try:
            segments, info = model.transcribe(
                load_audio(audio),
                language=language,
                beam_size=args.beam_size,
                initial_prompt=args.prompt,
                vad_filter=True,  # skip silence, reduces hallucinations
            )
            lines = []
            for seg in segments:
                text = seg.text.strip()
                if not text:
                    continue
                lines.append(f"[{fmt_ts(seg.start)}] {text}" if args.timestamps else text)
            write_atomic(audio.with_suffix(".txt"), "\n".join(lines) + "\n")
            dt = time.monotonic() - t0
            print(f"    ok: {fmt_ts(info.duration)} of audio in {dt:.1f}s", flush=True)
        except KeyboardInterrupt:
            print("\nAborted.", file=sys.stderr)
            return 130
        except Exception as e:  # one broken file should not stop the rest
            failed += 1
            print(f"    ERROR: {e}", file=sys.stderr, flush=True)

    print(f"Done. {len(pending) - failed} ok, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
