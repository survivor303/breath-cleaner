#!/usr/bin/env python3
"""Automatically reduce breathing in speech recordings with FFmpeg RNNoise.

Created by Muse for survivor303.

Examples:
  ./breath-cleaner.py video.mp4
  ./breath-cleaner.py --preview 30 video.mp4
  ./breath-cleaner.py --strength 70 --preset ambience video.mp4
  ./breath-cleaner.py --recursive --jobs 2 ~/Videos/glasses --output-dir ~/Videos/clean

Originals are never modified. Output is written to a temporary file first
and only moved into place after FFmpeg succeeds, so a failed run cannot
leave a partial file that later runs would mistake for a finished one.

The gate uses an 80 ms lookahead (the audio is delayed against its own
sidechain key, then trimmed back), so it is already open when a word
starts instead of eating the quiet onset, and its slow release lets word
endings decay naturally. Presets are deliberately gentle: earlier, harder
settings cut into speech beginnings and endings.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

__version__ = "1.2.1"

MODEL_URL = "https://raw.githubusercontent.com/richardpl/arnndn-models/master/std.rnnn"
MEDIA_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".m4v",
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus",
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
PRESETS = {
    # strength = RNNoise mix. Gate values are deliberately gentle: a low
    # threshold, modest ratio and limited range (maximum attenuation)
    # keep quiet speech onsets and endings intact. Fast attack plus the
    # lookahead opens the gate before a word; slow release closes it
    # well after the word has decayed.
    "ambience": {"strength": 40, "gate_threshold": 0.003, "gate_range": 0.50,
                 "gate_ratio": 1.5},
    "balanced": {"strength": 60, "gate_threshold": 0.005, "gate_range": 0.35,
                 "gate_ratio": 2.0},
    "voice": {"strength": 85, "gate_threshold": 0.010, "gate_range": 0.18,
              "gate_ratio": 3.0},
}
GATE_ATTACK_MS = 3
GATE_RELEASE_MS = 500


@dataclass(frozen=True)
class Job:
    source: Path
    destination: Path


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reduce breathing automatically while preserving as much ambience as possible."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Media files or directories")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: beside each input)")
    parser.add_argument("--suffix", default="_breathclean", help="Output filename suffix")
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    parser.add_argument("--strength", type=int, choices=range(0, 101), metavar="0-100",
                        help="RNNoise strength; overrides the preset")
    parser.add_argument("--no-gate", action="store_true", help="Disable the gentle expander/gate")
    parser.add_argument("--lookahead-ms", type=int, choices=range(0, 501), default=80,
                        metavar="0-500",
                        help="Gate lookahead in milliseconds; protects word onsets "
                             "(default: 80, 0 disables)")
    parser.add_argument("--recursive", action="store_true", help="Search input directories recursively")
    parser.add_argument("--jobs", type=positive_int, default=1,
                        help="Files to process in parallel (default: 1)")
    parser.add_argument("--preview", type=positive_float, metavar="SECONDS",
                        help="Process only the first SECONDS, for a quick listening test")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--no-preserve-timestamps", action="store_true",
                        help="Give outputs the current time instead of copying "
                             "the original file's timestamps (default: copy)")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without processing")
    parser.add_argument("--model", type=Path, help="Path to an FFmpeg arnndn .rnnn model")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args()


def collect_jobs(inputs: list[Path], recursive: bool, output_dir: Path | None,
                 suffix: str) -> list[Job]:
    """Collect inputs, preserving directory structure under --output-dir.

    Files found by scanning a directory whose name already ends with the
    output suffix are skipped, so re-running on the same folder does not
    clean its own output again. Explicitly named files are always kept.
    """
    jobs: list[Job] = []
    seen_sources: set[Path] = set()

    def add(source: Path, relative_dir: Path) -> None:
        resolved = source.resolve()
        if resolved in seen_sources:
            return
        seen_sources.add(resolved)
        if output_dir:
            directory = output_dir.expanduser() / relative_dir
        else:
            directory = source.parent
        jobs.append(Job(source, directory / f"{source.stem}{suffix}{source.suffix}"))

    for item in inputs:
        item = item.expanduser()
        if item.is_file():
            add(item, Path())
        elif item.is_dir():
            pattern = "**/*" if recursive else "*"
            for path in sorted(item.glob(pattern)):
                if not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS:
                    continue
                if suffix and path.stem.endswith(suffix):
                    continue
                add(path, path.parent.relative_to(item))
        else:
            print(f"Warning: not found, skipping: {item}", file=sys.stderr)

    # Two different inputs must never write to the same output.
    destinations: dict[Path, Path] = {}
    unique: list[Job] = []
    for job in jobs:
        key = job.destination.resolve()
        if key in destinations:
            print(f"Warning: {job.source} would overwrite the output of "
                  f"{destinations[key]}, skipping", file=sys.stderr)
            continue
        destinations[key] = job.source
        unique.append(job)
    return unique


def ensure_model(explicit: Path | None, dry_run: bool) -> Path:
    if explicit:
        model = explicit.expanduser()
        if not model.is_file() and not dry_run:
            raise SystemExit(f"Model not found: {model}")
        return model.resolve()

    bundled = Path(__file__).resolve().with_name("std.rnnn")
    if bundled.is_file():
        return bundled

    cache = Path.home() / ".cache" / "breath-cleaner" / "std.rnnn"
    if not cache.is_file() and not dry_run:
        cache.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading RNNoise model to {cache} ...")
        urllib.request.urlretrieve(MODEL_URL, cache)
    return cache


def check_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("FFmpeg was not found. Install it first, for example: sudo apt install ffmpeg")
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True, text=True,
    )
    if " arnndn " not in result.stdout:
        raise SystemExit(
            "This FFmpeg build has no arnndn (RNNoise) filter, so breathing "
            "reduction cannot run. On Kubuntu the distribution FFmpeg "
            "(sudo apt install ffmpeg) includes it."
        )


def filter_graph(model: Path, strength: int, preset: dict, use_gate: bool,
                 lookahead_ms: int) -> str:
    """Build an FFmpeg filter_complex graph ending in the [aout] label."""
    # Escape characters that are special inside an FFmpeg filter argument.
    model_arg = str(model).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    graph = [
        f"[0:a:0]aresample=48000,arnndn=m='{model_arg}':mix={strength / 100:.2f}[denoised]"
    ]
    if not use_gate:
        graph.append("[denoised]alimiter=limit=0.95[aout]")
    elif lookahead_ms > 0:
        # Delay the main signal against its own sidechain key: the gate
        # sees each word lookahead_ms before it arrives, so quiet onsets
        # are not attenuated while the gate is still opening. The delay
        # is trimmed back off afterwards, keeping audio in sync; apad
        # flushes the final lookahead_ms of audio through the delay.
        delay_s = lookahead_ms / 1000
        graph.append("[denoised]asplit=2[main][key]")
        graph.append(
            f"[main]apad=pad_dur={delay_s:.3f},adelay=delays={lookahead_ms}:all=1[delayed]"
        )
        # The gate stops when its sidechain ends, so pad the key too or
        # the delayed tail would be truncated.
        graph.append(f"[key]apad=pad_dur={delay_s:.3f}[keypad]")
        graph.append(
            "[delayed][keypad]sidechaingate="
            f"threshold={preset['gate_threshold']}:"
            f"ratio={preset['gate_ratio']}:"
            f"range={preset['gate_range']}:"
            f"attack={GATE_ATTACK_MS}:release={GATE_RELEASE_MS}:"
            "detection=peak:link=maximum,"
            f"atrim=start={delay_s:.3f},asetpts=PTS-STARTPTS,"
            "alimiter=limit=0.95[aout]"
        )
    else:
        graph.append(
            "[denoised]agate="
            f"threshold={preset['gate_threshold']}:"
            f"ratio={preset['gate_ratio']}:"
            f"range={preset['gate_range']}:"
            f"attack={GATE_ATTACK_MS}:release={GATE_RELEASE_MS}:detection=peak,"
            "alimiter=limit=0.95[aout]"
        )
    return ";".join(graph)


def build_command(job: Job, temp_output: Path, graph: str,
                  preview: float | None) -> list[str]:
    source, suffix = job.source, job.source.suffix.lower()
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(source)]
    if preview:
        command += ["-t", f"{preview:g}"]
    command += ["-filter_complex", graph]

    if suffix in VIDEO_EXTENSIONS:
        command += ["-map", "0:v?", "-map", "[aout]"]
        # Subtitle copy is only reliable in Matroska; other containers
        # often reject copied subtitle codecs and fail the whole file.
        if suffix == ".mkv":
            command += ["-map", "0:s?", "-c:s", "copy"]
        command += ["-c:v", "copy"]
        if suffix == ".webm":
            command += ["-c:a", "libopus", "-b:a", "192k"]
        else:
            command += ["-c:a", "aac", "-b:a", "256k"]
        if suffix in {".mp4", ".mov", ".m4v"}:
            command += ["-movflags", "+faststart"]
    else:
        command += ["-map", "[aout]"]
        if suffix == ".wav":
            command += ["-c:a", "pcm_s24le"]
        elif suffix == ".flac":
            command += ["-c:a", "flac"]
        elif suffix == ".mp3":
            command += ["-c:a", "libmp3lame", "-b:a", "320k"]
        elif suffix in {".ogg", ".opus"}:
            command += ["-c:a", "libopus", "-b:a", "192k"]
        else:
            command += ["-c:a", "aac", "-b:a", "256k"]

    command += ["-map_metadata", "0", "-map_chapters", "0", str(temp_output)]
    return command


def copy_timestamps(source_stat: os.stat_result, destination: Path) -> None:
    """Give the copy the original's access and modification times."""
    os.utime(destination, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))


def process(job: Job, graph: str, overwrite: bool, dry_run: bool,
            preview: float | None, preserve_timestamps: bool, label: str) -> bool:
    source, destination = job.source, job.destination
    # Capture before FFmpeg reads the file, which may update its atime.
    source_stat = source.stat()
    if destination.exists() and not overwrite and not dry_run:
        # Still fix the stamp, so outputs from older versions line up
        # with their originals without reprocessing.
        if preserve_timestamps:
            copy_timestamps(source_stat, destination)
        print(f"{label} Skip existing: {destination}")
        return True

    # Write beside the destination under a temporary name, then rename.
    # The suffix stays last so FFmpeg still picks the right muxer.
    temp_output = destination.with_name(
        f".{destination.stem}.tmp{os.getpid()}-{abs(hash(str(source))) % 10**8}{destination.suffix}"
    )
    command = build_command(job, temp_output, graph, preview)
    print(f"{label} {source} -> {destination}")
    if dry_run:
        print(" ".join(command))
        return True

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(command)
        if result.returncode != 0 or not temp_output.is_file():
            print(f"{label} Failed: {source}", file=sys.stderr)
            return False
        os.replace(temp_output, destination)
        if preserve_timestamps:
            copy_timestamps(source_stat, destination)
        return True
    finally:
        temp_output.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    check_ffmpeg()

    jobs = collect_jobs(args.inputs, args.recursive, args.output_dir, args.suffix)
    if not jobs:
        raise SystemExit("No supported media files found.")

    usable: list[Job] = []
    for job in jobs:
        if job.destination.resolve() == job.source.resolve():
            print(f"Refusing to overwrite input: {job.source}", file=sys.stderr)
        else:
            usable.append(job)
    if not usable:
        raise SystemExit("Nothing to do.")

    preset = PRESETS[args.preset]
    strength = args.strength if args.strength is not None else preset["strength"]
    model = ensure_model(args.model, args.dry_run)
    graph = filter_graph(model, strength, preset, not args.no_gate, args.lookahead_ms)

    print(f"Preset: {args.preset}, RNNoise strength: {strength}%, "
          f"gate: {'off' if args.no_gate else f'on (lookahead {args.lookahead_ms} ms)'}"
          + (f", preview: first {args.preview:g} s" if args.preview else ""))
    total = len(usable)
    labelled = [(job, f"[{index}/{total}]") for index, job in enumerate(usable, 1)]

    if args.jobs > 1 and not args.dry_run:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(
                lambda item: process(item[0], graph, args.overwrite,
                                     args.dry_run, args.preview,
                                     not args.no_preserve_timestamps, item[1]),
                labelled,
            ))
    else:
        results = [
            process(job, graph, args.overwrite, args.dry_run, args.preview,
                    not args.no_preserve_timestamps, label)
            for job, label in labelled
        ]

    successes = sum(results)
    print(f"Done: {successes}/{total}")
    return 0 if successes == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
