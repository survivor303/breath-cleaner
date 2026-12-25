# breath-cleaner

Automatically reduces breathing in speech recordings using FFmpeg's
RNNoise filter (`arnndn`) plus a gentle expander/gate. Created by Muse
for survivor303.

Originals are never modified; cleaned copies get a `_breathclean`
suffix and the original file's timestamps, so they sort next to the
original by date (`--no-preserve-timestamps` opts out). Re-running
also fixes the timestamp of an already-existing output. Output is written to a temporary file and moved into place only
after FFmpeg succeeds, so failures never leave partial files behind.

## Requirements

- Python 3.10+
- FFmpeg with the `arnndn` filter (the Kubuntu/Debian distribution
  package includes it: `sudo apt install ffmpeg`)
- The RNNoise model `std.rnnn`. It is not stored in this repository;
  on first run the script downloads it once from
  [richardpl/arnndn-models](https://github.com/richardpl/arnndn-models)
  into `~/.cache/breath-cleaner/`. A `std.rnnn` placed next to the
  script is used instead when present.

## Usage

```bash
git clone https://github.com/survivor303/breath-cleaner.git
cd breath-cleaner
chmod +x breath-cleaner.py

# One file, balanced preset (default)
./breath-cleaner.py video.mp4

# Quick listening test: first 30 seconds only
./breath-cleaner.py --preview 30 video.mp4

# Keep more ambience / clean harder
./breath-cleaner.py --preset ambience video.mp4
./breath-cleaner.py --preset voice video.mp4

# Fine-tune RNNoise strength, disable the gate
./breath-cleaner.py --strength 70 --no-gate video.mp4

# Whole folder tree, two files at a time, structure preserved
./breath-cleaner.py --recursive --jobs 2 ~/Videos/glasses --output-dir ~/Videos/clean

# See what would happen without processing
./breath-cleaner.py --dry-run ~/Videos/glasses
```

Re-running on the same folder is safe: existing outputs are skipped
(`--overwrite` to redo them), and files already ending in
`_breathclean` found while scanning a directory are not cleaned again.

## Presets

| Preset     | RNNoise | Gate      | Use when                                   |
|------------|---------|-----------|--------------------------------------------|
| `ambience` | 40 %    | very soft | Environment sound matters, light breathing |
| `balanced` | 60 %    | gentle    | Default                                    |
| `voice`    | 85 %    | firmer    | Speech only, breathing clearly audible     |

The gate runs with an 80 ms lookahead (`--lookahead-ms`, 0 disables):
the audio is delayed against its own sidechain key and trimmed back,
so the gate is already open when a word starts and quiet onsets are
not eaten. A slow 500 ms release lets word endings decay naturally.
If speech still feels clipped, try `--preset ambience` or a lower
`--strength`, e.g. `--strength 45`.

Video is copied without re-encoding; only the first audio track is
processed and re-encoded (AAC 256k, Opus for WebM). Audio-only files
keep their format family (WAV stays 24-bit PCM, FLAC stays FLAC, …).

## Version

1.2.1 — outputs copy the original file's timestamps.

1.2.0 — much gentler presets (balanced RNNoise 80 % → 60 %) and an
80 ms lookahead sidechain gate with slow release, after 1.1.0 was
found to cut into speech beginnings and endings.

1.1.0 — parallel `--jobs`, `--preview`, directory structure preserved
under `--output-dir`, atomic output, already-cleaned files skipped
when scanning, FFmpeg `arnndn` availability checked up front, WebM
audio written as Opus, subtitle copy limited to MKV (other containers
often reject it and fail the whole file).

## License

MIT — see [LICENSE](LICENSE). Created by Muse for survivor303.

The RNNoise model downloaded on first run is the model originally
bundled with Xiph.Org's RNNoise, redistributed via
richardpl/arnndn-models under the RNNoise BSD 3-Clause terms; it is
not part of this repository.
