# TAB-Video-to-PDF

> v0.1.0.dev0

Reads the TAB sheet music scrolling across a YouTube guitar-cover video and redraws it as a clean PDF score.

| Score in the video (input) | Generated PDF (output) |
| --- | --- |
| ![Score in the video](docs/original.png) | ![Generated PDF](docs/output.png) |

## How it works

1. Downloads the video with `yt-dlp` (or takes a local video file)
2. Finds the score area on screen and captures a frame every time the score turns a page or scrolls
3. Reads fret numbers on each TAB string with OCR (`RapidOCR`) and recognizes chord names, BPM, and techniques (H, P, …)
4. Traces the remaining symbols (rhythm stems, ties, rests, …) as vector shapes from the original
5. Stitches overlapping pages together, re-lays out the bars, and writes a PDF

The original video title and uploader are printed under the PDF title as the source.

## Install

Requires [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html).
FFmpeg is needed to download from YouTube (not for local video files) and is not bundled with this project.

```sh
brew install ffmpeg        # macOS
winget install ffmpeg      # Windows
```

```sh
git clone <this repo>
cd TAB-Video-to-PDF
uv sync
```

## Usage

### GUI

```sh
uv run python src/gui.py
```

- Paste a YouTube URL (or pick a video file with `Browse…`) and click `Create score`.
- If one video plays several parts one after another, split it with `+ Add section`. Pick a name (Lead Guitar, Backing Guitar, …) from the list or type your own, and enter times as minutes and seconds.
- The PDF opens automatically when it's done.

### Command line

```sh
uv run python src/main.py "https://www.youtube.com/watch?v=..."
```

| Option | Description |
| --- | --- |
| `--sections "lead=0:00-4:54,backing=4:54-"` | Make a separate PDF per time range. An empty end means until the end of the video |
| `--layout score` | Put all sections into one PDF as a full score, bars aligned |
| `--parts 2 --part 1` | When a system shows two TABs at once, which one to use |
| `--title "..."` | PDF title (default: video title) |
| `--no-audio` | Download video only |

Section name aliases: `lead`, `rhythm`, `backing`, `solo`, `acoustic`, `bass` (any other name is used as written).

Output goes to `scores/<video id>/` (`score.pdf`, `score_LeadGuitar.pdf`, …).
Re-running on a video that was already captured skips the download and capture steps and only redoes recognition.

## Known limitations

- Only layouts where the score stays in the same place for the whole video are supported.
- Scores that scroll continuously without ever pausing are not captured.
- Standard notation is not included in the PDF; only the TAB is redrawn.
- Strum marks (`/`, `x`) are copied as shapes, not expanded into chord fret numbers.
- Recognition can be wrong — check against the original video.

## Disclaimer

Copyright in the videos and transcriptions belongs to their creators and transcribers.
Use the generated PDFs for personal practice only and do not redistribute them.

## License

The source code is released under the [MIT License](LICENSE).
Prebuilt app packages also bundle third-party software under their own licenses; see `THIRD_PARTY_NOTICES.txt` inside each package. FFmpeg is not bundled — install it separately.
