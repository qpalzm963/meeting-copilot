#!/usr/bin/env python3
"""Generate a synthetic Mandarin audio sample for end-to-end smoke testing.

We use macOS's built-in :command:`say` (voice ``Mei-Jia``) to TTS a short
Mandarin meeting script, then convert the AIFF output to MP3 with
:command:`ffmpeg`. The resulting file is deterministic given fixed input,
so smoke tests can assert on transcription quality without committing
copyrighted audio.

Output formats: ``.aiff`` (no ffmpeg required) or ``.mp3`` (via ffmpeg).

Usage::

    uv run python scripts/synth_audio.py /tmp/synth.mp3
    # or, no ffmpeg dependency:
    uv run python scripts/synth_audio.py /tmp/synth.aiff

Audio length: the default script speaks for ~30-40 seconds at the default
``say`` rate; pass ``--script "..."`` to override.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_SCRIPT = (
    "今天的會議重點如下。"
    "第一，下週五之前要完成登入 API，請小明負責，並且需要在週四之前先寫好單元測試。"
    "第二，七月底之前要完成整體設計稿審查，請小華負責協調設計團隊與工程團隊的時間。"
    "第三，下個月開始要進行整合測試，由整個團隊一起執行，預計需要兩週時間。"
    "第四，行銷素材的截止日期還在等待確認，先標註為 TBD，等行銷主管回覆後再更新。"
    "第五，下週的工作坊預算需要主管核准後才能執行，預估金額約為三萬元台幣。"
    "以上五項是這次會議的重點，請大家依照負責範圍盡快開始執行。"
)
"""Mandarin meeting script that speaks for ~30-40 seconds at default ``say`` rate."""


def _require_command(cmd: str) -> str:
    """Resolve ``cmd`` on PATH or exit with a helpful error."""
    path = shutil.which(cmd)
    if path is None:
        sys.exit(f"error: required command {cmd!r} not found on PATH")
    return path


def synth_to_aiff(script: str, output: Path) -> None:
    """TTS ``script`` to ``output`` using macOS ``say`` (voice Mei-Jia)."""
    say = _require_command("say")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [say, "-v", "Mei-Jia", "-o", str(output), script],
        check=True,
    )


def aiff_to_mp3(aiff: Path, mp3: Path) -> None:
    """Convert ``aiff`` → ``mp3`` via ffmpeg (overwriting ``mp3``)."""
    ffmpeg = _require_command("ffmpeg")
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(aiff), str(mp3)],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Destination path. Extension determines format: .mp3 (via ffmpeg) or .aiff",
    )
    parser.add_argument(
        "--script",
        default=DEFAULT_SCRIPT,
        help="Mandarin script to synthesise. Defaults to a meeting-shaped sample.",
    )
    args = parser.parse_args()

    output: Path = args.output.expanduser().resolve()
    suffix = output.suffix.lower()

    if suffix == ".aiff":
        synth_to_aiff(args.script, output)
    elif suffix == ".mp3":
        aiff_tmp = output.with_suffix(".aiff")
        synth_to_aiff(args.script, aiff_tmp)
        try:
            aiff_to_mp3(aiff_tmp, output)
        finally:
            aiff_tmp.unlink(missing_ok=True)
    else:
        sys.exit(f"error: unsupported output extension {suffix!r}; use .mp3 or .aiff")

    print(f"wrote {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
