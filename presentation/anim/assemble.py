"""Join the rendered scenes into one video, each with its own narration piece.

Each scene clip is as long as its narration + GAP (see kit.py), so every audio piece is padded
with silence and cut to exactly its clip's length; sync can't drift from one slide to the next.

    uv run python assemble.py [--res 1080p30] [--out ../build/quantum-chsh-ru-v2.mp4]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"
SCENES = ["S01Title", "S02BitQubit", "S03Entangled", "S04Game", "S05Classical", "S06Quantum",
          "S07RealRun", "S08Meaning", "S09Why", "S10Next"]


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--res", default="1080p30", help="manim quality folder, e.g. 1080p30 or 480p15")
    ap.add_argument("--out", type=Path, default=BUILD / "quantum-chsh-ru-v2.mp4")
    args = ap.parse_args()

    videos = [BUILD / "manim" / "videos" / "scenes" / args.res / f"{s}.mp4" for s in SCENES]
    audios = [BUILD / "slides-audio" / f"slide-{i:02d}.mp3" for i in range(1, len(SCENES) + 1)]
    missing = [str(p) for p in videos + audios if not p.exists()]
    if missing:
        print("missing:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1

    cmd = ["ffmpeg", "-v", "error", "-y"]
    for v, a in zip(videos, audios):
        cmd += ["-i", str(v), "-i", str(a)]
    parts, pairs = [], []
    for i, v in enumerate(videos):
        d = duration(v)
        parts.append(f"[{2 * i + 1}:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=end={d:.4f},"
                     f"asetpts=N/SR/TB[a{i}]")
        pairs.append(f"[{2 * i}:v][a{i}]")
    graph = ";".join(parts) + ";" + "".join(pairs) + f"concat=n={len(videos)}:v=1:a=1[v][a]"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp" + args.out.suffix)
    cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
            "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(tmp)]
    try:
        subprocess.run(cmd, check=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(args.out)
    print(f"{args.out}  {duration(args.out):.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
