"""Builds the video: segment 1 = slide 1, segment 2 = intro clip, segment k >= 3 = slide k - 1.

python assemble.py PNG_DIR AUDIO_DIR INTRO.mp4 OUT.mp4 [--gap 0.6]
AUDIO_DIR holds slide-01.mp3 ... from cut_by_slides.py (one per narration segment).
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import tempfile

FPS, SR = 30, 48000
V = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-preset", "medium", "-crf", "18"]
A = ["-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2"]


def dur(p: pathlib.Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def run(cmd: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *cmd], check=True)


def still(png: pathlib.Path, mp3: pathlib.Path, gap: float, out: pathlib.Path) -> None:
    d = dur(mp3) + gap
    run(["-loop", "1", "-framerate", str(FPS), "-i", str(png), "-i", str(mp3),
         "-filter_complex", f"[0:v]scale=1920:1080:flags=lanczos,setsar=1[v];[1:a]apad,atrim=0:{d:.3f}[a]",
         "-map", "[v]", "-map", "[a]",
         "-t", f"{d:.3f}", *V, "-tune", "stillimage", "-g", str(FPS * 10), *A, str(out)])


def intro(clip: pathlib.Path, mp3: pathlib.Path, gap: float, out: pathlib.Path) -> None:
    lead = 0.4
    d = max(dur(mp3) + gap + lead, dur(clip))
    slow = min(d / dur(clip), 1.5)
    hold = max(0.0, d - dur(clip) * slow)
    v = (f"[0:v]setpts={slow:.4f}*PTS,scale=1920:1080:flags=lanczos,fps={FPS},setsar=1,"
         f"tpad=stop_mode=clone:stop_duration={hold + 0.1:.3f},trim=0:{d:.3f},fade=t=in:st=0:d=0.4[v]")
    a = (f"[0:a]aresample={SR},atempo={1 / slow:.4f},volume=0.35,apad,atrim=0:{d:.3f},"
         f"afade=t=out:st={max(0.0, d - 1.0):.3f}:d=1[bg];"
         f"[1:a]aresample={SR},adelay={int(lead * 1000)}:all=1,apad,atrim=0:{d:.3f}[vo];"
         f"[bg][vo]amix=inputs=2:duration=first:normalize=0[a]")
    run(["-i", str(clip), "-i", str(mp3), "-filter_complex", f"{v};{a}", "-map", "[v]", "-map", "[a]",
         "-t", f"{d:.3f}", *V, *A, str(out)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("png")
    ap.add_argument("audio")
    ap.add_argument("intro")
    ap.add_argument("out")
    ap.add_argument("--gap", type=float, default=0.6)
    a = ap.parse_args()
    pngs = sorted(pathlib.Path(a.png).glob("slide-*.png"))
    mp3s = sorted(pathlib.Path(a.audio).glob("slide-*.mp3"))
    if len(mp3s) != len(pngs) + 1:
        raise SystemExit(f"{len(mp3s)} narration pieces for {len(pngs)} slides + intro: they must differ by one")
    with tempfile.TemporaryDirectory() as tmp:
        t = pathlib.Path(tmp)
        parts = []
        for k, mp3 in enumerate(mp3s, start=1):
            seg = t / f"seg-{k:02d}.mp4"
            if k == 2:
                intro(pathlib.Path(a.intro), mp3, a.gap, seg)
            else:
                still(pngs[0 if k == 1 else k - 2], mp3, a.gap, seg)
            parts.append(seg)
            print(f"segment {k:02d}: {dur(seg):5.1f} s")
        lst = t / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        tmp_out = t / "out.mp4"
        run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(tmp_out)])
        shutil.copyfile(tmp_out, a.out)
    print(f"{a.out}: {dur(pathlib.Path(a.out)):.1f} s")


if __name__ == "__main__":
    main()
