"""Encode one captured LIBERO episode, without importing the simulator or policy.

    python -m rua_harness.benches.libero.replay RECORD [--sam-url http://127.0.0.1:18300]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .protocol import STEP_S
from .replay_clock import EpisodeClock
from .replay_sam import supplement
from .replay_view import ReplayView, SIZE

FPS = round(1 / STEP_S)


def _read(path):
    return list(map(json.loads, path.read_text().splitlines())) if path.exists() else []


def timeline(events, steps):
    """Keep control steps at their native cadence. Dwell on observations, in call order."""
    step = 0
    yield 0, {"name": "start"}, 12, None
    for e in events:
        before, end = e["step_before"], e["step"]
        if not step <= before <= end <= steps:
            raise ValueError(f"out of order replay event at {before}..{end}, expected {step}..{steps}")
        for s in range(step + 1, before + 1):
            yield s, {"name": "motion"}, 1, None
        for s in range(before + 1, end + 1):
            yield s, e, 1, None
        step = end
        if end == before or e.get("error"):
            hold = {"look": 28, "find": 21, "measure": 22, "task": 8, "to_world": 12,
                    "to_pixel": 12, "depth": 20}.get(e["name"], 12)
            for picture in e.get("pictures") or [None]:
                yield step, e, hold, picture
    for s in range(step + 1, steps + 1):
        yield s, {"name": "motion"}, 1, None
    yield steps, {"name": "end"}, 36, None


def _encode(dest, frames):
    """Publish only after FFmpeg has flushed a complete, seekable H.264 file."""
    w, h = SIZE
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        tmp = Path(scratch) / dest.name
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{w}x{h}", "-framerate", str(FPS), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                for image, count in frames:
                    data = image.tobytes()
                    for _ in range(count):
                        proc.stdin.write(data)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")
        tmp.replace(dest)


def render(record: Path, *, sam_url: str | None = None, realtime: bool = False) -> Path:
    root = Path(record)
    folder = root / "replay"
    result = json.loads((root / "result.json").read_text())
    steps = result["step"]
    cameras = _read(folder / "cameras.jsonl")
    if [row["step"] for row in cameras] != list(range(steps + 1)):
        raise ValueError(f"expected steps 0..{steps} in {folder}/cameras.jsonl, found {len(cameras)} frames")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("LIBERO replay needs ffmpeg with libx264 on PATH")
    events = _read(folder / "tools.jsonl")
    states = {row["step"]: row for row in _read(root / "states.jsonl")}
    ticks = list(timeline(events, steps))
    dest = root / ("replay_realtime.mp4" if realtime else "replay.mp4")
    print(f"[replay] {steps + 1} frames per camera, {len(events)} tool calls. Rendering {dest}",
          file=sys.stderr, flush=True)
    clock = None
    if result.get("seconds"):
        launch = folder / "launch.json"
        clock = EpisodeClock(result, _read(root / "events.jsonl"), events,
                             json.loads(launch.read_text()) if launch.exists() else None)
    elif realtime:
        raise ValueError("1x playback requires a measured episode duration")
    times = list(clock.align(ticks, cameras)) if clock else [(None, "unknown")] * len(ticks)
    if os.getenv("RUA_HARNESS_REPLAY_SAM", "1").lower() in ("0", "no", "false", "off"):
        segments, status = {}, "disabled"
    else:
        segments, status = supplement(folder, events, steps, sam_url)

    view = ReplayView(root, result, cameras, states, segments, clock)
    if realtime:
        _encode(dest, clock.realtime(ticks, times, FPS, view))
        return dest
    _encode(dest, ((view.frame(step, event, picture, wall_s=t, source=source), n)
                   for (step, event, n, picture), (t, source) in zip(ticks, times)))
    index = []
    count = 0
    for (step, event, n, picture), (t, source) in zip(ticks, times):
        index.append(dict(frame=count, count=n, step=step, tool=event["name"], cell=event.get("cell"),
                          picture=picture, wall_s=t, wall_source=source))
        count += n
    meta = dict(fps=FPS, size=SIZE, frames=count, steps=steps, tool_calls=len(events), sam3=status,
                segmented_steps=len(segments), timeline=index)
    if clock:
        meta["wall_clock"] = clock.summary()
    (folder / "timeline.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--sam-url", help="compute missing replay segmentations (default: use existing cache only)")
    parser.add_argument("--realtime", action="store_true", help="write replay_realtime.mp4 at 1x episode wall time")
    args = parser.parse_args()
    print(render(args.record, sam_url=args.sam_url, realtime=args.realtime))
