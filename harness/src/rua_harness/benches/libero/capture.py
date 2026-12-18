"""Lossless LIBERO replay frames, keyed by control step (0 is the settled scene).

Render on the simulator's thread, then transfer the two PNGs and camera models via
the existing simulator socket. Only the episode process chooses and writes paths.
"""

from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import protocol as P


def _png(rgb) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", rgb[..., ::-1])
    if not ok:
        raise RuntimeError("Could not encode a replay frame")
    return buf.tobytes()


class FrameBuffer:
    """One motion's frames. Drain in small replies, including on a failed motion."""

    # Only encode independent RGB arrays off-thread. Keep all MuJoCo/EGL work
    # on the thread that owns the renderer. Workers start on first capture.
    _pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="replay-png")

    def __init__(self):
        self.pending = deque()
        self.error = None

    def capture(self, sim) -> None:
        if self.error:
            return
        try:
            captured_at = time.time()
            images = {}
            for cam in P.CAMERAS:
                if len(self.pending) >= 4:
                    self.pending[-4]["images"][cam].result()  # bound uncompressed frames in flight
                if sim.calibrated_cameras is None:
                    rgb = sim.picture(cam)[::-1]
                else:
                    rgb = sim.calibrated_cameras.scene(cam).render().copy()
                images[cam] = self._pool.submit(_png, rgb)
            self.pending.append({
                "captured_at": captured_at,
                "step": sim.steps, "tcp": sim.tcp()[:3, 3].tolist(), "width": sim.finger_width(), "images": images,
                "cameras": {cam: sim.camera(cam) for cam in P.CAMERAS},
            })
        except Exception as exc:  # noqa: BLE001 - a recording failure must not stop the robot
            self.error = f"step {sim.steps}: {type(exc).__name__}: {exc}"

    def take(self) -> dict:
        frames = []
        for _ in range(min(12, len(self.pending))):
            frame = self.pending.popleft()
            try:
                frame["images"] = {cam: future.result() for cam, future in frame["images"].items()}
            except Exception as exc:  # deliver the complete prefix even if one encoder failed
                self.error = f"step {frame['step']}: {type(exc).__name__}: {exc}"
                self.pending.clear()
                break
            frames.append(frame)
        return {"frames": frames, "more": bool(self.pending), "capture_error": self.error}


def save_frames(server, directory: Path, *, start: bool, t0: float | None = None) -> None:
    """Write camera-to-arm OpenGL poses and the grip point in top-left-origin pixels."""
    from ...vision.cameras import Camera

    frames_dir = directory / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    with (directory / "cameras.jsonl").open("w" if start else "a", encoding="utf-8") as stream:
        while True:
            reply = server.call("replay", start=start)
            start = False
            for frame in reply["frames"]:
                step = int(frame["step"])
                captured_at = frame.pop("captured_at", None)
                if captured_at is not None and t0 is not None:
                    frame["wall_s"] = round(captured_at - t0, 6)
                images = frame.pop("images")
                frame["tcp_px"] = {}
                for cam in P.CAMERAS:
                    params = frame["cameras"][cam]
                    frame["tcp_px"][cam] = Camera(cam, **params).pixel(frame["tcp"])
                    for key in ("pose", "k"):
                        if key in params:
                            params[key] = params[key].tolist()
                    (frames_dir / f"{step:06d}_{cam}.png").write_bytes(images[cam])
                stream.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            if not reply["more"]:
                if reply["capture_error"]:
                    raise RuntimeError(reply["capture_error"])
                return
