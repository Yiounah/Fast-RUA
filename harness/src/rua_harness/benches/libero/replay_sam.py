"""Supplement tool masks with fresh, replay-only text segmentation during motion."""

from __future__ import annotations

import base64
import json
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ...vision.sam3_client import Sam3Client, Sam3Error
from .protocol import CAMERAS


def _schedule(events, steps):
    # Never transfer point / box prompts or pixels between camera poses. Only
    # reuse semantic queries, starting on the first step AFTER each tool call.
    prompts = defaultdict(list)
    for e in events:
        if e.get("error") or e["name"] not in ("find", "measure"):
            continue
        texts = [e.get("text")] + [(m.get("prompt") or {}).get("text") for m in e.get("masks", [])]
        prompts[e["step"]].extend(t for t in texts if t)
    recent = {}
    for step in range(1, steps + 1):
        for label in prompts[step - 1]:
            recent.pop(label, None)
            recent[label] = None
        if recent:
            yield step, list(recent)[-3:]


def _packed(label, segment):
    ok, buf = cv2.imencode(".png", segment.mask.astype(np.uint8) * 255)
    if not ok:
        raise ValueError("could not encode SAM3 mask")
    return dict(label=label, score=round(segment.score, 3), box=segment.box,
                png=base64.b64encode(buf).decode("ascii"))


def supplement(directory: Path, events: list, steps: int, url: str | None):
    """Return compressed per-step masks, including explicit empty detections.

    Cache the completed pass so re-encoding the same record is possible offline.
    A failed service must not prevent replay of the tool outputs we already have.
    """
    path = directory / "segments.jsonl"
    schedule = dict(_schedule(events, steps))
    if not schedule:
        return {}, "no text prompts"
    if path.exists():
        try:
            rows = {r["step"]: r for r in map(json.loads, path.read_text().splitlines())}
            if ({s: r["prompts"] for s, r in rows.items()} == schedule
                    and all(isinstance(r.get(cam), list) for r in rows.values() for cam in CAMERAS)):
                return rows, "cache"
        except (ValueError, KeyError, TypeError, OSError):
            pass
    if not url:
        return {}, "offline"
    rows = {}
    try:
        with Sam3Client(url, timeout_s=8) as client:
            for step, prompts in schedule.items():
                row = dict(step=step, prompts=prompts)
                for cam in CAMERAS:
                    path_rgb = directory / "frames" / f"{step:06d}_{cam}.png"
                    rgb = cv2.cvtColor(cv2.imread(str(path_rgb)), cv2.COLOR_BGR2RGB)
                    row[cam] = [_packed(text, item) for text in prompts for item in
                                client.segment(rgb, text=text, min_score=0.25, max_masks=5)]
                rows[step] = row
        temp = path.with_suffix(".tmp")
        with temp.open("w") as stream:
            for row in rows.values():
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        temp.replace(path)
    except (Sam3Error, OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        logging.getLogger(__name__).warning("Replay SAM3 interrupted after %d steps: %s", len(rows), exc)
        return rows, "interrupted"
    return rows, "complete"
