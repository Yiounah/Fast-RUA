"""Align a LIBERO replay to the measured episode clock, independent of video dwell times."""

from __future__ import annotations

import math


def _seconds(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


class EpisodeClock:
    def __init__(self, result, events, tools, launch=None):
        self.total = result.get("seconds")
        self.open_s = result.get("open_s")
        self.launch = launch
        self.requests = []
        for row in events:
            if row.get("kind") == "request" and _seconds(row.get("t")) and _seconds(row.get("seconds")):
                end = row["t"]
                self.requests.append((max(0, end - row["seconds"]), end))
        # robot_call_timing.t is cell-relative, whereas tools.jsonl.t is the
        # episode-relative end of dispatch. Use only the former's duration.
        calls = [row for row in events if row.get("kind") == "robot_call_timing"]
        self.moves = []
        self.intervals = {}
        self.durations = {}
        self.matched = bool(calls) and len(calls) == len(tools) and all(
            c.get("name") == e["name"] and _seconds(c.get("s")) and _seconds(e.get("t"))
            for c, e in zip(calls, tools))
        if self.matched:
            for call, tool in zip(calls, tools):
                self.durations[tool["t"]] = call["s"]
                if tool["step"] > tool["step_before"]:
                    end = tool["t"]
                    interval = (max(0, end - call["s"]), end)
                    self.intervals[tool["step"]] = interval
                    self.moves.append(interval)

    @staticmethod
    def elapsed(intervals, t):
        return round(sum(max(0, min(t, end) - start) for start, end in intervals), 6)

    def summary(self):
        info = {"episode_s": self.total, "open_s": self.open_s}
        if self.requests:
            info["model_requests_s"] = self.elapsed(self.requests, self.total)
        if self.matched:
            info["motion_calls_s"] = self.elapsed(self.moves, self.total)
        if self.launch:
            info["launch"] = self.launch
        return info

    def align(self, ticks, cameras):
        """Use actual tool timestamps. Interpolate only inside a matched motion."""
        previous = 0.0
        for step, event, _, _ in ticks:
            name = event["name"]
            measured = event.get("t")
            source = "tool"
            if name == "start":
                measured, source = 0.0, "start"
            elif name == "end":
                measured, source = self.total, "result"
            elif event.get("step_before", step) < step <= event.get("step", step):
                interval = self.intervals.get(event["step"])
                frame_s = cameras[step].get("wall_s")
                if interval and _seconds(frame_s) and interval[0] <= frame_s <= interval[1]:
                    measured, source = frame_s, "camera"
                elif step < event["step"] and interval:
                    before = event["step_before"]
                    fraction = (step - before) / (event["step"] - before)
                    measured = interval[0] + fraction * (interval[1] - interval[0])
                    source = "interpolated"
                elif step < event["step"]:
                    measured = None
            if not _seconds(measured):
                yield None, "unknown"
                continue
            # result.seconds is rounded to tenths. Never run the clock backwards.
            previous = min(self.total, max(previous, measured))
            yield round(previous, 6), source

    def realtime(self, ticks, times, fps, view):
        """Sample wall time at the video frame rate, keeping the latest observation."""
        if any(t is None for t, _ in times):
            raise ValueError("1x playback requires timestamps for all recorded actions")
        frames = max(1, round(self.total * fps))
        i = 0
        step = 0
        for frame in range(frames):
            now = self.total if frame == frames - 1 else frame / fps
            while i + 1 < len(ticks) and times[i + 1][0] <= now:
                i += 1
                step, event, _, picture = ticks[i]
                # Even a very short tool call can leave a mask or JPEG behind.
                view.update(step, event, picture)
            _, event, _, picture = ticks[i]
            if i == 0:
                event = {"name": "opening" if now < (self.open_s or 0) else "ready"}
            if i == len(ticks) - 2 and event.get("stopped"):
                event = {"name": "end"}
            if i + 1 < len(ticks):
                # The next call can have started without returning its result.
                # Keep the last image until a new mask, JPEG or pose is available.
                upcoming = ticks[i + 1][1]
                end = upcoming.get("t")
                duration = self.durations.get(end)
                if duration and end - duration <= now < end and event is not upcoming:
                    event = dict(name="pending", tool=upcoming["name"], cell=upcoming.get("cell"),
                                 duration=duration)
                    picture = None
            for turn, (start, end) in enumerate(self.requests, 1):
                if start <= now < end and now < self.total:
                    event = {"name": "inference", "turn": turn, "duration": end - start}
                    picture = None
                    break
            yield view.frame(step, event, picture, wall_s=now, source="1x"), 1
