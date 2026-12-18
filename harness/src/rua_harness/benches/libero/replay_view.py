"""Compose the two synchronized views and the actual model-facing observation."""

from __future__ import annotations

import base64
import logging
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ...vision import overlay
from ...vision.cameras import Camera
from .protocol import CAMERAS, STEP_S

SIZE = (1600, 900)
BG, PANEL, LINE = "#0a111d", "#131f30", "#2b3e54"
WHITE, MUTED, MINT, GOLD, RED = "#f1f6ff", "#a5b8ce", "#50eed2", "#ffc96e", "#ff8986"
COLORS = [MINT, GOLD, "#c69aff", "#ff879c", "#77b9ff", "#bcea78"]
DARK = "#06101b"
BLUE = "#88bfff"


@lru_cache(None)
def _font(size, face):
    try:
        return ImageFont.truetype(f"DejaVuSans{face}.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _text(draw, x, y, text, size=18, fill=WHITE, face="", width=None, anchor="lm"):
    font = _font(size, face)
    text = " ".join(str(text).split())
    if width and font.getlength(text) > width:
        text = text[:width // 4]
        while text and font.getlength(text + "…") > width:
            text = text[:-1]
        text += "…"
    draw.text((x, y), text, font=font, fill=fill, anchor=anchor)


def _vec(xyz, precision=3):
    return "   ".join(f"{x:.{precision}f}" for x in xyz) if xyz is not None else "—"


def _details(e):
    name, cam = e["name"], e.get("cam", "")
    if e.get("error"):
        return "Tool error", e["error"]
    if name == "find":
        what = e.get("text") or ("box" if e.get("box") else "point prompt")
        return f"{cam}    /    {what}", f"SAM3 returned {len(e.get('masks', []))} masks"
    if name == "measure":
        if not e.get("found"):
            return f"{e.get('label', 'Object')}    /    not found", e.get("why_missing") or ""
        return f"{e['label']}    /    center (m)    {_vec(e['center'])}", f"Size (m)    {_vec(e.get('size'))}"
    if name == "look":
        options = [key for key in ("grid", "tile", "marks", "masks") if e.get(key)]
        options.extend(f"{k} {e[k]}" for k in ("crop", "zoom") if e.get(k) is not None)
        return " + ".join(e.get("cams", [])) + "     " + "   /   ".join(options), (
            e.get("note") or "    ".join(e.get("notes", [])) or "Original observation sent to the model")
    if name in ("to_world", "to_pixel"):
        return f"{cam}    /    pixel    {_vec(e.get('xy'), 1)}    /    {e.get('source') or ''}", (
            "World XYZ (m)    " + _vec(e.get("xyz"), 4))
    if name in ("goto", "arc"):
        xyz = e.get("target", e.get("center"))
        settings = "     ".join(f"{k} {e[k]}" for k in ("pitch", "yaw", "roll", "angle", "grip") if e.get(k) is not None)
        return ("Target" if name == "goto" else "Pivot") + " XYZ (m)    " + _vec(xyz, 4), (
            ("Dry run     " if e.get("dry_run") else "") + settings)
    if name == "gripper":
        return f"Gripper    /    {e.get('opening', '')}", "Finger separation shown below"
    if name == "depth":
        return f"{cam}    /    depth map", "Near to far    /    yellow to violet"
    if name == "camera" and e.get("camera"):
        c = e["camera"]
        return (f"{cam}    /    {c['width']} × {c['height']}    /    focal length {c['focal_px']:.1f} px",
                "Camera position (m)    " + _vec(c.get("position")))
    if name == "state":
        return "End effector XYZ (m)    " + _vec(e.get("at")), "Angles (deg)    " + _vec(e.get("angles"), 1)
    if name == "things":
        return "Measured objects", ", ".join(t["label"] for t in e.get("things", []))
    return cam, ""


def _marker(draw, xy, label, color, dimensions, occupied=None):
    if xy is None:
        return
    x, y = xy
    width, height = dimensions
    if not (0 <= x < width and 0 <= y < height):
        return
    for stroke, ink in [(5, DARK), (2, color)]:
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=ink, width=stroke)
        draw.line((x - 14, y, x + 14, y), ink, stroke)
        draw.line((x, y - 14, x, y + 14), ink, stroke)
    if label:
        font = _font(15, "-Bold")
        w = int(font.getlength(str(label)[:24])) + 12
        if occupied is None:
            occupied = []
        for left, top in [(x + 16, y - 12), (x - w - 16, y - 12), (x - w // 2, y + 16), (x - w // 2, y - 40)]:
            if 0 <= left <= width - w and 0 <= top <= height - 24 and all(
                    left + w < a or left > b or abs(c - top) >= 25 for a, b, c in occupied):
                break
        else:
            left = max(0, min(width - w, x + 16))
            top = min(max(0, y - 12), height - 24)
        occupied.append((left, left + w, top))
        draw.rounded_rectangle((left, top, left + w, top + 24), 4, DARK)
        _text(draw, left + 6, top + 12, str(label)[:24], 15, color, "-Bold")


def _mask_overlay(image, masks, root, colors):
    width, height = image.size
    tags = []
    for m in masks:
        if "path" in m:
            mask = cv2.imread(str(root / m["path"]), cv2.IMREAD_GRAYSCALE)
        else:
            try:
                buf = np.frombuffer(base64.b64decode(m["png"], validate=True), np.uint8)
                mask = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            except (ValueError, KeyError, TypeError, cv2.error):
                continue
        if mask is None:
            continue
        h, w = mask.shape
        label = m.get("label") or "object"
        key = (m.get("prompt") or {}).get("text") or (label if "png" in m else f"#{m['id']}")
        color = colors.setdefault(key, COLORS[len(colors) % len(COLORS)])
        scaled = cv2.resize(mask, image.size, interpolation=cv2.INTER_NEAREST)
        image.paste(color, (0, 0, width, height), Image.fromarray(scaled // 3))
        edge = cv2.morphologyEx(scaled, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        image.paste(color, (0, 0, width, height), Image.fromarray(edge))
        x0, y0, x1, y1 = m["box"]
        title = (f"#{m['id']} " if "id" in m else "") + label[:18]
        if m.get("score") is not None:
            title += f"  {m['score']:.0%}"
        tags.append((round(x0 * width / w), round(y0 * height / h), round((x1 + 1) * width / w) - 1,
                     round((y1 + 1) * height / h) - 1, color, title))

    draw = ImageDraw.Draw(image)
    used = []
    for x0, y0, x1, y1, color, title in tags:
        for x, dx in ((x0, 8), (x1, -8)):
            for y, dy in ((y0, 8), (y1, -8)):
                draw.line((x + dx, y, x, y, x, y + dy), color, 2)
        fs = 16 if width > 500 else 13
        w = round(_font(fs, "-Bold").getlength(title)) + 14
        x = max(0, min(max(2, x0), width - w - 2))
        for y in (y0 - 27, y1 + 4, y0 + 3, y1 - 26, y0 - 54, y1 + 31):
            if 0 <= y <= height - 24 and all(x + w < a or x > b or abs(c - y) >= 25 for a, b, c in used):
                draw.rounded_rectangle((x, y, x + w, y + 23), 4, DARK)
                _text(draw, x + 7, y + 11, title, fs, color, "-Bold")
                used.append((x, x + w, y))
                break
    return used


def _spatial(image, cam, poses, step, event, occupied):
    info = poses[step]["cameras"][cam]
    draw = ImageDraw.Draw(image)

    def scale(point):
        if point is not None:
            return (round((point[0] + .5) * image.width / info["width"] - .5),
                    round((point[1] + .5) * image.height / info["height"] - .5))

    def mark(xy, label="", color=WHITE):
        _marker(draw, scale(xy), label, color, image.size, occupied)

    if cam == "agentview":
        trail = [scale(p["tcp_px"][cam]) for p in poses[max(0, step - 25):step + 1]]
        for a, b in zip(trail, trail[1:]):
            if a and b:
                draw.line((a, b), WHITE, 3)
        mark(poses[step]["tcp_px"][cam], "TCP")
    if event["name"] in ("goto", "arc", "things"):
        camera = Camera(cam, **dict(info, pose=np.array(info["pose"])))
        point = event.get("target", event.get("center"))
        if point is not None:
            mark(camera.pixel(point), "goal" if event["name"] == "goto" else "pivot", RED)
        for thing in event.get("things", []):
            if thing.get("center") is not None:
                mark(camera.pixel(thing["center"]), f"T{thing['id']} {thing['label']}", GOLD)
    if event["name"] == "camera" and event.get("cam") == cam:
        mark(event.get("camera", {}).get("center_px"), "principal point", GOLD)
    if cam in event.get("cams", []) and event.get("crop"):
        x0, y0, x1, y1 = map(float, event["crop"])
        a = scale((min(x0, x1), min(y0, y1)))
        b = scale((max(x0, x1), max(y0, y1)))
        draw.rectangle((a, b), outline=GOLD, width=3)
    if event.get("cam") == cam:
        mark(event.get("xy"), "px", GOLD)
        for i, point in enumerate(event.get("points") or []):
            pos = not event.get("labels") or event["labels"][i]
            mark(point, "+" if pos else "−", MINT if pos else RED)
        if event.get("box"):
            box = event["box"]
            draw.rectangle([scale(box[:2]), scale(box[2:])], outline=WHITE, width=2)
    if event.get("pair") and event["pair"][0] == cam:
        mark(event["pair"][1], "pair", GOLD)
    mark(event.get("pixels", {}).get(cam), f"T{event.get('id')} center", RED)
    for m in event.get("marks", []):
        if m["cam"] == cam:
            mark(m.get("xy"), m.get("label"), GOLD)


class ReplayView:
    def __init__(self, root, result, cameras, states, segments, clock=None):
        self.root, self.result = root, result
        self.clock = clock
        self.poses, self.states, self.segments = cameras, states, segments
        self.step, self.actual, self.colors = None, {}, {}
        self.last_picture = None

    def update(self, step, event, picture):
        if self.step != step:
            self.actual.clear()
            self.step = step
        if picture:
            self.last_picture = (picture, step)
        if event["name"] == "measure" and not event.get("found"):
            self.actual.clear()
        # A look can reference an earlier mask. Keep it in the actual JPEG only.
        for cam in CAMERAS:
            masks = [m for m in event.get("masks", []) if m["step"] == step and m["cam"] == cam]
            if masks or (event["name"] == "find" and event.get("cam") == cam and not event.get("error")):
                self.actual[cam] = masks

    def _camera(self, canvas, cam, x, size, event):
        draw = ImageDraw.Draw(canvas)
        masks = self.actual.get(cam)
        source = "TOOL" if masks is not None else "REPLAY"
        if masks is None:
            masks = self.segments.get(self.step, {}).get(cam)
        _text(draw, x, 120, cam.upper(), 18, WHITE, "-Bold")
        if masks is not None:
            _text(draw, x + size, 120, f"SAM3  /  {source}    {len(masks)}", 16, MINT, "-Bold", anchor="rm")
        file = self.root / "replay/frames" / f"{self.step:06d}_{cam}.png"
        image = Image.open(file).convert("RGB")
        if event.get("grid") and cam in event.get("cams", []):
            grid = overlay.View(np.asarray(image))
            grid.grid()
            image = Image.fromarray(grid.image)
        image = ImageOps.contain(image, (size, size))
        occupied = _mask_overlay(image, masks or [], self.root, self.colors)
        _spatial(image, cam, self.poses, self.step, event, occupied)
        canvas.paste(image, (x + (size - image.width) // 2, 144 + (size - image.height) // 2))

    def _observation(self, canvas, event, picture):
        draw = ImageDraw.Draw(canvas)
        tile = picture and event.get("tile")
        x, width = (742, 826) if tile else (1165, 403)
        if not tile:
            self._camera(canvas, "wrist", 742, 403, event)
        draw.rectangle((x, 144, x + width - 1, 546), fill=PANEL)
        try:
            title, image = self._tool_image(event)
            fitted = ImageOps.contain(image, (width, 403))
        except (OSError, cv2.error) as exc:
            logging.getLogger(__name__).warning("Missing observation at step %d: %s", self.step, exc)
            self.last_picture = None
            _text(draw, x, 120, "Observation unavailable", 18, GOLD, "-Bold")
            return
        _text(draw, x, 120, title, 18, GOLD, "-Bold")
        canvas.paste(fitted, (x + (width - fitted.width) // 2, 144 + (403 - fitted.height) // 2))

    def _tool_image(self, event):
        if self.clock and (event["name"] in ("opening", "ready", "start", "end") or
                           (event["name"] == "inference" and not self.last_picture)):
            return "EPISODE TIMING", self._timing_panel()
        depth = event.get("path") if event["name"] == "depth" else event.get("depth_path")
        if depth:
            cam = event.get("depth_cam") or event["cam"]
            mm = cv2.imread(str(self.root / depth), cv2.IMREAD_UNCHANGED)
            if mm is None or mm.ndim != 2:
                raise OSError(f"invalid depth map {depth}")
            gray = cv2.normalize(mm, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U, mask=(mm > 0).astype(np.uint8))
            colored = cv2.applyColorMap(255 - gray, cv2.COLORMAP_MAGMA)
            colored[mm == 0] = 0
            image = Image.fromarray(colored[:, :, ::-1])
            if event["name"] == "measure":
                _mask_overlay(image, self.actual.get(cam, []), self.root, self.colors)
            xy = event.get("xy") or event.get("pixels", {}).get(cam)
            _marker(ImageDraw.Draw(image), xy, "px" if event.get("xy") else "center", WHITE, image.size)
            title = "DEPTH    /    " + cam
        elif event["name"] == "image" and event.get("cam") in CAMERAS:
            path = f"{self.step:06d}_{event['cam']}.png"
            image = Image.open(self.root / "replay/frames" / path)
            title = "RAW    /    " + event["cam"]
        elif self.last_picture:
            path, when = self.last_picture
            image = Image.open(self.root / path)
            title = f"robot.look()    /    STEP {when:03d}"
        else:
            title = "TOOL MASKS"
            masks = event.get("masks", [])
            cam = masks[0]["cam"] if masks else "agentview"
            image = Image.new("RGB", (403, 403), PANEL)
            if self.actual.get(cam):
                title += "    /    " + cam
                _mask_overlay(image, self.actual[cam], self.root, self.colors)
            elif self.step in self.segments:
                title = "REPLAY MASKS    /    agentview"
                _mask_overlay(image, self.segments[self.step].get("agentview", []), self.root, self.colors)
            else:
                _text(ImageDraw.Draw(image), 201, 202, "No masks in this view", 19, MUTED, anchor="mm")
        return title, image

    def _timing_panel(self):
        image = Image.new("RGB", (403, 403), PANEL)
        draw = ImageDraw.Draw(image)
        totals = self.clock.summary()
        _text(draw, 24, 40, "Wall time", 22, WHITE, "-Bold")
        _text(draw, 378, 40, f"{self.clock.total:.1f} s", 30, MINT, "Mono", anchor="rm")
        draw.line((24, 77, 378, 77), LINE, 2)
        rows = [("Simulator setup", totals["open_s"], BLUE),
                ("Model requests", totals.get("model_requests_s"), GOLD),
                ("Motion calls", totals.get("motion_calls_s"), MINT)]
        if all(t is not None for _, t, _ in rows):
            other = self.clock.total - sum(t for _, t, _ in rows)
            if other >= 0:
                rows.append(("Other tools & overhead", other, MUTED))
        for i, (title, t, color) in enumerate(rows):
            if t is None:
                continue
            y = 111 + i * 42
            draw.ellipse((24, y - 5, 34, y + 5), fill=color)
            _text(draw, 48, y, title, 18, WHITE)
            _text(draw, 378, y, f"{t:.2f} s", 19, color, "Mono", anchor="rm")
        draw.line((24, 273, 378, 273), LINE, 2)
        launch = self.clock.launch
        if launch:
            _text(draw, 24, 299, "FROM SCRIPT START    /    APPROX.", 15, MUTED, "-Bold")
            for y, title, key in [(337, "Evaluation result", "to_result_s"), (374, "First video export", "to_video_s")]:
                _text(draw, 24, y, title, 18)
                _text(draw, 378, y, f"{launch[key]:.1f} s", 19, WHITE, "Mono", anchor="rm")
        else:
            _text(draw, 24, 317, "Time from episode start to verdict.", 18)
            _text(draw, 24, 361, "Excludes model loading and export.", 18, MUTED)
        return image

    def _wall_clock(self, draw, t, source):
        clock = self.clock
        draw.rounded_rectangle((885, 12, 1308, 55), 10, fill=PANEL)
        _text(draw, 903, 34, "WALL TIME", 17, MINT, "-Bold")
        elapsed = ("~" if source == "interpolated" else "") + f"{t:.2f}"
        _text(draw, 1288, 34, f"{elapsed} / {clock.total:.1f} s", 24, WHITE, "Mono", anchor="rm")
        # The full strip represents episode time, including intervals with no control steps.
        def x(value):
            return 32 + round(1535 * max(0, min(1, value / clock.total)))

        draw.rectangle((32, 851, 1567, 858), fill=LINE)
        stages = [("SETUP", BLUE, [(0, clock.open_s or 0)]),
                  ("MODEL", GOLD, clock.requests), ("MOTION", MINT, clock.moves)]
        for i, (label, color, spans) in enumerate(stages):
            for start, end in spans:
                draw.rectangle((x(start), 851, x(end), 858), fill=color)
            if spans:
                left = 365 + 203 * i
                _text(draw, left, 878, label, 15, color, "-Bold")
                _text(draw, left + 88, 878, f"{clock.elapsed(spans, t):.2f} s", 16, WHITE, "Mono")
        draw.rounded_rectangle((x(t) - 3, 846, x(t) + 3, 863), 2, WHITE)
        mode = "1x WALL TIME" if source == "1x" else "TOOL HOLDS"
        note = "    /    ~ estimated step time" if source == "interpolated" else ""
        _text(draw, 1568, 878, mode + note, 16, MUTED, anchor="rm")

    def frame(self, step, event, picture, *, wall_s=None, source=None):
        self.update(step, event, picture)
        canvas = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(canvas)
        data = self.result
        _text(draw, 32, 35, "FAST-RUA", 27, MINT, "-Bold")
        _text(draw, 207, 35, f"LIBERO    /    {data['task']}    /    SEED {data['seed']}", 19, MUTED, "Mono", width=660)
        _text(draw, 32, 76, data.get("instruction", ""), 23, WHITE, width=1500)
        _text(draw, 1568, 35, f"STEP  {step:03d} / {data['step_limit']}", 24, WHITE, "Mono", anchor="rm")
        self._camera(canvas, "agentview", 32, 690, event)
        self._observation(canvas, event, picture)

        draw.rounded_rectangle((742, 567, 1567, 833), radius=14, fill=PANEL)
        name = event["name"]
        title = f"robot.{name}()"
        color = MINT
        line1, line2 = _details(event)
        if name in ("start", "task"):
            title = "Scene ready" if name == "start" else title
            line1 = "External and wrist cameras   /   20 Hz"
            line2 = "TOOL = recorded masks     REPLAY = fresh SAM3 segmentation"
        if name in ("opening", "ready"):
            title = "Opening LIBERO" if name == "opening" else "Preparing the agent"
            color = BLUE
            line1 = "Initial scene preview    /    waiting for the first model request"
            line2 = "Wall time includes setup, model requests, tools and motion."
        if name == "inference":
            title = f"Model request    {event['turn']:02d} / {len(self.clock.requests):02d}"
            color = GOLD
            line1 = f"Waiting for the model     /     {event['duration']:.2f} s for this request"
            line2 = "Simulation paused at the last observation"
        if name == "pending":
            title = f"robot.{event['tool']}()"
            line1 = f"Running tool     /     {event['duration']:.2f} s for this call"
            line2 = "Showing the last available observation"
        if name == "end":
            title = "Success" if data.get("success") else "Task incomplete"
            color = MINT if data.get("success") else GOLD
            line1 = f"{step} control steps    /    {data.get('turns', 0)} turns"
            line2 = data.get("end") or ""
            if self.clock:
                title += f"    /    {self.clock.total:.1f} s wall time"
                line2 = "Includes simulator setup, model requests, actions and shutdown"
        if event.get("error"):
            color = RED
        _text(draw, 768, 607, title, 28, color, "-Bold", width=598)
        if event.get("cell"):
            _text(draw, 1542, 607, f"CELL  {event['cell']:02d}", 17, MUTED, "Mono", anchor="rm")
        _text(draw, 768, 655, line1, 21, WHITE, width=770)
        _text(draw, 768, 691, line2, 19, MUTED, width=770)
        draw.line((768, 729, 1542, 729), LINE, 2)
        _text(draw, 768, 757, "TCP POSITION    /    X   Y   Z   (m)", 16, MUTED, "-Bold")
        _text(draw, 768, 797, _vec(self.poses[step]["tcp"], 4), 23, WHITE, "Mono")
        width = self.poses[step].get("width", self.states.get(step, {}).get("width"))
        _text(draw, 1320, 757, "GRIPPER WIDTH", 16, MUTED, "-Bold")
        _text(draw, 1320, 797, "—" if width is None else f"{width * 1000:.1f} mm", 23, WHITE, "Mono")
        if self.clock and wall_s is not None:
            self._wall_clock(draw, wall_s, source)
        else:
            draw.rounded_rectangle((32, 852, 1567, 857), 2, LINE)
            if step:
                draw.rounded_rectangle((32, 852, 32 + int(1535 * step / data["step"]), 857), 2, MINT)
            _text(draw, 1568, 878, "TCP  /  gripper reference      •      goal  /  commanded position",
                  16, MUTED, anchor="rm")
        _text(draw, 32, 878, "SIM TIME", 15, MUTED, "-Bold")
        _text(draw, 135, 878, f"{step * STEP_S:.2f} / {data['step'] * STEP_S:.2f} s", 16, WHITE, "Mono")
        return canvas
