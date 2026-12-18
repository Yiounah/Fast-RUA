"""Sidecar of actual LIBERO tool results, indexed by episode cell and physics step.

Coordinates are in the full camera image before any crop/zoom. PNG masks retain
the acquisition step so a later look at an old mask does not imply a new detection.
Only consult the views already cached by the tool. No simulator or SAM calls here.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from ...kernel.host import Stop
from ...robot.results import Thing, mask_items
from ...runtime.records import _plain
from ...vision import overlay
from ...vision.scene import _describe, _prompt
from ..armhost import point_of


def _png(root, path, data):
    target = root / path
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        if not cv2.imwrite(str(target), data):
            raise OSError(f"could not write {target}")
    return path


def _depth(root, step, cam, data):
    depth = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
    mm = np.rint(np.clip(depth * 1000, 0, 65535)).astype(np.uint16)
    return _png(root, f"replay/depth/{step:04d}_{cam}.png", mm)


def _mask(root, mask):
    path = f"replay/masks/{int(mask.id):04d}.png"
    _png(root, path, np.asarray(mask.pixels, dtype=bool).astype(np.uint8) * 255)
    return dict(id=mask.id, cam=mask.cam, label=mask.label, step=mask.seq, prompt=mask.prompt,
                score=mask.score, box=mask.box, centroid=mask.centroid, area=mask.area, path=path)


def _masks(root, items, *, look_cams=None):
    """Keep the other views, marks and attached pictures if one PNG cannot be written."""
    rows = []
    for obj in mask_items(items):
        for mask in obj.masks.values() if isinstance(obj, Thing) else [obj]:
            if look_cams is not None and mask.cam not in look_cams:
                continue
            try:
                row = _mask(root, mask)
            except (OSError, cv2.error) as exc:
                logging.getLogger(__name__).warning("Unable to save replay mask #%s: %s", mask.id, exc)
                continue
            if look_cams is not None:
                row["caption"] = f"T{obj.id} {obj.label}" if isinstance(obj, Thing) else f"#{mask.id} {mask.label}"
            rows.append(row)
    return rows


def _mark(cam, camera, mark):
    xyz = None

    def project(point):
        nonlocal xyz
        xyz = point_of(point)
        return camera.pixel(xyz)

    x, y, label = overlay.parse_mark(mark, project)
    return dict(cam=cam, xy=(x, y) if x is not None else None, xyz=xyz, label=label)


def _details(host, root, step, start, name, args, kwargs, out):
    views = host._views[1] if host._views is not None and host._views[0] == step else {}
    if name == "find":
        text = args[1] if len(args) > 1 else kwargs.get("text")
        prompt, _ = _prompt(text, kwargs.get("at"), kwargs.get("points"), kwargs.get("labels"), kwargs.get("box"))
        return dict(cam=host.check_cam(args[0]), text=text, at=kwargs.get("at"), points=prompt.get("points"),
                    labels=prompt.get("labels"), box=prompt.get("box"), prompt=prompt,
                    masks=_masks(root, out))
    if name == "measure":
        pixels = {c: v.camera.pixel(out.center_xyz) for c, v in views.items()} if out.found else {}
        return dict(id=out.id, label=out.label, query=_describe(args[0]), found=out.found, views=out.views,
                    center=out.center_xyz, pixels=pixels, notes=out.notes,
                    size=out.size, top=out.top, grip_yaw=out.grip_yaw, warning=out.warning,
                    why_missing=out.why_missing, masks=_masks(root, out.masks))
    if name == "look":
        masks = _masks(root, kwargs.get("masks"), look_cams=out.cams)
        marks = [_mark(c, views[c].camera, m) for c in out.cams for m in (kwargs.get("marks") or [])]
        tile = bool(kwargs.get("tile")) and len(out.cams) > 1
        # The synchronous attach callback has just written these exact model inputs.
        count = 1 if tile else len(out.cams)
        pictures = sorted((root / "pictures").glob("*_look.jpg"), key=lambda p: int(p.name.split("_")[0]))
        return dict(cams=out.cams, masks=masks, marks=marks, grid=bool(kwargs.get("grid")), tile=tile,
                    crop=kwargs.get("crop"), zoom=kwargs.get("zoom"), note=kwargs.get("note"), notes=out.notes,
                    pictures=[p.relative_to(root).as_posix() for p in pictures[-count:]])
    if name == "to_world":
        pair = kwargs.get("pair")
        if pair is not None:
            # Match the canonical name and two coordinates used for triangulation.
            pair = (host.check_cam(pair[0]), (float(pair[1][0]), float(pair[1][1])))
        return dict(cam=out.cam, xy=out.px, xyz=out.xyz, source=out.source, warning=out.warning,
                    z=kwargs.get("z") if pair is None else None, pair=pair, gap_mm=out.gap_mm, angle_deg=out.angle_deg)
    if name == "to_pixel":
        return dict(cam=host.check_cam(args[1]), xy=out, xyz=point_of(args[0]), source="projection")
    if name == "depth":
        cam = host.check_cam(args[0])
        return dict(cam=cam, path=_depth(root, step, cam, out), unit="mm")
    if name == "image":
        return dict(cam=host.check_cam(args[0]), shape=out.shape)
    if name == "camera":
        return dict(cam=host.check_cam(args[0]), camera=vars(out))
    if name == "goto":
        xyz = args[0] if args else kwargs.get("xyz")
        target = np.asarray(start["tcp"])[:3, 3] if xyz is None else point_of(xyz)
        if kwargs.get("by") is not None:
            target = target + np.asarray(kwargs["by"], float).reshape(3)
        return dict(target=target, dry_run=bool(kwargs.get("dry_run")), grip=kwargs.get("grip"),
                    pitch=kwargs.get("pitch"), yaw=kwargs.get("yaw"), roll=kwargs.get("roll"),
                    speed=kwargs.get("speed"), blocked=getattr(out, "blocked", None),
                    at=host._tcp()[:3, 3], reached=getattr(out, "reached", None))
    if name == "gripper":
        return dict(opening=args[0], holding=host.holding, width_m=host._width())
    if name == "arc":
        return dict(center=point_of(args[0]), angle=args[1], axis=kwargs.get("axis", (0, 0, 1)),
                    at=host._tcp()[:3, 3], reached=getattr(out, "reached", None),
                    dry_run=bool(kwargs.get("dry_run")), grip=kwargs.get("grip"))
    if name in ("state", "task", "wait", "home") and out is not None:
        return vars(out)
    if name == "things":
        return dict(things=[dict(id=t.id, label=t.label, center=t.center_xyz) for t in out])
    return {}


def record_tool(host, before, start, name, args, kwargs, out=None, error=None):
    """Even a normal final move raises Stop. Capture its target and actual final step."""
    try:
        session = host.session
        rec = session.rec
        root = Path(rec.dir)
        step = session.step
        row = dict(name=name, step_before=before, step=step, cell=getattr(session, "replay_cell", 0),
                   t=round(time.time() - rec.t0, 4))
        if error is not None and not isinstance(error, Stop):
            row["error"] = str(error)
        elif error is not None:
            row["stopped"] = True
        # A motion can still advance the simulation before reporting a dropped object.
        if error is None or isinstance(error, Stop) or before != step:
            row.update(_details(host, root, step, start, name, args, kwargs, out))
            # Show the actual depth map used for a conversion or measurement.
            # A plane intersection or two-camera triangulation needs no depth.
            if name == "measure" or (name == "to_world" and row.get("source") == "the depth picture"):
                views = host._views[1] if host._views and host._views[0] == step else {}
                cam = row.get("cam") or next((m["cam"] for m in row.get("masks", [])
                                              if m["step"] == step), None)
                if cam in views and views[cam].depth is not None:
                    try:
                        row.update(depth_path=_depth(root, step, cam, views[cam].depth), depth_cam=cam)
                    except (OSError, cv2.error) as exc:
                        logging.getLogger(__name__).warning("Unable to record %s depth: %s", cam, exc)
        (root / "replay").mkdir(exist_ok=True)
        with (root / "replay/tools.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_plain(row), ensure_ascii=False, allow_nan=False) + "\n")
    except Exception as exc:  # A failed recording must never replace a tool result or exception.
        logging.getLogger(__name__).warning("Unable to record LIBERO replay for %s: %s", name, exc)
