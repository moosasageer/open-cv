#!/usr/bin/env python3
"""
People counter: YOLO + multi-object tracking + virtual line (OpenCV).

Detects people with YOLO, tracks them with ByteTrack/BoT-SORT (persistent IDs),
and counts how many cross a configurable virtual line in each direction
(A -> B and B -> A).

Install:  pip install -r requirements.txt
Examples:
  python people_counter.py --source video.mp4 --select          # draw line with mouse
  python people_counter.py --source 0 --line 0.1,0.5,0.9,0.5    # webcam, preset line
  python people_counter.py --source video.mp4 --output out.mp4 --no-display

How duplicate counts are prevented
  * Each ID remembers which side of the line it was last on; a count happens
    only on a confirmed side flip.
  * Dead-zone (hysteresis) around the line ignores jitter.
  * The path segment must really intersect the line segment.
  * Per-ID cooldown between counts.
  * Optional ID recovery: a new ID appearing right where a track was just
    lost inherits its state (disable with --no-recover).

Keys: q or ESC = quit, r = reset counters
"""

import argparse
import csv
import math
import os
import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def signed_distance(p, a, b):
    """Signed distance (px) from p to line a->b. Positive = side A, negative = side B."""
    length = math.hypot(b[0] - a[0], b[1] - a[1]) or 1e-6
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return -cross / length


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1, p2, p3, p4):
    """True if segment p1-p2 intersects segment p3-p4."""
    return _ccw(p1, p3, p4) != _ccw(p2, p3, p4) and _ccw(p1, p2, p3) != _ccw(p1, p2, p4)


def parse_line(text, width, height):
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 4:
        raise ValueError("--line must be 'x1,y1,x2,y2'")
    if all(0.0 <= v <= 1.0 for v in vals):
        vals = [vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height]
    return (int(vals[0]), int(vals[1])), (int(vals[2]), int(vals[3]))


def select_line(frame):
    """Let the user click two points on the first frame. Enter = confirm, r = reset."""
    pts = []
    win = "Select line: click A then B | Enter=OK  r=reset  q=cancel"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 6, (0, 255, 255), -1)
            cv2.putText(view, "AB"[i], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if len(pts) == 2:
            cv2.line(view, pts[0], pts[1], (0, 255, 255), 3)
        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF
        if k == 13 and len(pts) == 2:
            break
        if k == ord("r"):
            pts.clear()
        if k in (ord("q"), 27):
            cv2.destroyWindow(win)
            raise SystemExit("Line selection cancelled.")
    cv2.destroyWindow(win)
    print(f"Line selected: --line {pts[0][0]},{pts[0][1]},{pts[1][0]},{pts[1][1]}")
    return pts[0], pts[1]


# --------------------------------------------------------------------------- #
# Threaded frame reader with auto-reconnect
# --------------------------------------------------------------------------- #
def open_capture(source):
    """Open a file / URL / webcam index. Webcams on Windows open more reliably with DirectShow."""
    if isinstance(source, int) and os.name == "nt":
                return cv2.VideoCapture(source)
    return cv2.VideoCapture(source)


class FrameReader:
    def __init__(self, source, is_file):
        self.source = source
        self.is_file = is_file
        self.q = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()
        self.finished = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        cap = None
        while not self.stop_event.is_set():
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = open_capture(self.source)
                if not cap.isOpened():
                    if self.is_file:
                        break
                    print("[reader] cannot open stream, retrying in 2s...")
                    time.sleep(2)
                    continue
            ok, frame = cap.read()
            if not ok:
                if self.is_file:
                    break                      # end of file
                print("[reader] stream lost, reconnecting...")
                cap.release()
                cap = None
                time.sleep(1)
                continue
            if self.is_file:                   # never skip frames of a file
                while not self.stop_event.is_set():
                    try:
                        self.q.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            else:                              # live: drop oldest, keep latency low
                if self.q.full():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass
                self.q.put_nowait(frame)
        if cap is not None:
            cap.release()
        self.finished = True

    def read(self, timeout=1.0):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self.stop_event.set()


# --------------------------------------------------------------------------- #
# Line counter
# --------------------------------------------------------------------------- #
class LineCounter:
    def __init__(self, a, b, margin=8, cooldown=1.0, smooth=0.6,
                 stale_frames=90, recover_frames=15, recover_radius=50,
                 recover=True):
        self.a, self.b = a, b
        self.margin = margin
        self.cooldown = cooldown          # seconds between counts of one ID (video time for files, wall clock for live)
        self.smooth = smooth              # EMA weight of the NEW point (1 = no smoothing)
        self.stale_frames = stale_frames
        self.recover_frames = recover_frames
        self.recover_radius = recover_radius
        self.recover = recover
        self.state = {}                   # id -> dict
        self.a_to_b = 0
        self.b_to_a = 0

    def reset(self):
        self.a_to_b = self.b_to_a = 0

    def _recover(self, point, frame_idx, active_ids):
        """Find a recently lost track near `point` whose state a new ID can inherit."""
        best, best_d = None, self.recover_radius
        for oid, s in self.state.items():
            if oid in active_ids:
                continue
            gap = frame_idx - s["seen"]
            if 0 < gap <= self.recover_frames:
                d = math.hypot(point[0] - s["pos"][0], point[1] - s["pos"][1])
                if d < best_d:
                    best, best_d = oid, d
        return best

    def update(self, tid, raw_point, frame_idx, t, active_ids):
        """Returns (smoothed_point, event) where event is 'A->B', 'B->A' or None."""
        s = self.state.get(tid)
        if s is None:
            old = self._recover(raw_point, frame_idx, active_ids) if self.recover else None
            if old is not None:
                s = self.state.pop(old)            # inherit state, avoid double count
            else:
                s = {"pos": raw_point, "side": 0, "anchor": raw_point,
                     "last_count": -1e9, "seen": frame_idx}
            self.state[tid] = s

        # smoothing
        k = self.smooth
        pos = (k * raw_point[0] + (1 - k) * s["pos"][0],
               k * raw_point[1] + (1 - k) * s["pos"][1])
        s["pos"], s["seen"] = pos, frame_idx

        d = signed_distance(pos, self.a, self.b)
        if d > self.margin:
            current = 1
        elif d < -self.margin:
            current = -1
        else:
            return pos, None                       # inside the dead zone: wait

        event = None
        prev = s["side"]
        if prev != 0 and prev != current:
            # confirmed side flip: verify the path really crossed the line segment
            if segments_intersect(s["anchor"], pos, self.a, self.b):
                if t - s["last_count"] >= self.cooldown:
                    s["last_count"] = t
                    if prev == 1:
                        self.a_to_b += 1
                        event = "A->B"
                    else:
                        self.b_to_a += 1
                        event = "B->A"
        s["side"] = current
        s["anchor"] = pos
        return pos, event

    def cleanup(self, frame_idx):
        for tid in [i for i, s in self.state.items()
                    if frame_idx - s["seen"] > self.stale_frames]:
            del self.state[tid]


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def color_for_id(tid):
    rng = np.random.RandomState(tid * 7919 % (2**32 - 1))
    return tuple(int(c) for c in rng.randint(60, 255, size=3))


def draw_line(frame, a, b):
    cv2.line(frame, a, b, (0, 255, 255), 3)
    cv2.circle(frame, a, 6, (0, 255, 255), -1)
    cv2.circle(frame, b, 6, (0, 255, 255), -1)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1
    nx, ny = dy / n, -dx / n
    if signed_distance((mid[0] + nx * 10, mid[1] + ny * 10), a, b) < 0:
        nx, ny = -nx, -ny
    for label, sign in (("A", 1), ("B", -1)):
        pos = (int(mid[0] + sign * nx * 40) - 8, int(mid[1] + sign * ny * 40) + 8)
        cv2.putText(frame, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 2, cv2.LINE_AA)


def draw_panel(frame, counter, in_view, fps):
    rows = [f"A -> B : {counter.a_to_b}",
            f"B -> A : {counter.b_to_a}",
            f"Net    : {counter.a_to_b - counter.b_to_a:+d}",
            f"In view: {in_view}",
            f"FPS    : {fps:.1f}"]
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (230, 24 + 28 * len(rows)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(rows):
        cv2.putText(frame, text, (20, 38 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="YOLO people counter")
    ap.add_argument("--source", default="0", help="video file, RTSP/HTTP URL, or webcam index")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml | botsort.yaml")
    ap.add_argument("--line", default="0.1,0.5,0.9,0.5", help="x1,y1,x2,y2 (pixels or 0-1 fractions)")
    ap.add_argument("--select", action="store_true", help="draw the line with the mouse")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps")
    ap.add_argument("--half", action="store_true", help="FP16 inference (GPU)")
    ap.add_argument("--margin", type=int, default=0,
                    help="dead-zone half-width in px (0 = auto: 2%% of frame height)")
    ap.add_argument("--cooldown", type=float, default=1.0, help="seconds between counts per ID")
    ap.add_argument("--smooth", type=float, default=0.6, help="EMA weight of new point (0-1)")
    ap.add_argument("--point", choices=["foot", "center"], default="foot",
                    help="tracked point of each box: foot (side cameras) or center (overhead)")
    ap.add_argument("--no-recover", action="store_true",
                    help="disable ID recovery (never inherit state from a lost track)")
    ap.add_argument("--trail", type=int, default=30, help="trail length, 0 = off")
    ap.add_argument("--log", default="crossings.csv", help="CSV event log ('' to disable)")
    ap.add_argument("--output", default="", help="save annotated video to this path")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    is_file = isinstance(source, str) and os.path.isfile(source)

    # Probe the stream for size / fps / first frame
    probe = open_capture(source)
    ok, first = probe.read()
    if not ok:
        raise SystemExit(f"Cannot read from source: {args.source}")
    height, width = first.shape[:2]
    src_fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    probe.release()

    if args.select:
        a, b = select_line(first)
    else:
        a, b = parse_line(args.line, width, height)

    margin = args.margin if args.margin > 0 else max(6, int(round(0.02 * height)))
    counter = LineCounter(a, b, margin=margin, cooldown=args.cooldown,
                          smooth=args.smooth, recover=not args.no_recover)

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                 src_fps, (width, height))
        if not writer.isOpened():
            raise SystemExit(f"Cannot create output video: {args.output}")

    log_file, log_writer = None, None
    if args.log:
        log_file = open(args.log, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["wall_time", "video_time_s", "frame", "track_id",
                             "direction", "total_A_to_B", "total_B_to_A"])

    model = YOLO(args.model)
    reader = FrameReader(source, is_file).start()
    trails = defaultdict(lambda: deque(maxlen=max(args.trail, 1)))
    flash = {}                                    # id -> (frame, event)
    frame_idx, fps, prev = 0, 0.0, time.time()
    t_start = time.time()

    try:
        while True:
            frame = reader.read()
            if frame is None:
                if reader.finished and reader.q.empty():
                    break
                continue
            frame_idx += 1
            # files: video time; live streams: wall clock (real FPS is unknown)
            t = frame_idx / src_fps if is_file else time.time() - t_start

            track_kwargs = dict(persist=True, classes=[0], conf=args.conf,
                                iou=args.iou, imgsz=args.imgsz,
                                tracker=args.tracker, verbose=False)
            if args.device is not None:
                track_kwargs['device'] = args.device
            if args.half:
                track_kwargs['half'] = True
            res = model.track(frame, **track_kwargs)[0]

            draw_line(frame, a, b)
            in_view = 0

            if res.boxes is not None and res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                active = set(ids)
                in_view = len(ids)

                for (x1, y1, x2, y2), tid, conf in zip(boxes, ids, confs):
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    foot = ((x1 + x2) // 2,
                            y2 if args.point == "foot" else (y1 + y2) // 2)
                    pos, event = counter.update(tid, foot, frame_idx, t, active)

                    if event:
                        flash[tid] = (frame_idx, event)
                        if log_writer:
                            log_writer.writerow([datetime.now().isoformat(timespec="seconds"),
                                                 f"{t:.2f}", frame_idx, tid, event,
                                                 counter.a_to_b, counter.b_to_a])
                            log_file.flush()

                    recent = tid in flash and frame_idx - flash[tid][0] < 20
                    color = (0, 255, 0) if recent else color_for_id(tid)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID {tid}  {conf:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
                    cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.circle(frame, (int(pos[0]), int(pos[1])), 5, color, -1)

                    if args.trail:
                        trails[tid].append((int(pos[0]), int(pos[1])))
                        pts = np.array(trails[tid], dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(frame, [pts], False, color, 2)
                    if recent:
                        cv2.putText(frame, flash[tid][1], (x1, y2 + 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            counter.cleanup(frame_idx)
            for tid in [i for i in trails if i not in counter.state]:
                trails.pop(tid, None)
            for tid in [i for i in flash if i not in counter.state]:
                flash.pop(tid, None)

            now = time.time()
            inst = 1.0 / max(now - prev, 1e-6)
            prev = now
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            draw_panel(frame, counter, in_view, fps)

            if writer:
                writer.write(frame)
            if not args.no_display:
                cv2.imshow("People Counter", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    counter.reset()
    finally:
        reader.stop()
        if writer:
            writer.release()
        if log_file:
            log_file.close()
        cv2.destroyAllWindows()

    print(f"Frames: {frame_idx} | A -> B: {counter.a_to_b} | B -> A: {counter.b_to_a} "
          f"| Net: {counter.a_to_b - counter.b_to_a:+d}")
    if args.log:
        print(f"Event log saved to {args.log}")


if __name__ == "__main__":
    main()
