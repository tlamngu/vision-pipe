#!/usr/bin/env python3
"""
realtime_demo.py  –  VisionPipe FrameSync Real-Time Demo (Python client)
=========================================================================

Companion script for  examples/visionpipe-realtime.vsp.

Shows three usage patterns for the real-time frame-sink API introduced in
VisionPipe 1.15:

  Mode 1 – POLLING    (default)
    Calls grab_frame() in a tight loop.  frame.time is the sync-epoch in
    seconds for paired L/R frames (identical timestamp for both sides).

  Mode 2 – CALLBACK
    Registers on_frame() handlers that fire from a background thread
    whenever a new frame arrives.  The callback signature is:
        def handler(frame: VisionPipeFrame, seq: int)
    where frame.time gives the publish timestamp.

  Mode 3 – LATENCY ANALYSIS
    Grabs paired stereo frames and measures:
      • per-frame latency  (now - frame.time)
      • inter-frame skew   (|left.time - right.time|)
    Results are printed as a rolling histogram.

Usage
-----
  # Start the pipeline first, or let the script launch it automatically:
  python3 realtime_demo.py [--mode poll|callback|latency] [path/to/script.vsp]

Requirements
------------
  pip install numpy opencv-python    (cv2 is optional — display only)
"""

import sys
import os
import time
import signal
import argparse
import threading
import collections
import math

try:
    import visionpipe
    from visionpipe import VisionPipe, VisionPipeFrame
except ImportError:
    print("[ERROR] visionpipe package not found.")
    print("  Install it with:  pip install /path/to/VisionPipe-1.15.0-Linux.tar.gz")
    sys.exit(1)

try:
    import cv2
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False

# ── Global stop flag ──────────────────────────────────────────────────────────
_running = True

def _sigint(sig, frame):
    global _running
    _running = False

signal.signal(signal.SIGINT, _sigint)


# ════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ════════════════════════════════════════════════════════════════════════════

def _fmt_ms(seconds: float) -> str:
    return f"{seconds * 1000:.3f} ms"

def _histogram(values, buckets=8, lo=0.0, hi=16.0):
    """Return a simple ASCII bar chart of values in [lo, hi] ms."""
    width = hi - lo
    step  = width / buckets
    counts = [0] * buckets
    for v in values:
        v_ms = v * 1000
        idx = int((v_ms - lo) / step)
        idx = max(0, min(buckets - 1, idx))
        counts[idx] += 1
    total = len(values) or 1
    lines = []
    for i, c in enumerate(counts):
        label = f"{lo + i*step:5.1f}–{lo + (i+1)*step:.1f} ms"
        bar   = "█" * int(c / total * 40)
        lines.append(f"  {label}  {bar}  ({c})")
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
# Mode 1 – POLLING
# ════════════════════════════════════════════════════════════════════════════

def mode_poll(session, show: bool = True):
    """
    Grab stereo frames in a tight loop and display them side-by-side.
    Prints rolling FPS and latency every 5 seconds.
    """
    print("\n── Polling mode ─────────────────────────────────────────────────")
    print("   Grab 'stereo_left' + 'stereo_right' frame pairs via frame.time")
    print("   Press Ctrl+C to stop, or 'q' in the preview window.\n")

    frame_count  = 0
    start_time   = time.time()
    last_report  = start_time
    latencies_l  = collections.deque(maxlen=500)
    latencies_r  = collections.deque(maxlen=500)
    skews        = collections.deque(maxlen=500)

    while _running and session.is_running():
        ok_l, frame_l = session.grab_frame("stereo_left")
        ok_r, frame_r = session.grab_frame("stereo_right")

        if not (ok_l and ok_r):
            time.sleep(0.001)
            continue

        now = time.time()
        frame_count += 1

        # ── Latency & skew ────────────────────────────────────────────────
        lat_l = now - frame_l.time   # seconds pipeline → Python
        lat_r = now - frame_r.time
        skew  = abs(frame_l.time - frame_r.time)
        latencies_l.append(lat_l)
        latencies_r.append(lat_r)
        skews.append(skew)

        # ── Display ───────────────────────────────────────────────────────
        if show and HAVE_CV2 and frame_l.ndim == 3 and frame_r.ndim == 3:
            preview = cv2.hconcat([
                cv2.resize(frame_l, (640, 360)),
                cv2.resize(frame_r, (640, 360)),
            ])
            ts_str = f"frame.time L={frame_l.time:.3f}s  skew={skew*1000:.2f}ms"
            cv2.putText(preview, ts_str, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0),   2)
            cv2.putText(preview, ts_str, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.imshow("FrameSync RT Demo – poll", preview)
            if cv2.waitKey(1) in (ord('q'), 27):
                break

        # ── Rolling stats every 5 s ───────────────────────────────────────
        if now - last_report >= 5.0:
            elapsed = now - start_time
            fps = frame_count / elapsed
            avg_lat = sum(latencies_l) / len(latencies_l)
            avg_skew = sum(skews) / len(skews)
            max_skew = max(skews)
            print(f"[poll] frames={frame_count:6d}  fps={fps:5.1f}"
                  f"  latency_avg={_fmt_ms(avg_lat)}"
                  f"  skew_avg={_fmt_ms(avg_skew)}"
                  f"  skew_max={_fmt_ms(max_skew)}")
            last_report = now

    if HAVE_CV2:
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\n[poll] done – {frame_count} frames in {elapsed:.1f} s"
          f"  ({frame_count/elapsed:.1f} fps)")


# ════════════════════════════════════════════════════════════════════════════
# Mode 2 – CALLBACK
# ════════════════════════════════════════════════════════════════════════════

def mode_callback(session):
    """
    Register on_frame callbacks that fire from a background thread.
    Demonstrates thread-safe frame handling with frame.time access.
    """
    print("\n── Callback mode ────────────────────────────────────────────────")
    print("   Callbacks fire from background threads; frame.time available")
    print("   Press Ctrl+C to stop.\n")

    lock_l  = threading.Lock()
    lock_r  = threading.Lock()
    latest  = {"left": None, "right": None}
    counts  = {"left": 0, "right": 0}
    skews   = collections.deque(maxlen=200)

    def on_left(frame: VisionPipeFrame, seq: int):
        with lock_l:
            latest["left"] = (frame, frame.time)
            counts["left"] += 1
        # Try to compute skew if right is fresh enough
        with lock_r:
            right_entry = latest["right"]
        if right_entry is not None:
            _, t_r = right_entry
            skew_ms = abs(frame.time - t_r) * 1000
            skews.append(skew_ms)

    def on_right(frame: VisionPipeFrame, seq: int):
        with lock_r:
            latest["right"] = (frame, frame.time)
            counts["right"] += 1

    session.on_frame("stereo_left",  on_left)
    session.on_frame("stereo_right", on_right)

    print("Callbacks registered. Spinning for 30 s (or Ctrl+C)…")
    deadline = time.time() + 30
    last_report = time.time()

    while _running and session.is_running() and time.time() < deadline:
        time.sleep(1.0)
        now = time.time()
        if now - last_report >= 5.0:
            cl = counts["left"]
            cr = counts["right"]
            avg_skew = (sum(skews) / len(skews)) if skews else 0.0
            max_skew = max(skews) if skews else 0.0
            print(f"[callback] left={cl:5d}  right={cr:5d}"
                  f"  skew_avg={avg_skew:.3f} ms"
                  f"  skew_max={max_skew:.3f} ms")
            last_report = now

    print(f"[callback] done – L:{counts['left']} frames  R:{counts['right']} frames")


# ════════════════════════════════════════════════════════════════════════════
# Mode 3 – LATENCY ANALYSIS
# ════════════════════════════════════════════════════════════════════════════

def mode_latency(session, sample_count: int = 1000):
    """
    Collect latency and inter-frame skew statistics for a fixed number of
    stereo frame pairs, then print a histogram summary.
    """
    print(f"\n── Latency analysis mode ────────────────────────────────────────")
    print(f"   Collecting {sample_count} stereo pairs …  Ctrl+C to abort.\n")

    latencies_l = []
    latencies_r = []
    skews       = []
    timestamps_l = []

    while _running and session.is_running() and len(latencies_l) < sample_count:
        ok_l, frame_l = session.grab_frame("stereo_left")
        ok_r, frame_r = session.grab_frame("stereo_right")

        if not (ok_l and ok_r):
            time.sleep(0.001)
            continue

        now = time.time()
        latencies_l.append(now - frame_l.time)
        latencies_r.append(now - frame_r.time)
        skews.append(abs(frame_l.time - frame_r.time))
        timestamps_l.append(frame_l.time)

        if len(latencies_l) % 100 == 0:
            print(f"  … {len(latencies_l)}/{sample_count} samples collected", end="\r")

    if not latencies_l:
        print("[latency] No frames received.")
        return

    n = len(latencies_l)

    def stats(arr):
        arr_sorted = sorted(arr)
        mean = sum(arr) / n
        variance = sum((x - mean) ** 2 for x in arr) / n
        stddev = math.sqrt(variance)
        p50  = arr_sorted[int(0.50 * n)]
        p95  = arr_sorted[int(0.95 * n)]
        p99  = arr_sorted[min(int(0.99 * n), n - 1)]
        return mean, stddev, p50, p95, p99, min(arr), max(arr)

    def print_stats(label, arr):
        mean, std, p50, p95, p99, mn, mx = stats(arr)
        print(f"\n  {label}")
        print(f"    samples : {n}")
        print(f"    mean    : {_fmt_ms(mean)}")
        print(f"    std dev : {_fmt_ms(std)}")
        print(f"    p50     : {_fmt_ms(p50)}")
        print(f"    p95     : {_fmt_ms(p95)}")
        print(f"    p99     : {_fmt_ms(p99)}")
        print(f"    min     : {_fmt_ms(mn)}")
        print(f"    max     : {_fmt_ms(mx)}")

    # ── Jitter (inter-frame interval) ─────────────────────────────────────
    if len(timestamps_l) > 1:
        intervals = [timestamps_l[i+1] - timestamps_l[i]
                     for i in range(len(timestamps_l) - 1)]
        mean_iv = sum(intervals) / len(intervals)
        jitter  = [abs(iv - mean_iv) for iv in intervals]

    print(f"\n{'═'*60}")
    print(f"  VisionPipe FrameSync Latency Analysis  ({n} samples)")
    print(f"{'═'*60}")
    print_stats("End-to-end latency  (LEFT  channel)", latencies_l)
    print_stats("End-to-end latency  (RIGHT channel)", latencies_r)
    print_stats("Inter-frame skew    (|L.time - R.time|)", skews)
    if len(timestamps_l) > 1:
        print_stats("Frame-interval jitter (left channel)", jitter)

    print(f"\n  Latency histogram (LEFT channel, 0–16 ms):")
    print(_histogram(latencies_l, buckets=8, lo=0.0, hi=16.0))

    print(f"\n  Skew histogram (0–2 ms):")
    print(_histogram(skews, buckets=8, lo=0.0, hi=2.0))
    print(f"{'═'*60}\n")


# ════════════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VisionPipe FrameSync real-time Python demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "script",
        nargs="?",
        default=os.path.join(os.path.dirname(__file__), "visionpipe-realtime.vsp"),
        help="Path to the .vsp script (default: visionpipe-realtime.vsp)",
    )
    parser.add_argument(
        "--mode",
        choices=["poll", "callback", "latency"],
        default="poll",
        help="Demo mode (default: poll)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window (poll mode)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Number of frame pairs to collect in latency mode (default: 1000)",
    )
    args = parser.parse_args()

    # ── Check the script exists ───────────────────────────────────────────
    if not os.path.isfile(args.script):
        print(f"[ERROR] Script not found: {args.script}")
        sys.exit(1)

    # ── Launch VisionPipe ─────────────────────────────────────────────────
    vp = VisionPipe()

    if not vp.is_available():
        print("[ERROR] 'visionpipe' executable not found in PATH.")
        print("  Add it with:  export PATH=$PATH:/usr/local/bin")
        sys.exit(1)

    print(f"VisionPipe {vp.version()}")
    print(f"Script    : {args.script}")
    print(f"Mode      : {args.mode}")
    print()

    # Run the .vsp as a managed sidecar process; frames arrive via shm.
    with vp.run(args.script) as session:
        print(f"Session started (id={session.session_id})")

        # Give the pipeline a moment to open cameras and start the loop
        time.sleep(1.5)

        if not session.is_running():
            print("[ERROR] Pipeline exited before producing frames.")
            sys.exit(1)

        if args.mode == "poll":
            mode_poll(session, show=(not args.no_display))
        elif args.mode == "callback":
            mode_callback(session)
        elif args.mode == "latency":
            mode_latency(session, sample_count=args.samples)

    print("Session stopped cleanly.")


if __name__ == "__main__":
    main()
