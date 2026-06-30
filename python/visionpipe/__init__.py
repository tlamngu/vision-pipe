"""
VisionPipe Python Bindings
==========================

Python interface for VisionPipe - launch vision processing pipelines
and receive frames as numpy arrays via zero-copy shared memory.

Quick start::

    import visionpipe

    vp = visionpipe.VisionPipe()
    session = vp.run("pipeline.vsp")

    while session.is_running():
        ok, frame = session.grab_frame("output")
        if ok:
            print(f"Frame: {frame.shape}")

    session.stop()

Or using a context manager::

    with vp.run("pipeline.vsp") as session:
        while session.is_running():
            ok, frame = session.grab_frame("output")
            if ok:
                process(frame)

Run a pipeline from a string::

    session = vp.run_string('''
        video_cap(0)
        resize(640, 480)
        frame_sink("output")
    ''')
"""

import numpy as np
from pyvisionpipe import (
    VisionPipe as _VisionPipe,
    VisionPipeConfig,
    Session as _Session,
    SessionState,
)

class VisionPipeFrame(np.ndarray):
    """
    Subclass of numpy.ndarray that attaches a .time attribute representing
    the frame publication timestamp (in seconds since epoch).
    """
    def __new__(cls, input_array, timestamp=0.0):
        obj = np.asarray(input_array).view(cls)
        obj.time = timestamp
        return obj

    def __array_finalize__(self, obj):
        if obj is None: return
        self.time = getattr(obj, 'time', 0.0)

class Session:
    """
    A running VisionPipe session wrapping the raw C++ Session.
    """
    def __init__(self, raw_session):
        self._raw = raw_session

    def grab_frame(self, sink_name):
        """
        Grab the latest frame from a named sink.
        Returns a tuple of (success: bool, frame: VisionPipeFrame or None)
        """
        ok, frame, timestamp_ns = self._raw.grab_frame_rt(sink_name)
        if ok and frame is not None:
            return True, VisionPipeFrame(frame, float(timestamp_ns) / 1e9)
        return False, None

    def on_frame(self, sink_name, callback):
        """
        Register a callback for frames from a named sink.
        The callback signature: callback(frame: VisionPipeFrame, seq: int)
        """
        def wrapped_callback(frame, seq, timestamp_ns):
            callback(VisionPipeFrame(frame, float(timestamp_ns) / 1e9), seq)
        self._raw.on_frame_rt(sink_name, wrapped_callback)

    def __getattr__(self, name):
        # Delegate any other method/attribute to the raw C++ Session
        return getattr(self._raw, name)

    def __enter__(self):
        self._raw.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._raw.__exit__(exc_type, exc_val, exc_tb)

class VisionPipe:
    """
    Main VisionPipe entry point wrapping the raw C++ VisionPipe.
    """
    def __init__(self, config=None):
        if config is None:
            self._raw = _VisionPipe()
        else:
            self._raw = _VisionPipe(config)

    def run(self, script_path):
        return Session(self._raw.run(script_path))

    def run_string(self, script_str):
        return Session(self._raw.run_string(script_str))

    def __getattr__(self, name):
        return getattr(self._raw, name)

    def __repr__(self):
        return repr(self._raw)

__all__ = [
    "VisionPipe",
    "VisionPipeConfig",
    "Session",
    "SessionState",
    "VisionPipeFrame",
]
