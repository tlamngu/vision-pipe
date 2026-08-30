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
            print(f"Frame: {frame.shape}, time={frame.time:.3f}s")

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

from __future__ import annotations

from typing import Callable, Optional, Tuple
import numpy as np
from pyvisionpipe import (
    VisionPipe as _VisionPipe,
    VisionPipeConfig,
    Session as _Session,
    SessionState,
)

__all__ = [
    "VisionPipe",
    "VisionPipeConfig",
    "Session",
    "SessionState",
    "VisionPipeFrame",
]


class VisionPipeFrame(np.ndarray):
    """
    Subclass of :class:`numpy.ndarray` that attaches a ``.time`` attribute
    representing the frame's publication timestamp in **seconds since epoch**.

    All standard numpy operations work as expected::

        ok, frame = session.grab_frame("output")
        if ok:
            print(frame.shape)           # e.g. (480, 640, 3)
            print(frame.time)            # e.g. 1720498000.123456
            gray = frame[:, :, 0]        # slicing returns a VisionPipeFrame
    """

    time: float
    """Publication timestamp in seconds since epoch (``timestamp_ns / 1e9``)."""

    def __new__(
        cls,
        input_array: np.ndarray,
        timestamp: float = 0.0,
    ) -> "VisionPipeFrame":
        obj = np.asarray(input_array).view(cls)
        obj.time = timestamp
        return obj  # type: ignore[return-value]

    def __array_finalize__(self, obj: Optional[np.ndarray]) -> None:
        if obj is None:
            return
        self.time = getattr(obj, "time", 0.0)


class Session:
    """
    A running VisionPipe session wrapping the raw C++ Session.

    Supports the context-manager protocol::

        with vp.run("pipeline.vsp") as session:
            while session.is_running():
                ok, frame = session.grab_frame("output")
                if ok:
                    process(frame)
    """

    def __init__(self, raw_session: _Session) -> None:
        self._raw: _Session = raw_session

    # ----------------------------------------------------------------
    # Frame access — polling
    # ----------------------------------------------------------------

    def grab_frame(
        self, sink_name: str
    ) -> Tuple[bool, Optional[VisionPipeFrame]]:
        """
        Grab the latest frame from a named sink (polling mode).

        The returned :class:`VisionPipeFrame` carries a ``.time`` attribute
        set from the frame's publication timestamp.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.

        Returns:
            ``(success, frame)`` — ``frame`` is a :class:`VisionPipeFrame`
            when ``success`` is ``True``, else ``None``.
        """
        ok, frame, timestamp_ns = self._raw.grab_frame_rt(sink_name)
        if ok and frame is not None:
            return True, VisionPipeFrame(frame, float(timestamp_ns) / 1e9)
        return False, None

    # ----------------------------------------------------------------
    # Frame access — callbacks
    # ----------------------------------------------------------------

    def on_frame(
        self,
        sink_name: str,
        callback: Callable[[VisionPipeFrame, int], None],
    ) -> None:
        """
        Register a callback for frames from a named sink.

        The callback receives a :class:`VisionPipeFrame` (with ``.time`` set)
        and the frame sequence number.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.
            callback:  ``callback(frame: VisionPipeFrame, seq: int) -> None``
        """
        def wrapped_callback(
            frame: np.ndarray, seq: int, timestamp_ns: int
        ) -> None:
            callback(VisionPipeFrame(frame, float(timestamp_ns) / 1e9), seq)

        self._raw.on_frame_rt(sink_name, wrapped_callback)

    def on_bulk_frame(
        self,
        sink_name: str,
        callback: Callable[[dict[str, VisionPipeFrame], int], None],
    ) -> None:
        """
        Register a callback for bulk/packed frames from a named bulk sink.

        The callback receives a dictionary mapping frame names to their
        corresponding :class:`VisionPipeFrame` instances (with ``.time`` set)
        and the frame sequence number.

        Args:
            sink_name: Name matching a ``bulk_frame_sink_rt("name")`` in the .vsp script.
            callback:  ``callback(frames: dict[str, VisionPipeFrame], seq: int) -> None``
        """
        def wrapped_callback(
            frames: dict[str, np.ndarray], seq: int, timestamp_ns: int
        ) -> None:
            time_val = float(timestamp_ns) / 1e9
            wrapped_dict = {
                name: VisionPipeFrame(frame, time_val)
                for name, frame in frames.items()
            }
            callback(wrapped_dict, seq)

        self._raw.on_bulk_frame(sink_name, wrapped_callback)

    # ----------------------------------------------------------------
    # Delegate everything else to the raw C++ Session
    # ----------------------------------------------------------------

    def __getattr__(self, name: str) -> object:
        return getattr(self._raw, name)

    # ----------------------------------------------------------------
    # Context-manager
    # ----------------------------------------------------------------

    def __enter__(self) -> "Session":
        self._raw.__enter__()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_val: object,
        exc_tb: object,
    ) -> None:
        return self._raw.__exit__(exc_type, exc_val, exc_tb)

    def __repr__(self) -> str:
        return repr(self._raw)


class VisionPipe:
    """
    Main VisionPipe entry point.

    Wraps the raw C++ :class:`pyvisionpipe.VisionPipe` and returns
    :class:`Session` objects whose :meth:`~Session.grab_frame` yields
    :class:`VisionPipeFrame` instances (with ``.time``) instead of plain arrays.

    Example::

        import visionpipe

        vp = visionpipe.VisionPipe()

        # From a .vsp file
        session = vp.run("pipeline.vsp")

        # Or inline
        session = vp.run_string('''
            video_cap(0)
            resize(640, 480)
            frame_sink("output")
        ''')

        while session.is_running():
            ok, frame = session.grab_frame("output")
            if ok:
                print(frame.shape, frame.time)

        session.stop()
    """

    def __init__(self, config: Optional[VisionPipeConfig] = None) -> None:
        """
        Create a VisionPipe instance.

        Args:
            config: Optional :class:`VisionPipeConfig`.  Uses defaults when omitted.
        """
        if config is None:
            self._raw: _VisionPipe = _VisionPipe()
        else:
            self._raw = _VisionPipe(config)

    def run(self, script_path: str) -> Session:
        """
        Run a ``.vsp`` script file and return a :class:`Session`.

        Args:
            script_path: Path to the ``.vsp`` file.

        Returns:
            :class:`Session` object.
        """
        return Session(self._raw.run(script_path))

    def run_string(self, script_str: str) -> Session:
        """
        Run a VisionPipe script from a string.

        The script is written to a temporary file and executed.
        The temp file is cleaned up when the Session is destroyed.

        Args:
            script_str: The ``.vsp`` script content as a string.

        Returns:
            :class:`Session` object.
        """
        return Session(self._raw.run_string(script_str))

    def __getattr__(self, name: str) -> object:
        return getattr(self._raw, name)

    def __repr__(self) -> str:
        return repr(self._raw)
