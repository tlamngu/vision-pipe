"""
visionpipe — type stubs for the visionpipe Python package.

This file documents the public API of the ``visionpipe`` package, which wraps
the raw ``pyvisionpipe`` C++ extension module to provide friendlier Python
types (e.g. :py:class:`VisionPipeFrame` that carries a ``.time`` attribute).

Usage::

    import visionpipe

    vp = visionpipe.VisionPipe()
    session = vp.run("pipeline.vsp")

    while session.is_running():
        ok, frame = session.grab_frame("output")
        if ok:
            print(frame.shape, frame.time)   # frame is a VisionPipeFrame

    session.stop()
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np

# Re-export public types from the C++ extension layer
from pyvisionpipe import (
    VisionPipeConfig as VisionPipeConfig,
    SessionState as SessionState,
)

# ---------------------------------------------------------------------------
# VisionPipeFrame
# ---------------------------------------------------------------------------

class VisionPipeFrame(np.ndarray):
    """
    A numpy array subclass that adds a ``.time`` attribute representing the
    frame's publication timestamp in **seconds since epoch** (float).

    All methods and operators from :class:`numpy.ndarray` are available::

        ok, frame = session.grab_frame("output")
        if ok:
            print(frame.shape)   # e.g. (480, 640, 3)
            print(frame.time)    # e.g. 1720498000.123456
            gray = frame[:, :, 0]  # slice like a normal array
    """

    time: float
    """Publication timestamp in seconds since epoch (``timestamp_ns / 1e9``)."""

    def __new__(
        cls,
        input_array: np.ndarray,
        timestamp: float = 0.0,
    ) -> VisionPipeFrame: ...

    def __array_finalize__(self, obj: Optional[np.ndarray]) -> None: ...

# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class Session:
    """
    A running VisionPipe session wrapping the raw C++ Session.

    Obtain via :py:meth:`VisionPipe.run` or :py:meth:`VisionPipe.run_string`.
    Supports the context-manager protocol::

        with vp.run("pipeline.vsp") as session:
            while session.is_running():
                ok, frame = session.grab_frame("output")
                if ok:
                    process(frame)  # frame.time is set automatically
    """

    def __init__(self, raw_session: object) -> None:
        """Wrap a raw pyvisionpipe.Session object."""
        ...

    # ----------------------------------------------------------------
    # Frame access — polling
    # ----------------------------------------------------------------

    def grab_frame(self, sink_name: str) -> tuple[bool, Optional[VisionPipeFrame]]:
        """
        Grab the latest frame from a named sink (polling mode).

        The returned :py:class:`VisionPipeFrame` carries a ``.time`` attribute
        set from the publication timestamp.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.

        Returns:
            ``(success, frame)`` — ``frame`` is a :py:class:`VisionPipeFrame`
            when ``success`` is ``True``, else ``None``.
        """
        ...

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

        The callback receives a :py:class:`VisionPipeFrame` (with ``.time``
        set) and the frame sequence number.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.
            callback:  ``callback(frame: VisionPipeFrame, seq: int) -> None``
        """
        ...

    def on_bulk_frame(
        self,
        sink_name: str,
        callback: Callable[[dict[str, VisionPipeFrame], int], None],
    ) -> None:
        """
        Register a callback for bulk/packed frames from a named bulk sink.

        The callback receives a dictionary mapping frame names to their
        corresponding :py:class:`VisionPipeFrame` instances (with ``.time`` set)
        and the frame sequence number.

        Args:
            sink_name: Name matching a ``bulk_frame_sink_rt("name")`` in the .vsp script.
            callback:  ``callback(frames: dict[str, VisionPipeFrame], seq: int) -> None``
        """
        ...

    # ----------------------------------------------------------------
    # Runtime parameter API (delegated to raw Session)
    # ----------------------------------------------------------------

    def set_param(self, name: str, value: str) -> bool:
        """
        Set a runtime parameter in the running pipeline.

        Args:
            name:  Parameter name (must be declared with ``params`` in the .vsp).
            value: New value as a string (JSON/YAML representations accepted).

        Returns:
            ``True`` on success, ``False`` if param server is not yet ready.
        """
        ...

    def get_param(self, name: str) -> Optional[str]:
        """
        Get the current value of a runtime parameter.

        Returns:
            Current value as a string, or ``None`` if unavailable.
        """
        ...

    def list_params(self) -> dict[str, str]:
        """
        List all declared runtime parameters and their current values.

        Returns:
            Dict of ``{name: value}`` strings.
        """
        ...

    def watch_param(
        self,
        name: str,
        callback: Callable[[str, str], None],
    ) -> int:
        """
        Subscribe to changes of a runtime parameter.

        Args:
            name:     Parameter name or ``"*"`` to watch all.
            callback: ``callback(name: str, value: str) -> None``

        Returns:
            Subscription ID — pass to :py:meth:`unwatch_param` to cancel.
        """
        ...

    def unwatch_param(self, subscription_id: int) -> None:
        """Cancel a param-watch subscription by its ID."""
        ...

    # ----------------------------------------------------------------
    # Lifecycle (delegated to raw Session)
    # ----------------------------------------------------------------

    def spin(self, poll_interval_ms: int = 1) -> None:
        """Block and dispatch frame callbacks until the session ends."""
        ...

    def spin_once(self) -> int:
        """Dispatch pending frames once. Returns number dispatched."""
        ...

    def stop(self, timeout_ms: int = 3000) -> None:
        """Stop the VisionPipe process."""
        ...

    def is_running(self) -> bool:
        """Return ``True`` if the child process is still alive."""
        ...

    def wait_for_exit(self, timeout_ms: int = 0) -> bool:
        """Wait for the process to exit. Returns ``True`` if within timeout."""
        ...

    @property
    def state(self) -> SessionState:
        """Current :py:class:`SessionState`."""
        ...

    @property
    def session_id(self) -> str:
        """Unique session identifier string."""
        ...

    @property
    def exit_code(self) -> int:
        """Exit code of the child process (``-1`` while running)."""
        ...

    @property
    def param_server_port(self) -> int:
        """TCP port of the param server (``0`` if not yet ready)."""
        ...

    # ----------------------------------------------------------------
    # Context-manager / dunder
    # ----------------------------------------------------------------

    def __enter__(self) -> Session: ...
    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None: ...

    def __getattr__(self, name: str) -> object:
        """Delegate unknown attributes to the underlying raw C++ Session."""
        ...

# ---------------------------------------------------------------------------
# VisionPipe
# ---------------------------------------------------------------------------

class VisionPipe:
    """
    Main VisionPipe entry point.

    Wraps the raw C++ :py:class:`pyvisionpipe.VisionPipe` and returns
    :py:class:`Session` objects whose :py:meth:`~Session.grab_frame` method
    returns :py:class:`VisionPipeFrame` instances instead of plain arrays.

    Example::

        import visionpipe

        vp = visionpipe.VisionPipe()

        # From a file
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
            config: Optional :py:class:`VisionPipeConfig`.  Uses defaults when omitted.
        """
        ...

    def run(self, script_path: str) -> Session:
        """
        Run a ``.vsp`` script file and return a :py:class:`Session`.

        Args:
            script_path: Path to the ``.vsp`` file.

        Returns:
            :py:class:`Session` object.
        """
        ...

    def run_string(self, script_str: str) -> Session:
        """
        Run a VisionPipe script from a string.

        Args:
            script_str: The ``.vsp`` script content as a string.

        Returns:
            :py:class:`Session` object.
        """
        ...

    def __getattr__(self, name: str) -> object:
        """Delegate unknown attributes to the underlying raw C++ VisionPipe."""
        ...

    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__: list[str]
