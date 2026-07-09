"""
pyvisionpipe — Python type stubs for the pyvisionpipe C++ extension module.

This file is auto-maintained alongside python/pyvisionpipe.cpp.
It enables IDE auto-complete, type-checking (mypy/pyright), and
inline documentation for the pybind11 bindings.

Do NOT import this file directly — import the ``visionpipe`` package instead.
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np

# ---------------------------------------------------------------------------
# SessionState enum
# ---------------------------------------------------------------------------

class SessionState:
    """State of a VisionPipe session."""

    CREATED: SessionState
    """Session created, not yet started."""

    STARTING: SessionState
    """VisionPipe process is launching."""

    RUNNING: SessionState
    """VisionPipe is running and sinks may be active."""

    STOPPING: SessionState
    """Stop requested, waiting for process to exit."""

    STOPPED: SessionState
    """Process exited normally."""

    ERROR: SessionState
    """Process exited with error."""

    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# VisionPipeConfig
# ---------------------------------------------------------------------------

class VisionPipeConfig:
    """Configuration for VisionPipe execution."""

    executable_path: str
    """Path to visionpipe binary (default: ``'visionpipe'``)."""

    verbose: bool
    """Pass ``--verbose`` to visionpipe (default: ``False``)."""

    no_display: bool
    """Pass ``--no-display`` (default: ``True``, typical for library use)."""

    params: dict[str, str]
    """Script parameters dict — each entry is passed as ``--param key=value``."""

    pipeline: str
    """Specific pipeline to run (``--pipeline name``). Empty string = default."""

    sink_timeout_ms: int
    """Timeout (ms) waiting for frame_sink shared memory to appear (default: ``10000``)."""

    log_file: str
    """
    Redirect visionpipe stdout+stderr to this path.

    - ``""``           — inherit parent's stdout/stderr (logs visible, **default**)
    - ``"/dev/null"``  — suppress all visionpipe output (quiet mode)
    - ``"/path/to/vp.log"`` — capture to a log file

    Only applied on POSIX; ignored on Windows.
    """

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class Session:
    """
    A running VisionPipe session.

    Manages the child visionpipe process, shared-memory connections to
    ``frame_sink()`` outputs, and frame-dispatch callbacks.

    Obtain a Session via :py:meth:`VisionPipe.run` or
    :py:meth:`VisionPipe.run_string`.  Sessions support the context-manager
    protocol::

        with vp.run("pipeline.vsp") as session:
            while session.is_running():
                ok, frame = session.grab_frame("output")
                if ok:
                    # frame is a numpy array (H, W[, C])
                    print(frame.shape)
    """

    # ----------------------------------------------------------------
    # Frame access — polling
    # ----------------------------------------------------------------

    def grab_frame(self, sink_name: str) -> tuple[bool, Optional[np.ndarray]]:
        """
        Grab the latest frame from a named sink (polling mode).

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.

        Returns:
            ``(success, frame)`` — ``frame`` is a ``numpy.ndarray`` (H×W×C,
            dtype=uint8 for BGR/BGRA) when ``success`` is ``True``, else ``None``.
        """
        ...

    def grab_frame_rt(
        self, sink_name: str
    ) -> tuple[bool, Optional[np.ndarray], int]:
        """
        Grab the latest frame from a named sink with a nanosecond timestamp.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.

        Returns:
            ``(success, frame, timestamp_ns)`` — ``timestamp_ns`` is the
            publication timestamp in nanoseconds since epoch.
        """
        ...

    # ----------------------------------------------------------------
    # Frame access — callbacks
    # ----------------------------------------------------------------

    def on_frame(
        self,
        sink_name: str,
        callback: Callable[[np.ndarray, int], None],
    ) -> None:
        """
        Register a callback for frames from a named sink.

        The callback is invoked on the spin/dispatch thread with the GIL held.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.
            callback:  ``callback(frame: numpy.ndarray, seq: int) -> None``
        """
        ...

    def on_frame_rt(
        self,
        sink_name: str,
        callback: Callable[[np.ndarray, int, int], None],
    ) -> None:
        """
        Register a real-time callback for frames including the publication timestamp.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.
            callback:  ``callback(frame: numpy.ndarray, seq: int, timestamp_ns: int) -> None``
        """
        ...

    def on_frame_update(
        self,
        sink_name: str,
        callback: Callable[[int], None],
    ) -> None:
        """
        Register a lightweight dirty-frame notification for a named sink.

        The callback is invoked whenever the sink produces a new frame but does
        **not** receive the frame data.  Call :py:meth:`grab_frame` from inside
        the callback if pixel data is needed.

        Args:
            sink_name: Name matching a ``frame_sink("name")`` in the .vsp script.
            callback:  ``callback(seq: int) -> None``
        """
        ...

    # ----------------------------------------------------------------
    # Spin / event loop
    # ----------------------------------------------------------------

    def spin(self, poll_interval_ms: int = 1) -> None:
        """
        Block and dispatch frame callbacks until the session ends.

        Releases the GIL internally so other Python threads can run.

        Args:
            poll_interval_ms: How often to poll for new frames (default: ``1`` ms).
        """
        ...

    def spin_once(self) -> int:
        """
        Dispatch pending frames once (non-blocking).

        Returns:
            Number of frames dispatched across all sinks.
        """
        ...

    # ----------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------

    def stop(self, timeout_ms: int = 3000) -> None:
        """
        Stop the VisionPipe process.

        Args:
            timeout_ms: Max time to wait for graceful shutdown before force-kill
                        (default: ``3000`` ms).
        """
        ...

    def is_running(self) -> bool:
        """Return ``True`` if the visionpipe child process is still alive."""
        ...

    @property
    def state(self) -> SessionState:
        """Current session state."""
        ...

    @property
    def session_id(self) -> str:
        """Unique session identifier string."""
        ...

    @property
    def exit_code(self) -> int:
        """
        Exit code of the visionpipe process.

        Returns ``-1`` while the process is still running.
        """
        ...

    def wait_for_exit(self, timeout_ms: int = 0) -> bool:
        """
        Wait for the visionpipe process to exit.

        Releases the GIL internally.

        Args:
            timeout_ms: Timeout in milliseconds. ``0`` means wait indefinitely.

        Returns:
            ``True`` if the process exited within the timeout, ``False`` otherwise.
        """
        ...

    # ----------------------------------------------------------------
    # Runtime parameter API
    # ----------------------------------------------------------------

    def set_param(self, name: str, value: str) -> bool:
        """
        Set a runtime parameter in the running pipeline.

        Connects to the param server in the child process and sends a SET command.
        The parameter must be declared in the .vsp script with a ``params`` block.

        Args:
            name:  Parameter name.
            value: New value as a string (JSON/YAML representations are accepted).

        Returns:
            ``True`` on success, ``False`` if the param server is not yet ready.
        """
        ...

    def get_param(self, name: str) -> Optional[str]:
        """
        Get the current value of a runtime parameter.

        Args:
            name: Parameter name.

        Returns:
            Current value as a string, or ``None`` if unavailable.
        """
        ...

    def list_params(self) -> dict[str, str]:
        """
        List all declared runtime parameters and their current values.

        Returns:
            Dict mapping parameter names to their current string values.
            Returns an empty dict if the param server is unreachable.
        """
        ...

    def watch_param(
        self,
        name: str,
        callback: Callable[[str, str], None],
    ) -> int:
        """
        Subscribe to changes of a runtime parameter.

        Opens a persistent TCP connection; the callback is dispatched on a
        background thread whenever the named parameter changes inside the pipeline.

        Args:
            name:     Parameter name, or ``"*"`` to watch all parameters.
            callback: ``callback(name: str, value: str) -> None``

        Returns:
            Subscription ID — pass to :py:meth:`unwatch_param` to cancel.
        """
        ...

    def unwatch_param(self, subscription_id: int) -> None:
        """
        Cancel a param-watch subscription.

        Args:
            subscription_id: ID returned by :py:meth:`watch_param`.
        """
        ...

    @property
    def param_server_port(self) -> int:
        """
        TCP port of the pipeline's param server.

        Returns ``0`` if the server is not yet ready.
        """
        ...

    # ----------------------------------------------------------------
    # Context-manager / dunder
    # ----------------------------------------------------------------

    def __enter__(self) -> Session: ...
    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# VisionPipe
# ---------------------------------------------------------------------------

class VisionPipe:
    """
    Main VisionPipe client class.

    Launches VisionPipe pipelines as a child process and returns
    :py:class:`Session` objects for accessing frames via shared memory.

    Example::

        import visionpipe

        vp = visionpipe.VisionPipe()
        session = vp.run("camera_pipeline.vsp")

        while session.is_running():
            ok, frame = session.grab_frame("output")
            if ok:
                print(f"Got frame: {frame.shape}")

        session.stop()
    """

    def __init__(self, config: Optional[VisionPipeConfig] = None) -> None:
        """
        Create a VisionPipe instance.

        Args:
            config: Optional :py:class:`VisionPipeConfig`.  Uses defaults when omitted.
        """
        ...

    def set_executable_path(self, path: str) -> None:
        """
        Set the path to the visionpipe executable.

        Args:
            path: Absolute or relative path, or bare name resolvable from ``PATH``.
        """
        ...

    def set_param(self, key: str, value: str) -> None:
        """
        Set a script parameter (passed as ``--param key=value`` at launch time).

        Args:
            key:   Parameter name.
            value: Parameter value string.
        """
        ...

    def set_verbose(self, verbose: bool) -> None:
        """
        Enable or disable verbose logging in the visionpipe child process.

        Args:
            verbose: ``True`` to enable.
        """
        ...

    def set_no_display(self, no_display: bool) -> None:
        """
        Enable or disable the display window in the child process.

        Args:
            no_display: ``True`` to suppress display (default for library use).
        """
        ...

    @property
    def config(self) -> VisionPipeConfig:
        """Current :py:class:`VisionPipeConfig` (read-only)."""
        ...

    def run(self, script_path: str) -> Session:
        """
        Run a ``.vsp`` script file and return a Session.

        Args:
            script_path: Path to the ``.vsp`` file.

        Returns:
            :py:class:`Session` object.

        Raises:
            RuntimeError: If the session failed to launch.
        """
        ...

    def run_string(self, script: str, name: str = "inline") -> Session:
        """
        Run a VisionPipe script from a string.

        The script is written to a temporary file and executed.  The temp file
        is cleaned up when the :py:class:`Session` is destroyed.

        Args:
            script: The ``.vsp`` script content as a string.
            name:   Optional name used in log messages (default: ``"inline"``).

        Returns:
            :py:class:`Session` object.

        Raises:
            RuntimeError: If the session failed to launch.
        """
        ...

    def execute(self, args: list[str]) -> int:
        """
        Execute a visionpipe command synchronously (like invoking the CLI).

        Releases the GIL during execution.

        Args:
            args: Command-line argument list (e.g. ``["run", "pipeline.vsp"]``).

        Returns:
            Process exit code.
        """
        ...

    def is_available(self) -> bool:
        """
        Check if the visionpipe executable is available and runnable.

        Returns:
            ``True`` if the executable was found in the configured path or ``PATH``.
        """
        ...

    def version(self) -> str:
        """
        Get the version string of the visionpipe executable.

        Returns:
            Version string (e.g. ``"1.15.0"``).
        """
        ...

    def __repr__(self) -> str: ...
