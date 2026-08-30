#ifndef LIBVISIONPIPE_H
#define LIBVISIONPIPE_H

/**
 * @file libvisionpipe.h
 * @brief libvisionpipe - Cross-platform C++ shared library client for VisionPipe
 *
 * Supported platforms: Linux, macOS, Windows
 *
 * This library spawns a VisionPipe process as a sidecar and provides
 * zero-copy frame access to frames produced by frame_sink() items
 * in .vsp scripts.
 *
 * Quick start:
 * @code
 *   #include <libvisionpipe/libvisionpipe.h>
 *
 *   visionpipe::VisionPipe camera;
 *   auto session = camera.run("my_pipeline.vsp");
 *
 *   session->onFrame("output", [](const cv::Mat& frame, uint64_t seq) {
 *       // Process frame...
 *   });
 *
 *   session->spin();  // Block and dispatch frames
 * @endcode
 *
 * The .vsp script should use frame_sink("output") to publish frames:
 * @code
 *   video_cap(0)
 *   resize(640, 480)
 *   frame_sink("output")
 * @endcode
 */

#include <string>
#include <memory>
#include <functional>
#include <vector>
#include <map>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <opencv2/core/mat.hpp>
#include "libvisionpipe/frame_transport.h"

#ifdef VISIONPIPE_IPC_USE_ICEORYX2
#include "extensions/iceoryx/iceoryx_frame_transport.h"
#endif

// Platform-specific process handle type
#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

// Shared library export macros
#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef LIBVISIONPIPE_BUILDING
    #define LIBVISIONPIPE_API __declspec(dllexport)
  #else
    #define LIBVISIONPIPE_API __declspec(dllimport)
  #endif
#else
  #define LIBVISIONPIPE_API __attribute__((visibility("default")))
#endif

namespace visionpipe {

// Forward declarations
#ifndef VISIONPIPE_IPC_USE_ICEORYX2
class FrameShmConsumer;
#endif

// ============================================================================
// Types
// ============================================================================

/**
 * @brief Callback type for frame processing
 * @param frame The received cv::Mat frame (read-only, backed by shared memory)
 * @param frameNumber Monotonically increasing frame counter
 */
using FrameCallback = std::function<void(const cv::Mat& frame, uint64_t frameNumber)>;
using FrameRtCallback = std::function<void(const cv::Mat& frame, uint64_t frameNumber, uint64_t timestampNs)>;
using BulkFrameCallback = std::function<void(const std::map<std::string, cv::Mat>& frames, uint64_t frameNumber, uint64_t timestampNs)>;

/**
 * @brief Callback type for frame-update notifications (no frame data)
 * @param frameNumber Monotonically increasing frame counter of the new frame
 *
 * Lighter-weight alternative to FrameCallback: the callback is invoked
 * whenever the sink produces a new (dirty) frame but does NOT receive the
 * frame itself.  Use Session::grabFrame() inside the callback if you need
 * the actual pixel data.
 */
using FrameUpdateCallback = std::function<void(uint64_t frameNumber)>;

/**
 * @brief Session state
 */
enum class SessionState {
    CREATED,     ///< Session created, not yet started
    STARTING,    ///< VisionPipe process is launching
    RUNNING,     ///< VisionPipe is running and sinks may be active
    STOPPING,    ///< Stop requested, waiting for process to exit
    STOPPED,     ///< VisionPipe process has exited normally
    ERROR        ///< VisionPipe process exited with error
};

/**
 * @brief Configuration for VisionPipe execution
 */
struct LIBVISIONPIPE_API VisionPipeConfig {
#if defined(_WIN32)
    std::string executablePath = "visionpipe.exe"; ///< Path to visionpipe binary
#else
    std::string executablePath = "visionpipe";     ///< Path to visionpipe binary
#endif
    bool verbose = false;                           ///< Pass --verbose to visionpipe
    bool noDisplay = true;                          ///< Pass --no-display (typical for library use)
    std::map<std::string, std::string> params;      ///< Script parameters (--param key=value)
    std::string pipeline;                           ///< Specific pipeline to run (--pipeline name)
    int sinkTimeoutMs = 10000;                      ///< Timeout waiting for frame_sink shm to appear
    /**
     * @brief Redirect visionpipe stdout+stderr to this file path.
     *
     * ""/unset  — inherit the parent's stdout/stderr (default, logs visible)
     * "/dev/null" — suppress all visionpipe output (quiet mode)
     * "/path/to/vp.log" — capture to a log file
     *
     * Only applied on POSIX; ignored on Windows.
     */
    std::string logFile;
};

// ============================================================================
// Session
// ============================================================================

/**
 * @brief Represents a running VisionPipe session (one .vsp file execution)
 *
 * A session manages:
 * - The child visionpipe process
 * - Shared memory connections to frame_sink() outputs
 * - Frame dispatch callbacks
 *
 * Cross-platform: uses fork/exec on POSIX, CreateProcess on Windows.
 */
class LIBVISIONPIPE_API Session {
public:
    ~Session();

    // No copy
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Move OK
    Session(Session&& other) noexcept;
    Session& operator=(Session&& other) noexcept;

    /**
     * @brief Register a callback for frames from a named sink
     * @param sinkName Must match a frame_sink("name") call in the .vsp script
     * @param callback Function to call with each new frame
     *
     * Multiple callbacks can be registered per sink.
     */
    void onFrame(const std::string& sinkName, FrameCallback callback);
    void onFrameRt(const std::string& sinkName, FrameRtCallback callback);

    /**
     * @brief Register a frame-update (dirty) notification for a named sink
     * @param sinkName Must match a frame_sink("name") call in the .vsp script
     * @param callback Function invoked whenever the sink produces a new frame;
     *                 receives only the new frame sequence number, not the frame
     *                 data itself.  Call grabFrame() from inside the callback
     *                 if the pixel data is needed.
     *
     * Multiple callbacks can be registered per sink, and they can be mixed
     * freely with onFrame() callbacks on the same sink.
     */
    void onFrameUpdate(const std::string& sinkName, FrameUpdateCallback callback);

    /**
     * @brief Register a callback for a bulk/packed frame sink.
     */
    void onBulkFrame(const std::string& sinkName, BulkFrameCallback callback);

    /**
     * @brief Grab the latest frame from a sink (polling mode)
     * @param sinkName Sink name
     * @param[out] frame Output Mat
     * @return true if a new frame was obtained
     */
    bool grabFrame(const std::string& sinkName, cv::Mat& frame);
    bool grabFrame(const std::string& sinkName, cv::Mat& frame, uint64_t& timestampNs);

    /**
     * @brief Block and dispatch frame callbacks until the session ends
     * @param pollIntervalMs How often to check for new frames (default: 1ms)
     *
     * This is the main loop for callback-driven usage.
     */
    void spin(int pollIntervalMs = 1);

    /**
     * @brief Dispatch pending frames once (non-blocking)
     * @return Number of frames dispatched
     *
     * Use this in your own event loop instead of spin().
     */
    int spinOnce();

    /**
     * @brief Stop the VisionPipe process
     * @param timeoutMs Max time to wait for graceful shutdown before force kill
     */
    void stop(int timeoutMs = 3000);

    /**
     * @brief Check if visionpipe process is still running
     */
    bool isRunning() const;

    /**
     * @brief Get current session state
     */
    SessionState state() const;

    /**
     * @brief Get the session ID
     */
    const std::string& sessionId() const { return _sessionId; }

    /**
     * @brief Get the exit code of the visionpipe process (-1 if still running)
     */
    int exitCode() const;

    /**
     * @brief Wait for the visionpipe process to exit
     * @param timeoutMs Timeout in ms (0 = wait forever)
     * @return true if process exited within timeout
     */
    bool waitForExit(int timeoutMs = 0);

    // =========================================================================
    // Runtime Parameter Control
    // =========================================================================

    /**
     * @brief Set a runtime parameter in the running VSP script.
     *
     * Connects to the param server in the child visionpipe process and sends
     * a SET command.  The value must be representable as a string.
     *
     * @param name  Parameter name (must match a `params [name:type]` declaration)
     * @param value String representation of the value
     * @return true on success, false if param server is unavailable
     */
    bool setParam(const std::string& name, const std::string& value);

    /**
     * @brief Get the current value of a runtime parameter.
     * @param name    Parameter name
     * @param[out] value  Value as a string
     * @return true on success
     */
    bool getParam(const std::string& name, std::string& value);

    /**
     * @brief List all current runtime parameters.
     * @return Map of name -> value (as strings), empty on failure
     */
    std::map<std::string, std::string> listParams();

    /**
     * @brief Subscribe to changes on a parameter.
     *
     * Opens a persistent TCP connection and dispatches the callback
     * whenever the named parameter changes.
     *
     * @param name     Parameter name, or "*" for all params
     * @param callback Called with (name, new_value_string) on each change
     * @return Subscription ID (pass to unwatchParam())
     */
    uint64_t watchParam(const std::string& name,
                        std::function<void(const std::string& name,
                                           const std::string& value)> callback);

    /**
     * @brief Stop watching a parameter.
     */
    void unwatchParam(uint64_t subscriptionId);

    /**
     * @brief Port of the param server in the child process (0 if unknown).
     */
    int paramServerPort() const { return _paramPort.load(); }

private:
    friend class VisionPipe;

#if defined(_WIN32)
    Session(const std::string& sessionId, HANDLE hProcess, HANDLE hThread,
            const VisionPipeConfig& config);
#else
    Session(const std::string& sessionId, pid_t pid, const VisionPipeConfig& config);
#endif

    struct SinkConnection {
#ifdef VISIONPIPE_IPC_USE_ICEORYX2
        /// Iceoryx2 channel name ("<sessionId>_<sinkName>")
        std::string ioxChannelName;
#else
        std::unique_ptr<FrameShmConsumer> consumer;
#endif
        std::vector<FrameCallback> callbacks;
        std::vector<FrameRtCallback> rtCallbacks;
        std::vector<FrameUpdateCallback> updateCallbacks; ///< Dirty-frame notification callbacks
        std::vector<BulkFrameCallback> bulkCallbacks;
        uint64_t lastDispatchedSeq = 0;
        uint64_t lastTimestampNs = 0;
        bool connected = false;
        /// Timestamp of the last producer-liveness check (throttled to ~1 s)
        std::chrono::steady_clock::time_point lastLivenessCheck{};
        
        std::thread eventThread;
        std::atomic<bool> stopEventThread{false};

        SinkConnection() = default;
        SinkConnection(SinkConnection&& other) noexcept {
            *this = std::move(other);
        }
        SinkConnection& operator=(SinkConnection&& other) noexcept {
            if (this != &other) {
#ifdef VISIONPIPE_IPC_USE_ICEORYX2
                ioxChannelName = std::move(other.ioxChannelName);
#else
                consumer = std::move(other.consumer);
#endif
                callbacks = std::move(other.callbacks);
                rtCallbacks = std::move(other.rtCallbacks);
                updateCallbacks = std::move(other.updateCallbacks);
                bulkCallbacks = std::move(other.bulkCallbacks);
                lastDispatchedSeq = other.lastDispatchedSeq;
                lastTimestampNs = other.lastTimestampNs;
                connected = other.connected;
                lastLivenessCheck = other.lastLivenessCheck;
                eventThread = std::move(other.eventThread);
                stopEventThread.store(other.stopEventThread.load());
            }
            return *this;
        }
    };

    std::string _sessionId;

#if defined(_WIN32)
    HANDLE _hProcess = NULL;
    HANDLE _hThread = NULL;
#else
    pid_t _pid = -1;
#endif

    VisionPipeConfig _config;
    std::atomic<SessionState> _state{SessionState::CREATED};
    int _exitCode = -1;

    std::map<std::string, SinkConnection> _sinks;
    std::atomic<bool> _stopRequested{false};
    std::string _tempScriptPath;  ///< Temp file from runString(), deleted on destruction

    // -----------------------------------------------------------------------
    // Param client state
    // -----------------------------------------------------------------------
    std::atomic<int> _paramPort{0};   ///< Port of child param server (0 = unknown)
    std::thread      _paramPortThread; ///< Probes for the port file in background

    struct WatchSubscription {
        uint64_t  id;
        int       sockFd;
        std::thread thread;
        std::atomic<bool> stop{false};
        std::function<void(const std::string&, const std::string&)> callback;
    };
    std::vector<std::shared_ptr<WatchSubscription>> _watchers;
    std::mutex                                       _watcherMutex;
    std::atomic<uint64_t>                           _nextWatchId{1};

    void startParamPortProbe();
    bool sendParamCommand(const std::string& cmd, std::string& response, int timeoutMs = 3000);

    void connectSink(const std::string& sinkName);
    int dispatchSink(const std::string& sinkName, SinkConnection& sink);
    void checkProcess();
    void cleanupProcess();
    void unpackBulkFrame(const cv::Mat& packedMat, const std::string& bulkSinkName);
    std::recursive_mutex _sinksMutex;
};

// ============================================================================
// VisionPipe (main entry point)
// ============================================================================

/**
 * @brief Main VisionPipe client class
 *
 * Usage:
 * @code
 *   visionpipe::VisionPipe vp;
 *   vp.setExecutablePath("/usr/local/bin/visionpipe");
 *
 *   auto session = vp.run("camera_pipeline.vsp");
 *   session->onFrame("output", myCallback);
 *   session->spin();
 * @endcode
 */
class LIBVISIONPIPE_API VisionPipe {
public:
    VisionPipe();
    explicit VisionPipe(VisionPipeConfig config);
    ~VisionPipe();

    /**
     * @brief Set the path to the visionpipe executable
     */
    void setExecutablePath(const std::string& path);

    /**
     * @brief Set a script parameter (passed as --param key=value)
     */
    void setParam(const std::string& key, const std::string& value);

    /**
     * @brief Set verbose mode
     */
    void setVerbose(bool v);

    /**
     * @brief Set display mode (default: disabled for library usage)
     */
    void setNoDisplay(bool nd);

    /**
     * @brief Get current configuration
     */
    const VisionPipeConfig& config() const { return _config; }

    /**
     * @brief Execute a .vsp file and return a Session
     * @param scriptPath Path to the .vsp file
     * @return Unique pointer to the session. nullptr on launch failure.
     */
    std::unique_ptr<Session> run(const std::string& scriptPath);

    /**
     * @brief Execute a VisionPipe script from a string
     * @param script The .vsp script content as a string
     * @param name Optional name for the temporary script (used in logs)
     * @return Unique pointer to the session. nullptr on launch failure.
     *
     * Internally writes the script to a temporary file and calls run().
     * The temp file is cleaned up when the session is destroyed.
     *
     * @code
     *   visionpipe::VisionPipe vp;
     *   auto session = vp.runString(R"(
     *       video_cap(0)
     *       resize(640, 480)
     *       frame_sink("output")
     *   )");
     * @endcode
     */
    std::unique_ptr<Session> runString(const std::string& script,
                                       const std::string& name = "inline");

    /**
     * @brief Execute a visionpipe command (like "execute") synchronously
     * @param args Command line arguments
     * @return Exit code
     */
    int execute(const std::vector<std::string>& args);

    /**
     * @brief Check if the visionpipe executable is available
     * @return true if executable is found and runnable
     */
    bool isAvailable() const;

    /**
     * @brief Get the version string of the visionpipe executable
     */
    std::string version() const;

private:
    VisionPipeConfig _config;

    std::string generateSessionId() const;
};

} // namespace visionpipe

#endif // LIBVISIONPIPE_H
