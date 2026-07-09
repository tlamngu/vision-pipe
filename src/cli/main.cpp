/**
 * VisionPipe CLI - Main entry point
 * 
 * A full-featured command-line interface for VisionPipe runtime.
 * 
 * Usage:
 *   visionpipe run <script.vsp> [--param key=value ...] [--verbose]
 *   visionpipe docs [--output <dir>] [--format html|md]
 *   visionpipe validate <script.vsp> [--verbose]
 *   visionpipe version
 *   visionpipe help
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <csignal>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <mutex>
#include <atomic>
#include <functional>

#if defined(__linux__) || defined(__APPLE__)
  #define REPL_CON_SUPPORTED 1
  #include <termios.h>
  #include <unistd.h>
  #include <sys/select.h>
#else
  #define REPL_CON_SUPPORTED 0
#endif

#include <opencv2/videoio/registry.hpp>

#include "interpreter/runtime.h"
#include "interpreter/lexer.h"
#include "interpreter/parser.h"

// TCP client helpers for the 'params' subcommand
#if defined(_WIN32)
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using ParamSockFd = SOCKET;
  #define PARAM_CLOSE_SOCK closesocket
#else
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <arpa/inet.h>
  #include <unistd.h>
  using ParamSockFd = int;
  #define PARAM_CLOSE_SOCK ::close
#endif

#include <opencv2/core.hpp>
#include <thread>

using namespace visionpipe;

// ============================================================================
// Global state
// ============================================================================
static std::atomic<bool> g_running{true};
static std::atomic<bool> g_paused{false};
static Runtime* g_runtime = nullptr;  // Set before signal registration

static void inspectMat(const std::string& name, const cv::Mat& mat) {
    if (mat.empty()) {
        std::cout << "Matrix '" << name << "' is empty." << std::endl;
        return;
    }
    std::cout << "Matrix '" << name << "' details:" << std::endl;
    std::cout << "  Dimensions: " << mat.dims << "D" << std::endl;
    std::cout << "  Rows x Cols: " << mat.rows << " x " << mat.cols << std::endl;
    std::cout << "  Channels: " << mat.channels() << std::endl;
    
    // Type description
    std::string typeStr;
    int depth = mat.depth();
    switch (depth) {
        case CV_8U:  typeStr = "8U"; break;
        case CV_8S:  typeStr = "8S"; break;
        case CV_16U: typeStr = "16U"; break;
        case CV_16S: typeStr = "16S"; break;
        case CV_32S: typeStr = "32S"; break;
        case CV_32F: typeStr = "32F"; break;
        case CV_64F: typeStr = "64F"; break;
        default:     typeStr = "UserType"; break;
    }
    typeStr += "C" + std::to_string(mat.channels());
    std::cout << "  Type: " << typeStr << " (depth code: " << depth << ")" << std::endl;
    std::cout << "  Element size: " << mat.elemSize() << " bytes" << std::endl;
    std::cout << "  Total elements: " << mat.total() << std::endl;
    std::cout << "  Continuous: " << (mat.isContinuous() ? "Yes" : "No") << std::endl;
    
    if (mat.dims == 2 && mat.total() > 0) {
        if (mat.channels() == 1) {
            double minVal = 0, maxVal = 0;
            cv::Point minLoc, maxLoc;
            cv::minMaxLoc(mat, &minVal, &maxVal, &minLoc, &maxLoc);
            std::cout << "  Min: " << minVal << " at " << minLoc << std::endl;
            std::cout << "  Max: " << maxVal << " at " << maxLoc << std::endl;
            cv::Scalar mean = cv::mean(mat);
            std::cout << "  Mean: " << mean[0] << std::endl;
        } else {
            cv::Scalar mean = cv::mean(mat);
            std::cout << "  Mean (channel-wise): ";
            for (int c = 0; c < mat.channels() && c < 4; ++c) {
                std::cout << "C" << c << "=" << mean[c] << " ";
            }
            std::cout << std::endl;
        }
        
        std::cout << "  Data sample (top-left 5x5):" << std::endl;
        int maxR = std::min(mat.rows, 5);
        int maxC = std::min(mat.cols, 5);
        for (int r = 0; r < maxR; ++r) {
            std::cout << "    ";
            for (int c = 0; c < maxC; ++c) {
                if (mat.channels() == 1) {
                    if (depth == CV_8U) std::cout << (int)mat.at<uchar>(r, c) << " ";
                    else if (depth == CV_32F) std::cout << mat.at<float>(r, c) << " ";
                    else if (depth == CV_64F) std::cout << mat.at<double>(r, c) << " ";
                    else std::cout << "? ";
                } else if (mat.channels() == 3) {
                    if (depth == CV_8U) {
                        auto v = mat.at<cv::Vec3b>(r, c);
                        std::cout << "[" << (int)v[0] << "," << (int)v[1] << "," << (int)v[2] << "] ";
                    } else if (depth == CV_32F) {
                        auto v = mat.at<cv::Vec3f>(r, c);
                        std::cout << "[" << v[0] << "," << v[1] << "," << v[2] << "] ";
                    } else {
                        std::cout << "[?,?.?] ";
                    }
                } else {
                    std::cout << "... ";
                }
            }
            std::cout << std::endl;
        }
    }
}

static std::string escapeWireString(const std::string& input) {
    std::string out;
    for (char c : input) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    return out;
}

#if REPL_CON_SUPPORTED

class REPLConsole;

class REPLStreambuf : public std::streambuf {
public:
    REPLStreambuf(std::ostream& stream, REPLConsole* console, bool isStderr)
        : m_stream(stream), m_console(console), m_isStderr(isStderr) {
        m_oldBuf = m_stream.rdbuf(this);
    }
    
    ~REPLStreambuf() {
        m_stream.rdbuf(m_oldBuf);
    }
    
    std::streambuf* oldBuf() const { return m_oldBuf; }

protected:
    int overflow(int c) override;
    std::streamsize xsputn(const char* s, std::streamsize n) override;
    int sync() override;

private:
    std::ostream& m_stream;
    REPLConsole* m_console;
    bool m_isStderr;
    std::streambuf* m_oldBuf;
    std::string m_buffer;
};

class REPLConsole {
public:
    REPLConsole(Runtime& runtime, std::atomic<bool>& runFinished,
                std::function<void(const std::string&)> commandExecutor)
        : m_runtime(&runtime), m_runFinished(&runFinished), m_commandExecutor(commandExecutor) {
        m_prompt = "visionpipe> ";
        m_cursorPos = 0;
        m_historyIndex = 0;
        m_isExecutingCommand = false;
        m_originalStdoutBuf = std::cout.rdbuf();
        m_originalStderrBuf = std::cerr.rdbuf();
        loadHistory();
    }
    
    ~REPLConsole() {}
    
    void handleLogOutput(const std::string& logLine, std::streambuf* destBuf) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_isExecutingCommand) {
            destBuf->sputn(logLine.c_str(), logLine.length());
        } else {
            destBuf->sputn("\r\x1b[2K", 6);
            destBuf->sputn(logLine.c_str(), logLine.length());
            std::string out = m_prompt + m_input;
            int col = m_prompt.length() + m_cursorPos + 1;
            out += "\r\x1b[" + std::to_string(col) + "G";
            destBuf->sputn(out.c_str(), out.length());
        }
    }
    
    void run() {
        if (!isatty(STDIN_FILENO)) {
            std::string line;
            while (!m_runFinished->load() && g_running.load()) {
                std::cout << m_prompt << std::flush;
                if (!std::getline(std::cin, line)) break;
                if (line.empty()) continue;
                m_isExecutingCommand = true;
                m_commandExecutor(line);
                m_isExecutingCommand = false;
            }
            return;
        }
        
        struct termios orig_termios;
        tcgetattr(STDIN_FILENO, &orig_termios);
        
        struct termios raw = orig_termios;
        raw.c_lflag &= ~(ECHO | ICANON | ISIG | IEXTEN);
        raw.c_iflag &= ~(IXON | ICRNL);
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
        
        REPLStreambuf stdoutRedirect(std::cout, this, false);
        REPLStreambuf stderrRedirect(std::cerr, this, true);
        
        redrawInputLine();
        
        char c;
        while (!m_runFinished->load() && g_running.load()) {
            struct timeval tv;
            tv.tv_sec = 0;
            tv.tv_usec = 100000; // 100ms
            fd_set fds;
            FD_ZERO(&fds);
            FD_SET(STDIN_FILENO, &fds);
            
            int ret = select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv);
            if (ret < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (ret == 0) continue;
            
            if (read(STDIN_FILENO, &c, 1) <= 0) break;
            
            if (c == 3) { // Ctrl+C
                m_originalStdoutBuf->sputn("\n[VisionPipe] Stopping pipeline...\n", 35);
                m_runtime->stop();
                break;
            } else if (c == 4) { // Ctrl+D
                break;
            } else if (c == 9) { // Tab
                handleTabCompletion();
            } else if (c == 127 || c == 8) { // Backspace
                if (m_cursorPos > 0) {
                    m_input.erase(m_cursorPos - 1, 1);
                    m_cursorPos--;
                    redrawInputLine();
                }
            } else if (c == '\x1b') {
                char c2 = 0;
                if (read(STDIN_FILENO, &c2, 1) > 0 && c2 == '[') {
                    char c3 = 0;
                    if (read(STDIN_FILENO, &c3, 1) > 0) {
                        if (c3 == 'A') { // Up
                            handleHistoryUp();
                        } else if (c3 == 'B') { // Down
                            handleHistoryDown();
                        } else if (c3 == 'C') { // Right
                            if (m_cursorPos < m_input.length()) {
                                m_cursorPos++;
                                redrawInputLine();
                            }
                        } else if (c3 == 'D') { // Left
                            if (m_cursorPos > 0) {
                                m_cursorPos--;
                                redrawInputLine();
                            }
                        } else if (c3 == '3') { // Delete
                            char c4 = 0;
                            if (read(STDIN_FILENO, &c4, 1) > 0 && c4 == '~') {
                                if (m_cursorPos < m_input.length()) {
                                    m_input.erase(m_cursorPos, 1);
                                    redrawInputLine();
                                }
                            }
                        }
                    }
                }
            } else if (c == 10 || c == 13) { // Enter
                std::string cmd = m_input;
                saveHistory(cmd);
                
                m_originalStdoutBuf->sputn("\n", 1);
                
                if (!cmd.empty()) {
                    m_isExecutingCommand = true;
                    m_commandExecutor(cmd);
                    m_isExecutingCommand = false;
                }
                
                m_input.clear();
                m_cursorPos = 0;
                redrawInputLine();
            } else if (c >= 32 && c <= 126) {
                m_input.insert(m_cursorPos, 1, c);
                m_cursorPos++;
                redrawInputLine();
            }
        }
        
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
        m_originalStdoutBuf->sputn("\n", 1);
    }

private:
    void redrawInputLine() {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::string out = "\r\x1b[2K" + m_prompt + m_input;
        int col = m_prompt.length() + m_cursorPos + 1;
        out += "\r\x1b[" + std::to_string(col) + "G";
        m_originalStdoutBuf->sputn(out.c_str(), out.length());
    }

    std::string getHistoryFilePath() {
        const char* home = getenv("HOME");
        if (home) {
            return std::string(home) + "/.visionpipe_history";
        }
        return ".visionpipe_history";
    }

    void loadHistory() {
        std::ifstream fs(getHistoryFilePath());
        if (!fs.is_open()) return;
        std::string line;
        while (std::getline(fs, line)) {
            if (!line.empty()) {
                m_history.push_back(line);
            }
        }
        m_historyIndex = m_history.size();
    }

    void saveHistory(const std::string& cmd) {
        if (cmd.empty()) return;
        if (!m_history.empty() && m_history.back() == cmd) {
            m_historyIndex = m_history.size();
            return;
        }
        m_history.push_back(cmd);
        m_historyIndex = m_history.size();
        
        std::ofstream fs(getHistoryFilePath(), std::ios::app);
        if (fs.is_open()) {
            fs << cmd << "\n";
        }
    }

    void handleHistoryUp() {
        if (m_history.empty()) return;
        if (m_historyIndex == m_history.size()) {
            m_tempInput = m_input;
        }
        if (m_historyIndex > 0) {
            m_historyIndex--;
            m_input = m_history[m_historyIndex];
            m_cursorPos = m_input.length();
            redrawInputLine();
        }
    }

    void handleHistoryDown() {
        if (m_historyIndex < m_history.size()) {
            m_historyIndex++;
            if (m_historyIndex == m_history.size()) {
                m_input = m_tempInput;
            } else {
                m_input = m_history[m_historyIndex];
            }
            m_cursorPos = m_input.length();
            redrawInputLine();
        }
    }

    void handleTabCompletion();

    Runtime* m_runtime;
    std::atomic<bool>* m_runFinished;
    std::function<void(const std::string&)> m_commandExecutor;
    
    std::string m_prompt;
    std::string m_input;
    std::string m_tempInput;
    size_t m_cursorPos;
    
    std::vector<std::string> m_history;
    size_t m_historyIndex;
    
    std::streambuf* m_originalStdoutBuf;
    std::streambuf* m_originalStderrBuf;
    
    std::mutex m_mutex;
    bool m_isExecutingCommand;
};

int REPLStreambuf::overflow(int c) {
    if (c == EOF) return c;
    m_buffer += static_cast<char>(c);
    if (c == '\n') {
        m_console->handleLogOutput(m_buffer, m_oldBuf);
        m_buffer.clear();
    }
    return c;
}

std::streamsize REPLStreambuf::xsputn(const char* s, std::streamsize n) {
    for (std::streamsize i = 0; i < n; ++i) {
        overflow(s[i]);
    }
    return n;
}

int REPLStreambuf::sync() {
    if (!m_buffer.empty()) {
        m_console->handleLogOutput(m_buffer, m_oldBuf);
        m_buffer.clear();
    }
    return 0;
}

void REPLConsole::handleTabCompletion() {
    std::string context = m_input.substr(0, m_cursorPos);
    size_t lastSpace = context.find_last_of(" =");
    std::string prefix;
    std::string contextBefore;
    if (lastSpace != std::string::npos) {
        prefix = context.substr(lastSpace + 1);
        contextBefore = context.substr(0, lastSpace + 1);
    } else {
        prefix = context;
    }
    
    std::vector<std::string> candidates;
    
    if (context.rfind("params get ", 0) == 0) {
        std::string pPrefix = context.substr(11);
        if (auto store = m_runtime->interpreter().paramStore()) {
            for (const auto& [name, _] : store->list()) {
                if (name.rfind(pPrefix, 0) == 0) {
                    candidates.push_back(name);
                }
            }
        }
        contextBefore = "params get ";
        prefix = pPrefix;
    } else if (context.rfind("params set ", 0) == 0) {
        std::string pPrefix = context.substr(11);
        size_t eqPos = pPrefix.find('=');
        if (eqPos == std::string::npos) {
            if (auto store = m_runtime->interpreter().paramStore()) {
                for (const auto& [name, _] : store->list()) {
                    if (name.rfind(pPrefix, 0) == 0) {
                        candidates.push_back(name + "=");
                    }
                }
            }
            contextBefore = "params set ";
            prefix = pPrefix;
        }
    } else if (context.rfind("params ", 0) == 0) {
        std::string sub = context.substr(7);
        std::vector<std::string> subs = {"list", "get", "set"};
        for (const auto& s : subs) {
            if (s.rfind(sub, 0) == 0) {
                candidates.push_back(s);
            }
        }
        contextBefore = "params ";
        prefix = sub;
    } else if (context.rfind("inspect ", 0) == 0) {
        std::string varPrefix = context.substr(8);
        for (const auto& name : m_runtime->interpreter().getVariableNames()) {
            if (name.rfind(varPrefix, 0) == 0) {
                candidates.push_back(name);
            }
        }
        contextBefore = "inspect ";
        prefix = varPrefix;
    } else if (context.find(' ') == std::string::npos) {
        std::vector<std::string> cmds = {
            "help", "params", "inspect", "throughput", "quit", "exit"
        };
        for (const auto& hName : m_runtime->interpreter().getCliHookNames()) {
            cmds.push_back(hName);
        }
        for (const auto& c : cmds) {
            if (c.rfind(prefix, 0) == 0) {
                candidates.push_back(c);
            }
        }
    }
    
    if (candidates.empty()) return;
    
    if (candidates.size() == 1) {
        std::string completion = candidates[0];
        m_input = contextBefore + completion + m_input.substr(m_cursorPos);
        m_cursorPos = contextBefore.length() + completion.length();
        redrawInputLine();
    } else {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_originalStdoutBuf->sputn("\n", 1);
        std::string listStr = "Suggestions: ";
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (i > 0) listStr += "  ";
            listStr += candidates[i];
        }
        listStr += "\n";
        m_originalStdoutBuf->sputn(listStr.c_str(), listStr.length());
        
        std::string out = m_prompt + m_input;
        int col = m_prompt.length() + m_cursorPos + 1;
        out += "\r\x1b[" + std::to_string(col) + "G";
        m_originalStdoutBuf->sputn(out.c_str(), out.length());
    }
}

#endif

// Signal handler implementation

void signalHandler(int signum) {
    (void)signum;
    if (g_paused.load()) {
        // Force-quit: kill the entire foreground process group (parent + all
        // exec_fork children) before exiting.  This prevents children from
        // becoming orphans when _exit() bypasses the Interpreter destructor
        // (which would normally SIGKILL stragglers via shutdownForkChildren).
        // kill(0, SIGKILL) sends SIGKILL to every process in the process
        // group of the caller — async-signal-safe per POSIX.
        ::kill(0, SIGKILL);
        // Unreachable: SIGKILL was sent to us too.  Fallback just in case.
        _exit(1);
    }
    g_running.store(false);
    // Tell the runtime/interpreter to stop its loops immediately
    if (g_runtime) {
        g_runtime->stop();
    }
    std::cout << "\n[VisionPipe] Stopping pipeline (press Ctrl+C again to force)..." << std::endl;
    g_paused.store(true);
}

// ============================================================================
// CLI Options
// ============================================================================

struct CLIOptions {
    std::string command;
    std::string scriptPath;
    std::map<std::string, std::string> params;
    std::string outputDir = ".";
    std::string outputFormat = "html";
    std::string pipelineName;  // Specific pipeline to run
    std::string executeItem;   // Item to execute (single-line shorthand)
    std::vector<std::string> extraArgs; // Extra positional args after the main one
    bool verbose = false;
    bool quiet = false;
    bool help = false;
    bool showFps = true;
    bool enableDisplay = true;
    bool fpsCounting = false;  // Only count frames when explicitly enabled
    double targetFps = 0;  // 0 = unlimited
    int port = 8080;       // For docs server
    bool throughputMode = false;            // Debug throughput profiling
    double throughputIntervalSec = 1.0;    // Print interval for throughput table
    bool latencyMode = false;              // Latency percentile reporting (p50/p95/p99)
    bool cliMode = false;                  // Run with interactive CLI REPL
};

// ============================================================================
// Usage and version
// ============================================================================

void printBanner() {
    std::cout << R"(
 _    ___      _             ____  _            
| |  / (_)____(_)___  ____  / __ \(_)___  ___   
| | / / / ___/ / __ \/ __ \/ /_/ / / __ \/ _ \
| |/ / (__  ) / /_/ / / / / ____/ / /_/ /  __/  
|___/_/____/_/\____/_/ /_/_/   /_/ .___/\___/   
                                /_/             
)" << std::endl;

    // VISIONPIPE_VERSION should be provided by CMake (e.g. add_definitions(-DVISIONPIPE_VERSION=\"${PROJECT_VERSION}\"))
#ifndef VISIONPIPE_VERSION
#define VISIONPIPE_VERSION "v1.16.0"
#endif

    std::cout << " Turbo Eddition for ARMs " << VISIONPIPE_VERSION << std::endl;
}

void printUsage() {
    std::cout << R"(
VisionPipe - Vision Processing Pipeline Runtime
================================================

Usage:
  visionpipe <command> [options]

Commands:
  run <script.vsp>    Execute a VisionPipe script
  validate <script>   Validate script syntax without executing
  params <pid>        Inspect / control a running pipeline's runtime params
  docs                Generate documentation for interpreter items
  version             Show version information
  help                Show this help message
  execute [code]      Execute VisionPipe code directly
  repl                Start an interactive multiline REPL session

Run Options:
  --param, -p key=value    Set initial pipeline parameter (repeatable)
  --pipeline, -P name      Run specific pipeline (default: first or 'main')
  --verbose, -v            Enable verbose output
  --quiet, -q              Suppress non-error output
  --no-display             Disable display windows
  --fps <rate>             Target frame rate (0 = unlimited)
  --fps-counting           Enable frame counting (disabled by default for long-running pipelines)
  --cli                    Start interactive CLI shell while running the pipeline
  --throughput             Enable debug throughput mode (calls/s, avg/min/max ms per pipeline)
  --throughput-interval N  Refresh interval in seconds (default: 1.0, requires --throughput)
  --latency                Enable latency percentile mode (p50/p95/p99/max per pipeline,
                           includes exec_fork child processes via shared-memory arena)

Execute Options:
  visionpipe execute 'code'        Execute a single-line item call
  visionpipe execute -             Read full VSP source from stdin
  visionpipe execute               Read full VSP source from stdin (same as -)
  echo 'code' | visionpipe execute Read piped code as VSP body statements
  visionpipe execute << 'EOF'      Heredoc with multiline VSP body statements
    resize(640, 480)
    imshow("window")
  EOF

Docs Options:
  --output, -o <dir>       Output directory (default: current)
  --format, -f <fmt>       Output format: html, md, json (default: html)

Serve Options:
  --port <num>             Port for docs server (default: 8080)

Examples:
  visionpipe run stereo.vsp
  visionpipe run stereo.vsp --param brightness=75 --param gain=1.5
  visionpipe validate mypipeline.vsp
  visionpipe params 12345              # interactive REPL for PID 12345
  visionpipe params 12345 list         # list all runtime params
  visionpipe params 12345 get brightness
  visionpipe params 12345 set brightness=80
  visionpipe docs --output ./docs --format html
  visionpipe serve --port 3000
  visionpipe execute 'libcam_list_controls()'
  visionpipe execute -                 # read full .vsp source from stdin
  visionpipe repl                      # interactive multiline REPL

Environment Variables:
  VISIONPIPE_LOG_LEVEL     Set log level (debug, info, warn, error)
  VISIONPIPE_CACHE_DIR     Set cache directory for computed calibration data

)" << std::endl;
}

void printVersion() {
    std::cout << "VisionPipe Standard Edition " << VISIONPIPE_VERSION << std::endl;
    std::cout << "Build: " << __DATE__ << " " << __TIME__ << std::endl;
    std::cout << "OpenCV: " << CV_VERSION << std::endl;
    std::cout << std::endl;
    
    std::cout << "Core Features:" << std::endl;
    std::cout << "  + OpenCV image processing" << std::endl;
    std::cout << "  + Multi-threaded pipeline execution" << std::endl;
    std::cout << "  + VSP script interpreter" << std::endl;
    
#ifdef VISIONPIPE_FASTCV_ENABLED
    std::cout << "  + FastCV acceleration" << std::endl;
#endif
#ifdef VISIONPIPE_ICEORYX2_ENABLED
    std::cout << "  + Iceoryx2 IPC (publish_frame, subscribe_frame)" << std::endl;
#endif
#ifdef VISIONPIPE_CUDA_ENABLED
    std::cout << "  + CUDA GPU acceleration" << std::endl;
#endif
#ifdef VISIONPIPE_OPENCL_ENABLED
    std::cout << "  + OpenCL acceleration" << std::endl;
#endif
#ifdef LIBCAMERA_BACKEND
    std::cout << "  + LibCamera camera support" << std::endl;
#endif

    std::cout << "\nBackend Capabilities:" << std::endl;
    
    // Check GStreamer support in OpenCV
    bool hasGStreamer = cv::videoio_registry::hasBackend(cv::CAP_GSTREAMER);
    std::cout << "  - GStreamer: " << (hasGStreamer ? "[YES]" : "[NO]") << std::endl;
    
    // Check V4L2 support
    bool hasV4L2 = cv::videoio_registry::hasBackend(cv::CAP_V4L2);
    std::cout << "  - V4L2:      " << (hasV4L2 ? "[YES]" : "[NO]") << std::endl;
    
    // Check FFMPEG support
    bool hasFFMPEG = cv::videoio_registry::hasBackend(cv::CAP_FFMPEG);
    std::cout << "  - FFMPEG:    " << (hasFFMPEG ? "[YES]" : "[NO]") << std::endl;

#ifdef _WIN32
    bool hasDShow = cv::videoio_registry::hasBackend(cv::CAP_DSHOW);
    std::cout << "  - MSMF/DShow: " << (hasDShow ? "[YES]" : "[NO]") << std::endl;
#endif
}

// ============================================================================
// Argument parsing
// ============================================================================

CLIOptions parseArgs(int argc, char* argv[]) {
    CLIOptions opts;
    
    if (argc < 2) {
        opts.help = true;
        return opts;
    }
    
    opts.command = argv[1];

    // 'params' subcommand handles its own arguments in cmdParams()
    if (opts.command == "params") {
        return opts;
    }

    if (opts.command == "execute" && argc > 2) {
        // Collect all non-flag positional args after 'execute' as the code body.
        // Multiple args are joined with newlines so the user can pass
        // each pipeline statement as a separate quoted shell argument.
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--verbose" || a == "-v") { opts.verbose = true; continue; }
            if (a == "--quiet"   || a == "-q") { opts.quiet   = true; continue; }
            if (opts.executeItem.empty()) {
                opts.executeItem = a;
            } else {
                opts.executeItem += "\n" + a;
            }
        }
    }
    if (opts.command == "repl") {
        // repl has no positional args; flags are parsed in the loop below.
    }
    
    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "--help" || arg == "-h") {
            opts.help = true;
        } else if (arg == "--verbose" || arg == "-v") {
            opts.verbose = true;
        } else if (arg == "--quiet" || arg == "-q") {
            opts.quiet = true;
        } else if (arg == "--no-display") {
            opts.enableDisplay = false;
        } else if ((arg == "--param" || arg == "-p") && i + 1 < argc) {
            std::string param = argv[++i];
            size_t eq = param.find('=');
            if (eq != std::string::npos) {
                opts.params[param.substr(0, eq)] = param.substr(eq + 1);
            } else {
                std::cerr << "Warning: Invalid param format (expected key=value): " << param << std::endl;
            }
        } else if ((arg == "--pipeline" || arg == "-P") && i + 1 < argc) {
            opts.pipelineName = argv[++i];
        } else if ((arg == "--output" || arg == "-o") && i + 1 < argc) {
            opts.outputDir = argv[++i];
        } else if ((arg == "--format" || arg == "-f") && i + 1 < argc) {
            opts.outputFormat = argv[++i];
        } else if (arg == "--fps" && i + 1 < argc) {
            opts.targetFps = std::stod(argv[++i]);
        } else if (arg == "--fps-counting") {
            opts.fpsCounting = true;
        } else if (arg == "--throughput") {
            opts.throughputMode = true;
        } else if (arg == "--throughput-interval" && i + 1 < argc) {
            opts.throughputIntervalSec = std::stod(argv[++i]);
        } else if (arg == "--latency") {
            opts.latencyMode = true;
        } else if (arg == "--cli") {
            opts.cliMode = true;
        } else if (arg == "--port" && i + 1 < argc) {
            opts.port = std::stoi(argv[++i]);
        } else if (arg[0] != '-' && opts.scriptPath.empty()) {
            opts.scriptPath = arg;
        } else if (arg[0] != '-') {
            std::cerr << "Warning: Ignoring extra argument: " << arg << std::endl;
        } else {
            std::cerr << "Warning: Unknown option: " << arg << std::endl;
        }
    }
    
    return opts;
}

// ============================================================================
// File utilities
// ============================================================================

std::string readFile(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

bool fileExists(const std::string& path) {
    std::ifstream file(path);
    return file.good();
}

void createDirectory(const std::string& path) {
#ifdef _WIN32
    system(("mkdir \"" + path + "\" 2>nul").c_str());
#else
    system(("mkdir -p \"" + path + "\"").c_str());
#endif
}

// ============================================================================
// CLI argument value conversion helper
// ============================================================================

static RuntimeValue convertCliArg(const std::string& s, ValueType type) {
    try {
        switch (type) {
            case ValueType::INTEGER: return RuntimeValue(static_cast<int64_t>(std::stoll(s)));
            case ValueType::FLOAT:   return RuntimeValue(std::stod(s));
            case ValueType::BOOLEAN: {
                std::string lower = s;
                std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                return RuntimeValue(lower == "true" || lower == "1" || lower == "yes");
            }
            case ValueType::STRING:
            default: return RuntimeValue(s);
        }
    } catch (...) {
        return RuntimeValue(s);
    }
}

// ============================================================================
// Command: run
// ============================================================================

int cmdRun(const CLIOptions& opts) {
    if (opts.scriptPath.empty()) {
        std::cerr << "Error: No script file specified" << std::endl;
        std::cerr << "Usage: visionpipe run <script.vsp>" << std::endl;
        return 1;
    }
    
    if (!fileExists(opts.scriptPath)) {
        std::cerr << "Error: File not found: " << opts.scriptPath << std::endl;
        return 1;
    }
    
    if (!opts.quiet) {
        std::cout << "[VisionPipe] Loading: " << opts.scriptPath << std::endl;
    }
    
    try {
        // Configure runtime
        RuntimeConfig config;
        config.enableDisplay = opts.enableDisplay;
        config.enableLogging = opts.verbose;
        config.targetFps = opts.targetFps;
        config.interpreterConfig.fpsCounting = opts.fpsCounting;
        config.interpreterConfig.verbose = opts.verbose;
        config.interpreterConfig.throughputMode = opts.throughputMode;
        config.interpreterConfig.throughputPrintIntervalSec = opts.throughputIntervalSec;
        config.interpreterConfig.latencyMode = opts.latencyMode;
        config.interpreterConfig.cliMode = opts.cliMode;
        
        // Create runtime
        Runtime runtime(config);
        // Note: loadBuiltins() is already called by Runtime constructor
        // when autoRegisterBuiltins=true (the default).
        
        // Apply initial --param overrides (before run, before declare()
        // fills defaults — ParameterStore::declare only sets if not yet set)
        for (const auto& [key, value] : opts.params) {
            runtime.setParam(key, value);
        }
        if (opts.verbose && !opts.params.empty()) {
            std::cout << "[VisionPipe] Initial parameters:" << std::endl;
            for (const auto& [key, value] : opts.params) {
                std::cout << "  " << key << " = " << value << std::endl;
            }
        }
        
        // Track statistics
        uint64_t frameCount = 0;
        auto startTime = std::chrono::high_resolution_clock::now();
        auto lastFpsTime = startTime;
        uint64_t lastFpsFrame = 0;
        double currentFps = 0;
        
        // Set callbacks
        runtime.onFrame([&](const cv::Mat& frame, uint64_t frameNum) {
            (void)frame;
            frameCount = frameNum;
            
            // Calculate FPS every second
            auto now = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration<double>(now - lastFpsTime).count();
            if (elapsed >= 1.0) {
                currentFps = (frameNum - lastFpsFrame) / elapsed;
                lastFpsFrame = frameNum;
                lastFpsTime = now;
                
                if (opts.verbose && opts.showFps) {
                    std::cout << "\r[VisionPipe] Frame: " << frameNum 
                              << " | FPS: " << std::fixed << std::setprecision(1) << currentFps
                              << "     " << std::flush;
                }
            }
        });
        
        runtime.onError([&opts](const std::string& error) {
            std::cerr << "\n[ERROR] " << error << std::endl;
            if (opts.verbose) {
                // Could add stack trace here
            }
        });
        
        runtime.onStop([&opts]() {
            if (!opts.quiet) {
                std::cout << "\n[VisionPipe] Pipeline stopped" << std::endl;
            }
        });
        
        // Set up signal handler
        g_runtime = &runtime;
        std::signal(SIGINT, signalHandler);
#ifndef _WIN32
        std::signal(SIGTERM, signalHandler);
        // Ignore SIGPIPE so that a streaming client disconnecting mid-send does
        // not terminate the visionpipe process. send() will return -1/EPIPE
        // instead, which the clientHandler already handles gracefully.
        std::signal(SIGPIPE, SIG_IGN);
#endif
        
        if (!opts.quiet) {
            std::cout << "[VisionPipe] Starting pipeline..." << std::endl;
        }
        
        int result = 0;
        
        if (opts.cliMode) {
            std::atomic<bool> runFinished{false};
            std::atomic<int> runResult{0};
            
            std::thread runThread([&]() {
                try {
                    runResult.store(runtime.run(opts.scriptPath));
                } catch (const std::exception& e) {
                    std::cerr << "\n[Error in pipeline thread] " << e.what() << std::endl;
                    runResult.store(1);
                } catch (...) {
                    std::cerr << "\n[Error in pipeline thread] Unknown exception" << std::endl;
                    runResult.store(1);
                }
                runFinished.store(true);
            });
            
            // Wait a little bit for pipeline to initialize
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            
            auto commandExecutor = [&](const std::string& line) {
                std::istringstream iss(line);
                std::string cmd;
                iss >> cmd;
                
                if (cmd == "help" || cmd == "h") {
                    std::cout << "Available commands:" << std::endl;
                    std::cout << "  params list                - List all declared runtime parameters" << std::endl;
                    std::cout << "  params get <name>          - Get current value of a parameter" << std::endl;
                    std::cout << "  params set <name>=<value>  - Set a parameter value (can be JSON/YAML)" << std::endl;
                    std::cout << "  inspect <var>              - Inspect a matrix variable (shape, data sample)" << std::endl;
                    std::cout << "  throughput                 - Show performance stats (throughput/latency)" << std::endl;
                    std::cout << "  quit, exit                 - Stop the pipeline and exit" << std::endl;

                    // List @cli hooks registered in this script
                    auto hookNames = runtime.interpreter().getCliHookNames();
                    if (!hookNames.empty()) {
                        std::cout << "\nRegistered CLI hooks (@cli):" << std::endl;
                        for (const auto& name : hookNames) {
                            auto h = runtime.interpreter().getCliHook(name);
                            std::cout << "  " << name;
                            if (h && !h->params.empty()) {
                                std::cout << " [";
                                for (size_t i = 0; i < h->params.size(); ++i) {
                                    if (i > 0) std::cout << ", ";
                                    std::cout << h->params[i].name << ": " << valueTypeToString(h->params[i].type);
                                    if (h->params[i].defaultValue.has_value()) {
                                        std::cout << " = " << (*h->params[i].defaultValue)->toString();
                                    }
                                }
                                std::cout << "]";
                            }
                            std::cout << std::endl;
                        }
                        std::cout << "  help <hook>                - Show help for a specific @cli hook" << std::endl;
                    }
                } else if (cmd == "quit" || cmd == "exit" || cmd == "q") {
                    std::cout << "[VisionPipe] Stopping pipeline..." << std::endl;
                    runtime.stop();
                } else if (cmd == "throughput") {
                    runtime.printThroughput();
                } else if (cmd == "params") {
                    std::string action;
                    iss >> action;
                    if (action == "list") {
                        if (auto store = runtime.interpreter().paramStore()) {
                            std::cout << "Runtime Parameters:" << std::endl;
                            auto list = store->list();
                            for (const auto& [name, val] : list) {
                                std::cout << "  " << name << " = " << val.toWireString() << " (" << paramTypeToString(val.type) << ")" << std::endl;
                            }
                        } else {
                            std::cout << "No parameter store active." << std::endl;
                        }
                    } else if (action == "get") {
                        std::string name;
                        iss >> name;
                        if (name.empty()) {
                            std::cout << "Usage: params get <name>" << std::endl;
                        } else {
                            if (auto store = runtime.interpreter().paramStore()) {
                                if (store->has(name)) {
                                    std::cout << name << " = " << store->get(name).toWireString() << std::endl;
                                } else {
                                    std::cout << "Parameter not found: " << name << std::endl;
                                }
                            } else {
                                std::cout << "No parameter store active." << std::endl;
                            }
                        }
                    } else if (action == "set") {
                        std::string rest;
                        std::getline(iss, rest);
                        if (!rest.empty() && rest.front() == ' ') rest.erase(0, 1);
                        
                        size_t eq = rest.find('=');
                        std::string name, valStr;
                        if (eq != std::string::npos) {
                            name = rest.substr(0, eq);
                            valStr = rest.substr(eq + 1);
                        } else {
                            std::istringstream valIss(rest);
                            valIss >> name;
                            std::getline(valIss, valStr);
                            if (!valStr.empty() && valStr.front() == ' ') valStr.erase(0, 1);
                        }
                        
                        while (!name.empty() && name.back() == ' ') name.pop_back();
                        while (!name.empty() && name.front() == ' ') name.erase(0, 1);
                        
                        if (name.empty() || valStr.empty()) {
                            std::cout << "Usage: params set <name>=<value>  or  params set <name> <value>" << std::endl;
                        } else {
                            if (auto store = runtime.interpreter().paramStore()) {
                                try {
                                    store->setFromString(name, valStr);
                                    std::cout << "Successfully set " << name << " to " << valStr << std::endl;
                                } catch (const std::exception& e) {
                                    std::cout << "Error setting parameter: " << e.what() << std::endl;
                                }
                            } else {
                                std::cout << "No parameter store active." << std::endl;
                            }
                        }
                    } else {
                        std::cout << "Usage: params [list|get <name>|set <name>=<value>]" << std::endl;
                    }
                } else if (cmd == "inspect") {
                    std::string name;
                    iss >> name;
                    if (name.size() >= 2 && name.front() == '"' && name.back() == '"') {
                        name = name.substr(1, name.size() - 2);
                    }
                    if (name.empty()) {
                        std::cout << "Usage: inspect <matrix_variable_name>" << std::endl;
                    } else {
                        if (runtime.interpreter().hasVariable(name)) {
                            auto var = runtime.interpreter().getVariable(name);
                            if (var.isMat()) {
                                inspectMat(name, var.asMat());
                            } else {
                                std::cout << "Variable '" << name << "' is not a matrix (type is " << var.typeString() << ")" << std::endl;
                            }
                        } else {
                            std::cout << "Variable not found: " << name << std::endl;
                        }
                    }
                } else {
                    // Try to match against @cli hooks registered in the script
                    auto hook = runtime.interpreter().getCliHook(cmd);
                    if (hook) {
                        // Read remaining arguments from the command line
                        std::map<std::string, std::string> hookArgs;
                        std::string arg;
                        while (iss >> arg) {
                            // Support both --key=value and --key value
                            if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
                                std::string key = arg.substr(2);
                                size_t eq = key.find('=');
                                if (eq != std::string::npos) {
                                    hookArgs[key.substr(0, eq)] = key.substr(eq + 1);
                                } else if (iss >> arg) {
                                    hookArgs[key] = arg;
                                }
                            } else {
                                hookArgs[arg] = "";  // bare positional arg
                            }
                        }

                        // Build pipeline arguments from CLI hook params
                        std::vector<RuntimeValue> args;
                        for (const auto& cliParam : hook->params) {
                            auto it = hookArgs.find(cliParam.name);
                            if (it != hookArgs.end()) {
                                args.push_back(convertCliArg(it->second, cliParam.type));
                            } else if (cliParam.defaultValue.has_value()) {
                                args.push_back(runtime.interpreter().evaluate(*cliParam.defaultValue));
                            } else {
                                args.push_back(RuntimeValue());
                            }
                        }

                        std::cout << "[VisionPipe] Running hook: " << hook->commandName
                                  << " -> pipeline: " << hook->pipelineName << std::endl;
                        cv::Mat result = runtime.executePipeline(hook->pipelineName, args);
                        (void)result;
                    } else if (cmd == "help" && !hook) {
                        // help <hook-name>?
                        std::string hookName;
                        iss >> hookName;
                        auto helpHook = runtime.interpreter().getCliHook(hookName);
                        if (helpHook) {
                            std::cout << "Command: " << helpHook->commandName << std::endl;
                            std::cout << "Pipeline: " << helpHook->pipelineName << std::endl;
                            if (!helpHook->params.empty()) {
                                std::cout << "\nParameters (all optional):" << std::endl;
                                for (const auto& p : helpHook->params) {
                                    std::cout << "  " << p.name << " <" << valueTypeToString(p.type) << ">";
                                    if (p.defaultValue.has_value()) {
                                        std::cout << "  (default: " << (*p.defaultValue)->toString() << ")";
                                    }
                                    std::cout << std::endl;
                                }
                            } else {
                                std::cout << "\nNo parameters." << std::endl;
                            }
                            std::cout << "\nUsage: " << helpHook->commandName;
                            for (const auto& p : helpHook->params) {
                                std::cout << " --" << p.name << " <" << valueTypeToString(p.type) << ">";
                            }
                            std::cout << std::endl;
                        } else {
                            std::cout << "Unknown command: " << cmd << ". Type 'help' for available commands." << std::endl;
                        }
                    } else {
                        std::cout << "Unknown command: " << cmd << ". Type 'help' for available commands." << std::endl;
                    }
                }
            };

#if REPL_CON_SUPPORTED
            std::cout << "[VisionPipe] CLI Mode active. Type 'help' for commands." << std::endl;
            REPLConsole repl(runtime, runFinished, commandExecutor);
            repl.run();
#else
            std::cout << "[VisionPipe] CLI Mode active (Standard getline fallback). Type 'help' for commands." << std::endl;
            std::string line;
            while (!runFinished.load() && g_running.load()) {
                std::cout << "visionpipe> " << std::flush;
                if (!std::getline(std::cin, line)) {
                    break;
                }
                if (line.empty()) continue;
                commandExecutor(line);
            }
#endif
            
            runtime.stop();
            if (runThread.joinable()) {
                runThread.join();
            }
            result = runResult.load();
        } else {
            result = runtime.run(opts.scriptPath);
        }
        
        g_runtime = nullptr;  // Clear before exit
        
        // Print statistics
        auto endTime = std::chrono::high_resolution_clock::now();
        auto totalDuration = std::chrono::duration<double>(endTime - startTime).count();
        
        if (!opts.quiet) {
            std::cout << std::endl;
            std::cout << "[VisionPipe] " << (result == 0 ? "Completed" : "Failed") << std::endl;
            
            std::cout << "  Total time: " << std::fixed << std::setprecision(2) << totalDuration << "s" << std::endl;
            
            if (opts.fpsCounting) {
                auto stats = runtime.getStats();
                std::cout << "  Frames processed: " << stats.framesProcessed << std::endl;
                if (totalDuration > 0 && stats.framesProcessed > 0) {
                    std::cout << "  Average FPS: " << std::fixed << std::setprecision(1) 
                              << (stats.framesProcessed / totalDuration) << std::endl;
                }
            }
        }
        
        return result;
        
    } catch (const ParseError& e) {
        std::cerr << "[Parse Error] " << e.what() << std::endl;
        std::cerr << "  at " << e.location().toString() << std::endl;
        return 1;
    } catch (const LexerError& e) {
        std::cerr << "[Lexer Error] " << e.what() << std::endl;
        std::cerr << "  at " << e.location().toString() << std::endl;
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << std::endl;
        return 1;
    }
}

// ============================================================================
// Command: validate
// ============================================================================

int cmdValidate(const CLIOptions& opts) {
    if (opts.scriptPath.empty()) {
        std::cerr << "Error: No script file specified" << std::endl;
        std::cerr << "Usage: visionpipe validate <script.vsp>" << std::endl;
        return 1;
    }
    
    if (!fileExists(opts.scriptPath)) {
        std::cerr << "Error: File not found: " << opts.scriptPath << std::endl;
        return 1;
    }
    
    std::cout << "[VisionPipe] Validating: " << opts.scriptPath << std::endl;
    
    try {
        std::string source = readFile(opts.scriptPath);
        
        // Lexical analysis
        std::cout << "  [1/3] Lexical analysis..." << std::flush;
        Lexer lexer(source, opts.scriptPath);
        std::vector<Token> tokens = lexer.tokenize();
        std::cout << " OK (" << tokens.size() << " tokens)" << std::endl;
        
        if (opts.verbose) {
            std::cout << "        Token types: ";
            std::map<TokenType, int> tokenCounts;
            for (const auto& tok : tokens) {
                tokenCounts[tok.type]++;
            }
            bool first = true;
            for (const auto& [type, count] : tokenCounts) {
                if (!first) std::cout << ", ";
                std::cout << Token::typeToString(type) << "(" << count << ")";
                first = false;
            }
            std::cout << std::endl;
        }
        
        // Parsing
        std::cout << "  [2/3] Parsing..." << std::flush;
        Parser parser(tokens, opts.scriptPath);
        auto program = parser.parse();
        
        if (parser.hasErrors()) {
            std::cout << " FAILED" << std::endl;
            std::cerr << "\nParse errors:" << std::endl;
            for (const auto& err : parser.errors()) {
                std::cerr << "  - " << err.what() << std::endl;
                std::cerr << "    at " << err.location().toString() << std::endl;
            }
            return 1;
        }
        
        std::cout << " OK (" << program->pipelines.size() << " pipelines)" << std::endl;
        
        // Semantic analysis
        std::cout << "  [3/3] Semantic analysis..." << std::flush;
        auto cacheDeps = program->analyzeCacheDependencies();
        std::cout << " OK" << std::endl;
        
        // Summary
        std::cout << std::endl;
        std::cout << "Summary:" << std::endl;
        std::cout << "  Pipelines: " << program->pipelines.size() << std::endl;

        // Show runtime parameter declarations
        if (!program->paramDecls.empty()) {
            int totalParams = 0;
            for (const auto& decl : program->paramDecls) {
                totalParams += static_cast<int>(decl->entries.size());
            }
            std::cout << "  Runtime params: " << totalParams << std::endl;
            if (opts.verbose) {
                for (const auto& decl : program->paramDecls) {
                    for (const auto& e : decl->entries) {
                        std::cout << "    - " << e.name << " : " << e.typeName;
                        if (e.defaultValue.has_value()) {
                            std::cout << " = " << e.defaultValue.value();
                        }
                        std::cout << std::endl;
                    }
                }
            }
            std::cout << "  on_params handlers: " << program->onParamsHandlers.size() << std::endl;
        }

        for (const auto& pipeline : program->pipelines) {
            std::cout << "    - " << pipeline->name;
            if (!pipeline->parameters.empty()) {
                std::cout << "(";
                bool first = true;
                for (const auto& p : pipeline->parameters) {
                    if (!first) std::cout << ", ";
                    std::cout << p.name;
                    first = false;
                }
                std::cout << ")";
            }
            std::cout << " [" << pipeline->body.size() << " statements]" << std::endl;
        }
        
        if (!cacheDeps.empty()) {
            std::cout << "  Cache slots: " << cacheDeps.size() << std::endl;
            if (opts.verbose) {
                for (const auto& dep : cacheDeps) {
                    std::cout << "    - " << dep.cacheId;
                    if (dep.isGlobal) std::cout << " [global]";
                    if (!dep.producerPipeline.empty()) {
                        std::cout << " <- " << dep.producerPipeline;
                    }
                    if (!dep.consumerPipelines.empty()) {
                        std::cout << " -> {";
                        bool first = true;
                        for (const auto& c : dep.consumerPipelines) {
                            if (!first) std::cout << ", ";
                            std::cout << c;
                            first = false;
                        }
                        std::cout << "}";
                    }
                    std::cout << std::endl;
                }
            }
        }
        
        std::cout << std::endl;
        std::cout << "[OK] " << opts.scriptPath << " is valid" << std::endl;
        return 0;
        
    } catch (const LexerError& e) {
        std::cout << " FAILED" << std::endl;
        std::cerr << "\nLexer error: " << e.what() << std::endl;
        std::cerr << "  at " << e.location().toString() << std::endl;
        return 1;
    } catch (const ParseError& e) {
        std::cout << " FAILED" << std::endl;
        std::cerr << "\nParse error: " << e.what() << std::endl;
        std::cerr << "  at " << e.location().toString() << std::endl;
        return 1;
    } catch (const std::exception& e) {
        std::cout << " FAILED" << std::endl;
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
}

// ============================================================================
// Command: params  (TCP client to a running pipeline's param server)
// ============================================================================

// Read /tmp/visionpipe-params-<pid>.port with a short retry timeout
static int probeParamPort(int pid, int timeoutMs = 3000) {
    std::string path = "/tmp/visionpipe-params-" + std::to_string(pid) + ".port";
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline) {
        std::ifstream f(path);
        if (f.is_open()) {
            int port = 0; f >> port;
            if (port > 0) return port;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return -1;
}

// Send one line command to param server, return response line
static std::string paramSendCmd(int port, const std::string& cmd) {
    ParamSockFd fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    struct timeval tv{ 3, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        PARAM_CLOSE_SOCK(fd); return "";
    }
    std::string line = cmd + "\n";
    ::send(fd, line.c_str(), static_cast<int>(line.size()), 0);
    std::string resp; char ch;
    while (::recv(fd, &ch, 1, 0) == 1 && ch != '\n') resp += ch;
    PARAM_CLOSE_SOCK(fd);
    return resp;
}

int cmdParams(int argc, char* argv[], int argOffset) {
    // argv[argOffset] = pid
    // argv[argOffset+1] (optional) = list | get | set
    if (argOffset >= argc) {
        std::cerr << "Usage: visionpipe params <pid> [list|get <name>|set <name>=<value>]" << std::endl;
        return 1;
    }

    int pid = std::stoi(argv[argOffset]);
    std::cout << "[params] Connecting to pipeline PID " << pid << " ..." << std::flush;
    int port = probeParamPort(pid);
    if (port < 0) {
        std::cout << " FAILED" << std::endl;
        std::cerr << "[params] Could not find param server for PID " << pid
                  << ". Is the pipeline running with a 'params' declaration?" << std::endl;
        return 1;
    }
    std::cout << " port " << port << std::endl;

    // One-shot mode when extra arguments are provided
    if (argOffset + 1 < argc) {
        std::string sub = argv[argOffset + 1];
        if (sub == "list") {
            std::string resp = paramSendCmd(port, "LIST");
            std::cout << resp << std::endl;
        } else if (sub == "get" && argOffset + 2 < argc) {
            std::string resp = paramSendCmd(port, std::string("GET ") + argv[argOffset + 2]);
            std::cout << resp << std::endl;
        } else if (sub == "set" && argOffset + 2 < argc) {
            std::string kv = argv[argOffset + 2];
            size_t eq = kv.find('=');
            if (eq == std::string::npos) {
                std::cerr << "[params] Expected name=value, got: " << kv << std::endl;
                return 1;
            }
            std::string resp = paramSendCmd(port,
                "SET " + kv.substr(0, eq) + " " + escapeWireString(kv.substr(eq + 1)));
            std::cout << resp << std::endl;
        } else {
            std::cerr << "[params] Unknown sub-command: " << sub << std::endl;
            std::cerr << "  Usage: list | get <name> | set <name>=<value>" << std::endl;
            return 1;
        }
        return 0;
    }

    // Interactive REPL
    std::cout << "[params] Interactive mode. Commands: list, get <name>, set <name>=<value>, quit" << std::endl;
    std::string input;
    while (true) {
        std::cout << "params> " << std::flush;
        if (!std::getline(std::cin, input)) break;
        if (input.empty()) continue;
        if (input == "quit" || input == "exit" || input == "q") break;

        // Map friendly input to protocol commands
        std::string cmd;
        if (input == "list") {
            cmd = "LIST";
        } else if (input.substr(0, 4) == "get ") {
            cmd = "GET " + input.substr(4);
        } else if (input.substr(0, 4) == "set ") {
            std::string kv = input.substr(4);
            size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::cerr << "Expected name=value" << std::endl; continue; }
            cmd = "SET " + kv.substr(0, eq) + " " + escapeWireString(kv.substr(eq + 1));
        } else {
            // pass-through raw protocol command
            cmd = input;
        }
        std::string resp = paramSendCmd(port, cmd);
        std::cout << resp << std::endl;
    }
    return 0;
}

// ============================================================================
// Command: docs (uses doc_gen module)
// ============================================================================

#include "doc_gen.h"

int cmdDocs(const CLIOptions& opts) {
    DocGenOptions docOpts;
    docOpts.outputDir = opts.outputDir;
    docOpts.outputFormat = opts.outputFormat;
    return generateDocs(docOpts);
}

// ============================================================================
// Command: execute
// ============================================================================

// ============================================================================
// Shared helper: build and run a VSP source string in a throw-safe Runtime
// ============================================================================

static int runVspSource(const std::string& source, const CLIOptions& opts,
                        const std::string& sourceName = "command_line") {
    try {
        RuntimeConfig config;
        config.enableDisplay = opts.enableDisplay;
        config.enableLogging = opts.verbose;

        Runtime runtime(config);
        runtime.loadBuiltins();

        // Register signal handler so Ctrl+C works inside execute/repl too
        g_runtime = &runtime;
        std::signal(SIGINT, signalHandler);
#ifndef _WIN32
        std::signal(SIGTERM, signalHandler);
        std::signal(SIGPIPE, SIG_IGN);
#endif

        int rc = runtime.runSource(source, sourceName);
        g_runtime = nullptr;
        return rc;
    } catch (const ParseError& e) {
        std::cerr << "[Parse Error] " << e.what() << std::endl;
        std::cerr << "  at " << e.location().toString() << std::endl;
        return 1;
    } catch (const LexerError& e) {
        std::cerr << "[Lexer Error] " << e.what() << std::endl;
        std::cerr << "  at " << e.location().toString() << std::endl;
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << std::endl;
        return 1;
    }
}

// ============================================================================
// Multiline balance checker
// Returns true when all open parens/brackets are closed and there is no
// unterminated string literal.  Used by both execute (stdin) and repl.
// ============================================================================

static bool isBalanced(const std::string& src) {
    int  parenDepth   = 0;
    int  bracketDepth = 0;
    char inString     = 0;   // 0, '"', or '\''
    bool escape       = false;
    bool inLineComment = false;

    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];

        // Newline always ends a line comment
        if (c == '\n') {
            inLineComment = false;
            escape = false;
            continue;
        }
        if (inLineComment) continue;

        if (escape) { escape = false; continue; }

        if (inString) {
            if (c == '\\') { escape = true; continue; }
            if (c == inString) inString = 0;
            continue;
        }

        // Outside a string: '#' starts a line comment
        if (c == '#') { inLineComment = true; continue; }

        switch (c) {
            case '"': case '\'': inString = c; break;
            case '(':  ++parenDepth;   break;
            case ')':  --parenDepth;   break;
            case '[':  ++bracketDepth; break;
            case ']':  --bracketDepth; break;
            default: break;
        }
    }
    return parenDepth == 0 && bracketDepth == 0 && inString == 0;
}

// ============================================================================
// Command: execute
// ============================================================================

int cmdExecute(const CLIOptions& opts) {
    std::string body;

    if (opts.executeItem.empty() || opts.executeItem == "-") {
        // ── Stdin mode ────────────────────────────────────────────────────────
        // Read ALL of stdin.  Supports:
        //   visionpipe execute -
        //   echo 'resize(640,480)' | visionpipe execute
        //   visionpipe execute << 'EOF'
        //     resize(640, 480)
        //     imshow("w")
        //   EOF
        //
        // If the content already looks like a complete .vsp program (contains
        // 'pipeline' or 'exec_' keywords at the start of a line) it is run as-
        // is.  Otherwise the lines are treated as the body of an anonymous
        // pipeline and wrapped automatically.
        if (!opts.quiet) {
            bool isTTY = isatty(fileno(stdin));
            if (isTTY) {
                std::cout << "[VisionPipe] Reading from stdin (Ctrl+D to finish)..." << std::endl;
            }
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            body += line + "\n";
        }
    } else {
        // ── Argument mode ─────────────────────────────────────────────────────
        // The executeItem already has all shell args joined with newlines.
        body = opts.executeItem;
    }

    if (body.empty()) {
        std::cerr << "Error: No code to execute." << std::endl;
        std::cerr << "Usage:" << std::endl;
        std::cerr << "  visionpipe execute 'resize(640,480)'" << std::endl;
        std::cerr << "  visionpipe execute -   (read from stdin)" << std::endl;
        std::cerr << "  visionpipe repl        (interactive REPL)" << std::endl;
        return 1;
    }

    // Detect whether the body is already a complete .vsp program or bare statements.
    // A complete program contains a top-level 'pipeline' or 'exec_' keyword.
    bool isFullProgram = false;
    {
        std::istringstream check(body);
        std::string ln;
        while (std::getline(check, ln)) {
            // Strip leading whitespace for the check
            size_t start = ln.find_first_not_of(" \t");
            if (start == std::string::npos) continue;
            std::string stripped = ln.substr(start);
            if (stripped.substr(0, 8) == "pipeline" ||
                stripped.substr(0, 8) == "exec_seq" ||
                stripped.substr(0, 9) == "exec_loop" ||
                stripped.substr(0, 10) == "exec_multi" ||
                stripped.substr(0, 9) == "exec_fork" ||
                stripped.substr(0, 6) == "import" ||
                stripped.substr(0, 6) == "params" ||
                stripped.substr(0, 6) == "global" ||
                stripped.substr(0, 6) == "config") {
                isFullProgram = true;
                break;
            }
        }
    }

    std::string source;
    if (isFullProgram) {
        source = body;
        if (opts.verbose) {
            std::cout << "[VisionPipe] Executing as full program (" << body.size() << " bytes)" << std::endl;
        }
    } else {
        // Wrap bare statements in an anonymous pipeline
        source  = "pipeline execute\n";
        // Indent each line for cleaner error messages
        std::istringstream wrap(body);
        std::string ln;
        while (std::getline(wrap, ln)) {
            source += "    " + ln + "\n";
        }
        source += "end\n";
        source += "exec_seq execute\n";
        if (opts.verbose) {
            std::cout << "[VisionPipe] Executing as pipeline body (" << body.size() << " bytes)" << std::endl;
        }
    }

    return runVspSource(source, opts, "execute");
}

// ============================================================================
// Command: repl  (interactive multiline REPL)
// ============================================================================

int cmdRepl(const CLIOptions& opts) {
    // Print welcome banner
    if (!opts.quiet) {
        std::cout << "VisionPipe Interactive REPL" << std::endl;
        std::cout << "----------------------------" << std::endl;
        std::cout << "Type VisionPipe statements.  Multi-line input is supported:" << std::endl;
        std::cout << "  - Open a parenthesis '(' or bracket '[' and continue on the next line." << std::endl;
        std::cout << "  - The block is submitted automatically when all brackets are closed." << std::endl;
        std::cout << "  - Type 'run' on its own line to force-execute accumulated input." << std::endl;
        std::cout << "  - Type 'clear' to discard the current buffer." << std::endl;
        std::cout << "  - Type 'quit' or press Ctrl+D to exit." << std::endl;
        std::cout << std::endl;
    }

    // Each submitted block of code gets its own execution session with a
    // shared Runtime so that global cache persists across submissions.
    RuntimeConfig config;
    config.enableDisplay = opts.enableDisplay;
    config.enableLogging = opts.verbose;

    Runtime runtime(config);
    runtime.loadBuiltins();
    g_runtime = &runtime;
    std::signal(SIGINT, signalHandler);
#ifndef _WIN32
    std::signal(SIGTERM, signalHandler);
    std::signal(SIGPIPE, SIG_IGN);
#endif

    std::string buffer;      // accumulated multiline input
    bool inBlock = false;    // inside an open paren/bracket

    auto prompt = [&]() -> const char* {
        return inBlock ? "...  " : "vsp> ";
    };

    auto submitBuffer = [&]() -> int {
        if (buffer.empty()) return 0;

        // Detect whether it's a full program or bare statements
        bool isFullProgram = false;
        std::istringstream check(buffer);
        std::string ln;
        while (std::getline(check, ln)) {
            size_t s = ln.find_first_not_of(" \t");
            if (s == std::string::npos) continue;
            std::string t = ln.substr(s);
            if (t.substr(0, 8) == "pipeline" ||
                t.substr(0, 8) == "exec_seq" ||
                t.substr(0, 9) == "exec_loop" ||
                t.substr(0, 10) == "exec_multi" ||
                t.substr(0, 9) == "exec_fork" ||
                t.substr(0, 6) == "import" ||
                t.substr(0, 6) == "params" ||
                t.substr(0, 6) == "global" ||
                t.substr(0, 6) == "config") {
                isFullProgram = true;
                break;
            }
        }

        std::string source;
        if (isFullProgram) {
            source = buffer;
        } else {
            source = "pipeline execute\n";
            std::istringstream wrap(buffer);
            while (std::getline(wrap, ln)) {
                source += "    " + ln + "\n";
            }
            source += "end\nexec_seq execute\n";
        }

        try {
            int rc = runtime.runSource(source, "repl");
            if (rc != 0 && !opts.quiet) {
                std::cerr << "[repl] Exited with code " << rc << std::endl;
            }
            return rc;
        } catch (const ParseError& e) {
            std::cerr << "[Parse Error] " << e.what() << std::endl;
            std::cerr << "  at " << e.location().toString() << std::endl;
            return 1;
        } catch (const LexerError& e) {
            std::cerr << "[Lexer Error] " << e.what() << std::endl;
            std::cerr << "  at " << e.location().toString() << std::endl;
            return 1;
        } catch (const std::exception& e) {
            std::cerr << "[Error] " << e.what() << std::endl;
            return 1;
        }
    };

    std::string line;
    while (true) {
        if (!opts.quiet) {
            std::cout << prompt() << std::flush;
        }
        if (!std::getline(std::cin, line)) {
            // EOF (Ctrl+D)
            if (!buffer.empty()) {
                std::cout << std::endl;
                submitBuffer();
            }
            break;
        }

        // Built-in REPL commands (only recognised at the start of a fresh line
        // when there's no accumulated buffer, or as explicit control words)
        {
            std::string trimmed = line;
            size_t ts = trimmed.find_first_not_of(" \t");
            if (ts != std::string::npos) trimmed = trimmed.substr(ts);
            size_t te = trimmed.find_last_not_of(" \t");
            if (te != std::string::npos) trimmed = trimmed.substr(0, te + 1);

            if (trimmed == "quit" || trimmed == "exit" || trimmed == "q") {
                break;
            }
            if (trimmed == "clear") {
                buffer.clear();
                inBlock = false;
                if (!opts.quiet) std::cout << "[repl] Buffer cleared." << std::endl;
                continue;
            }
            if (trimmed == "run") {
                submitBuffer();
                buffer.clear();
                inBlock = false;
                continue;
            }
        }

        buffer += line + "\n";

        // Check if all open brackets/parens are closed
        inBlock = !isBalanced(buffer);

        if (!inBlock) {
            // All brackets closed: submit immediately
            submitBuffer();
            buffer.clear();
        }
        // else: wait for more input (the '...' prompt will show next iteration)
    }

    g_runtime = nullptr;
    if (!opts.quiet) {
        std::cout << "[VisionPipe] REPL session ended." << std::endl;
    }
    return 0;
}

// ============================================================================
// Main entry point
// ============================================================================

#include "utils/camera_device_manager.h"

int main(int argc, char* argv[]) {
    CLIOptions opts = parseArgs(argc, argv);
    
    int result = 0;
    
    if (opts.help || opts.command == "help" || opts.command.empty()) {
        printBanner();
        printUsage();
    } else if (opts.command == "version" || opts.command == "--version") {
        printVersion();
    } else if (opts.command == "run") {
        result = cmdRun(opts);
    } else if (opts.command == "params") {
        // Pass remaining args starting from index 2 (after "params")
        result = cmdParams(argc, argv, 2);
    } else if (opts.command == "validate") {
        result = cmdValidate(opts);
    } else if (opts.command == "docs") {
        result = cmdDocs(opts);
    } else if (opts.command == "execute") {
        result = cmdExecute(opts);
    } else if (opts.command == "repl") {
        result = cmdRepl(opts);
    } else {
        std::cerr << "Unknown command: " << opts.command << std::endl;
        std::cerr << "Run 'visionpipe help' for usage information" << std::endl;
        result = 1;
    }
    
    // Clean shutdown
    CameraDeviceManager::releaseAllManagers();
    
    return result;
}
