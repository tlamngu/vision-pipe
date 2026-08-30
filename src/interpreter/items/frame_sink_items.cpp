#include "interpreter/items/frame_sink_items.h"
#include "interpreter/cache_manager.h"
#include <cstdlib>
#include <iostream>

#if defined(_WIN32)
  #include <process.h>   // _getpid
#else
  #include <unistd.h>    // getpid
#endif

#ifdef VISIONPIPE_IPC_USE_ICEORYX2
#include "extensions/iceoryx/iceoryx_frame_transport.h"
#endif

namespace visionpipe {

// ============================================================================
// FrameSinkRegistry
// ============================================================================

FrameSinkRegistry& FrameSinkRegistry::instance() {
    static FrameSinkRegistry inst;
    return inst;
}

void FrameSinkRegistry::setSessionId(const std::string& sessionId) {
    std::lock_guard<std::mutex> lock(_mutex);
    _sessionId = sessionId;
}

std::shared_ptr<FrameShmProducer> FrameSinkRegistry::getProducer(const std::string& sinkName) {
    std::lock_guard<std::mutex> lock(_mutex);

    // Auto-detect session ID from env if not set
    if (_sessionId.empty()) {
        const char* env = std::getenv("VISIONPIPE_SESSION_ID");
        if (env && env[0]) {
            _sessionId = env;
        } else {
            // Generate from PID
#if defined(_WIN32)
            _sessionId = std::to_string(_getpid());
#else
            _sessionId = std::to_string(getpid());
#endif
        }
    }

    auto it = _producers.find(sinkName);
    if (it != _producers.end() && it->second->isOpen()) {
        return it->second;
    }

    // Create new producer
    auto producer = std::make_shared<FrameShmProducer>();
    std::string shmName = buildShmName(_sessionId, sinkName);

    if (!producer->open(shmName)) {
        std::cerr << "[frame_sink] Failed to open shm: " << shmName << std::endl;
        return nullptr;
    }

    std::cout << "[frame_sink] Created sink '" << sinkName << "' (shm: " << shmName << ")" << std::endl;
    _producers[sinkName] = producer;
    return producer;
}

void FrameSinkRegistry::closeAll() {
    std::lock_guard<std::mutex> lock(_mutex);
    for (auto& [name, prod] : _producers) {
        prod->close();
    }
    _producers.clear();
}

void FrameSinkRegistry::closeProducer(const std::string& sinkName) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _producers.find(sinkName);
    if (it != _producers.end()) {
        it->second->close();
        _producers.erase(it);
    }
}

// ============================================================================
// FrameSinkItem
// ============================================================================

FrameSinkItem::FrameSinkItem() {
    _functionName = "frame_sink";
    _description = "Publishes the current frame to a named shared-memory sink for external consumption (libvisionpipe)";
    _category = "io";
    _params = {
        ParamDef::required("name", BaseType::STRING, "Sink name identifier")
    };
    _example = R"(frame_sink("output"))";
    _returnType = "mat";
    _tags = {"sink", "ipc", "shared_memory", "libvisionpipe"};
}

#ifdef VISIONPIPE_IPC_USE_ICEORYX2
// Resolve the session ID once per process (reads VISIONPIPE_SESSION_ID or falls back to PID).
static const std::string& iox2SessionId() {
    static std::string id = []() -> std::string {
#if defined(_WIN32)
        char buf[256] = {};
        DWORD len = GetEnvironmentVariableA("VISIONPIPE_SESSION_ID", buf, sizeof(buf));
        return (len > 0) ? std::string(buf, len) : std::to_string(_getpid());
#else
        const char* env = std::getenv("VISIONPIPE_SESSION_ID");
        return (env && env[0]) ? std::string(env) : std::to_string(::getpid());
#endif
    }();
    return id;
}
#endif // VISIONPIPE_IPC_USE_ICEORYX2

ExecutionResult FrameSinkItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (ctx.currentMat.empty()) {
        return ExecutionResult::fail("frame_sink: no frame available (currentMat is empty)");
    }

    std::string sinkName = args[0].asString();

#ifdef VISIONPIPE_IPC_USE_ICEORYX2
    // ── Iceoryx2 zero-copy publish path ──────────────────────────────────────
    // Channel name: "<sessionId>_<sinkName>"  →  Iceoryx2 service "/vp_<...>"
    std::string channelName = buildIox2ChannelName(iox2SessionId(), sinkName);

    // iox2FrameWrite auto-creates the channel on first call using the
    // frame's actual geometry, so no explicit iox2FrameCreate() is needed.
    cv::Mat cont = ctx.currentMat.isContinuous()
                   ? ctx.currentMat
                   : ctx.currentMat.clone();

    if (!visionpipe::iox2_transport::iox2FrameWrite(channelName, cont, ctx.syncTimestampNs)) {
        return ExecutionResult::fail(
            "frame_sink: iceoryx2 write failed for '" + sinkName + "'");
    }
#else
    // ── POSIX shared-memory publish path ─────────────────────────────────────
    auto producer = FrameSinkRegistry::instance().getProducer(sinkName);
    if (!producer) {
        return ExecutionResult::fail(
            "frame_sink: failed to create producer for '" + sinkName + "'");
    }

    // Ensure continuous memory layout
    cv::Mat continuous;
    if (ctx.currentMat.isContinuous()) {
        continuous = ctx.currentMat;
    } else {
        continuous = ctx.currentMat.clone();
    }

    producer->writeFrame(
        continuous.data,
        continuous.rows,
        continuous.cols,
        continuous.type(),
        static_cast<int>(continuous.step[0]),
        ctx.syncTimestampNs
    );
#endif // VISIONPIPE_IPC_USE_ICEORYX2

    // Pass-through: frame_sink does not modify the current mat
    return ExecutionResult::ok(ctx.currentMat);
}

// ============================================================================
// FrameSinkRtItem
// ============================================================================

FrameSinkRtItem::FrameSinkRtItem() {
    _functionName = "frame_sink_rt";
    _description = "Publishes the current frame to a named shared-memory sink with a publication timestamp (real-time capable)";
    _category = "io";
    _params = {
        ParamDef::required("name", BaseType::STRING, "Sink name identifier")
    };
    _example = R"(frame_sink_rt("output"))";
    _returnType = "mat";
    _tags = {"sink", "ipc", "shared_memory", "libvisionpipe", "realtime"};
}

ExecutionResult FrameSinkRtItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (ctx.currentMat.empty()) {
        return ExecutionResult::fail("frame_sink_rt: no frame available (currentMat is empty)");
    }

    std::string sinkName = args[0].asString();

#ifdef VISIONPIPE_IPC_USE_ICEORYX2
    std::string channelName = buildIox2ChannelName(iox2SessionId(), sinkName);
    cv::Mat cont = ctx.currentMat.isContinuous()
                   ? ctx.currentMat
                   : ctx.currentMat.clone();

    if (!visionpipe::iox2_transport::iox2FrameWrite(channelName, cont, ctx.syncTimestampNs)) {
        return ExecutionResult::fail(
            "frame_sink_rt: iceoryx2 write failed for '" + sinkName + "'");
    }
#else
    auto producer = FrameSinkRegistry::instance().getProducer(sinkName);
    if (!producer) {
        return ExecutionResult::fail(
            "frame_sink_rt: failed to create producer for '" + sinkName + "'");
    }

    cv::Mat continuous;
    if (ctx.currentMat.isContinuous()) {
        continuous = ctx.currentMat;
    } else {
        continuous = ctx.currentMat.clone();
    }

    producer->writeFrame(
        continuous.data,
        continuous.rows,
        continuous.cols,
        continuous.type(),
        static_cast<int>(continuous.step[0]),
        ctx.syncTimestampNs
    );
#endif

    return ExecutionResult::ok(ctx.currentMat);
}

// ============================================================================
// FrameSinkCloseItem
// ============================================================================

FrameSinkCloseItem::FrameSinkCloseItem() {
    _functionName = "frame_sink_close";
    _description = "Closes a named frame sink and releases shared memory";
    _category = "io";
    _params = {
        ParamDef::required("name", BaseType::STRING, "Sink name to close")
    };
    _example = R"(frame_sink_close("output"))";
    _returnType = "void";
    _tags = {"sink", "close", "ipc"};
}

ExecutionResult FrameSinkCloseItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string sinkName = args[0].asString();
    auto& reg = FrameSinkRegistry::instance();
    std::cout << "[frame_sink_close] Closing sink '" << sinkName << "'" << std::endl;
    reg.closeProducer(sinkName);
    return ExecutionResult::ok(ctx.currentMat);
}

// ============================================================================
// BulkFrameSinkRtItem
// ============================================================================

BulkFrameSinkRtItem::BulkFrameSinkRtItem() {
    _functionName = "bulk_frame_sink_rt";
    _description = "Publishes multiple frames packed together (real-time capable)";
    _category = "io";
    _params = {
        ParamDef::required("frames", BaseType::ARRAY, "Array of cache names of frames to publish"),
        ParamDef::optional("sink_name", BaseType::STRING, "Sink name for the bulk transport", "bulk_sink")
    };
    _example = R"(bulk_frame_sink_rt(["frameA", "frameB"], "my_bulk_sink"))";
    _returnType = "mat";
    _tags = {"sink", "ipc", "bulk", "packed"};
}

ExecutionResult BulkFrameSinkRtItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (args.empty() || args[0].type != BaseType::ARRAY) {
        return ExecutionResult::fail("bulk_frame_sink_rt requires an array of frame names");
    }
    
    std::vector<RuntimeValue> frameNames = args[0].asArray();
    std::string sinkName = args.size() > 1 ? args[1].asString() : "bulk_sink";
    
    std::vector<std::pair<std::string, cv::Mat>> validFrames;
    size_t totalBytes = sizeof(BulkHeader);
    
    for (const auto& nameVal : frameNames) {
        std::string name = nameVal.asString();
        cv::Mat mat = ctx.cacheManager->get(name);
        if (!mat.empty()) {
            cv::Mat cont = mat.isContinuous() ? mat : mat.clone();
            size_t dataSize = cont.total() * cont.elemSize();
            totalBytes += sizeof(BulkFrameMeta) + name.size() + dataSize;
            validFrames.push_back({name, cont});
        }
    }
    
    if (validFrames.empty()) {
        return ExecutionResult::ok(ctx.currentMat);
    }
    
    std::vector<uint8_t> buffer(totalBytes);
    uint8_t* ptr = buffer.data();
    
    BulkHeader header;
    header.magic = 0x42554C4B;
    header.numFrames = static_cast<uint32_t>(validFrames.size());
    header.seqNum = 0;
    header.timestampNs = ctx.syncTimestampNs;
    
    std::memcpy(ptr, &header, sizeof(BulkHeader));
    ptr += sizeof(BulkHeader);
    
    for (const auto& pair : validFrames) {
        const std::string& name = pair.first;
        const cv::Mat& mat = pair.second;
        size_t dataSize = mat.total() * mat.elemSize();
        
        BulkFrameMeta meta;
        meta.nameLength = static_cast<int32_t>(name.size());
        meta.width = mat.cols;
        meta.height = mat.rows;
        meta.type = mat.type();
        meta.channels = mat.channels();
        meta.dataSize = static_cast<uint64_t>(dataSize);
        
        std::memcpy(ptr, &meta, sizeof(BulkFrameMeta));
        ptr += sizeof(BulkFrameMeta);
        
        std::memcpy(ptr, name.data(), name.size());
        ptr += name.size();
        
        std::memcpy(ptr, mat.data, dataSize);
        ptr += dataSize;
    }
    
    cv::Mat packedMat(1, static_cast<int>(buffer.size()), CV_8UC1, buffer.data());
    
#ifdef VISIONPIPE_IPC_USE_ICEORYX2
    std::string channelName = buildIox2ChannelName(iox2SessionId(), sinkName);
    if (!visionpipe::iox2_transport::iox2FrameWrite(channelName, packedMat, ctx.syncTimestampNs)) {
        return ExecutionResult::fail("bulk_frame_sink_rt: iceoryx2 write failed");
    }
#else
    auto producer = FrameSinkRegistry::instance().getProducer(sinkName);
    if (!producer) {
        return ExecutionResult::fail("bulk_frame_sink_rt: failed to create producer");
    }
    producer->writeFrame(
        packedMat.data,
        packedMat.rows,
        packedMat.cols,
        packedMat.type(),
        static_cast<int>(packedMat.step[0]),
        ctx.syncTimestampNs
    );
#endif
    
    return ExecutionResult::ok(ctx.currentMat);
}

// ============================================================================
// Registration
// ============================================================================

void registerFrameSinkItems(ItemRegistry& registry) {
    registry.add<FrameSinkItem>();
    registry.add<FrameSinkRtItem>();
    registry.add<BulkFrameSinkRtItem>();
    registry.add<FrameSinkCloseItem>();
}

} // namespace visionpipe
