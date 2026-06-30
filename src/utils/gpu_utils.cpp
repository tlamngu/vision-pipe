#include "utils/gpu_utils.h"
#include <opencv2/core/ocl.hpp>
#include <iostream>
#include <mutex>
#include <cmath>

namespace visionpipe {

// ============================================================================
// OpenCL Source Kernels
// ============================================================================

static const char COMPUTE_MEAN_REDUCTION_CL[] = R"CL(
__kernel void compute_mean_reduction(
    __global const uchar* src, int src_step, int src_offset,
    int rows, int cols,
    int rx, int ry, int rw, int rh,
    int subsample,
    __global int* group_sums,
    __local int* local_sums)
{
    const int lid = get_local_id(0);
    const int gid = get_group_id(0);
    const int num_groups = get_num_groups(0);
    const int local_size = get_local_size(0);

    local_sums[lid] = 0;

    int total_elements = ((rw + subsample - 1) / subsample) * ((rh + subsample - 1) / subsample);
    int step_size = local_size * num_groups;

    int sum = 0;
    for (int idx = get_global_id(0); idx < total_elements; idx += step_size) {
        int roi_cols = (rw + subsample - 1) / subsample;
        int roi_r = idx / roi_cols;
        int roi_c = idx % roi_cols;

        int img_y = ry + roi_r * subsample;
        int img_x = rx + roi_c * subsample;

        if (img_y < rows && img_x < cols) {
            sum += src[src_offset + img_y * src_step + img_x];
        }
    }

    local_sums[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = local_size / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            local_sums[lid] += local_sums[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        group_sums[gid] = local_sums[0];
    }
}
)CL";

static const char CCM_APPLY_CL[] = R"CL(
__kernel void ccm_apply_rgba_vectorized(
    __global const uchar4* src, int src_step_elements,
    __global       uchar4* dst, int dst_step_elements,
    int rows, int cols,
    __global const float* M)
{
    const int c = get_global_id(0);
    const int r = get_global_id(1);
    if (r >= rows || c >= cols) return;

    // Vectorized read: 32-bit register width load in single compute instruction
    uchar4 pixel = src[r * src_step_elements + c];
    float4 p_fl = convert_float4(pixel);

    // CCM matrix apply with vector computations
    float4 res;
    res.x = M[0] * p_fl.x + M[1] * p_fl.y + M[2] * p_fl.z + M[3];
    res.y = M[4] * p_fl.x + M[5] * p_fl.y + M[6] * p_fl.z + M[7];
    res.z = M[8] * p_fl.x + M[9] * p_fl.y + M[10] * p_fl.z + M[11];
    res.w = p_fl.w; // Preserve alpha

    // Vectorized write
    dst[r * dst_step_elements + c] = convert_uchar4_sat(res);
}

__kernel void ccm_apply_bgr_vectorized(
    __global const uchar* src, int src_step, int src_offset,
    __global       uchar* dst, int dst_step, int dst_offset,
    int rows, int cols,
    __global const float* M)
{
    const int c = get_global_id(0);
    const int r = get_global_id(1);
    if (r >= rows || c >= cols) return;

    int src_idx = src_offset + r * src_step + c * 3;
    int dst_idx = dst_offset + r * dst_step + c * 3;

    float b = (float)src[src_idx];
    float g = (float)src[src_idx + 1];
    float r_val = (float)src[src_idx + 2];

    float out_b = M[0] * b + M[1] * g + M[2] * r_val + M[3];
    float out_g = M[4] * b + M[5] * g + M[6] * r_val + M[7];
    float out_r = M[8] * b + M[9] * g + M[10] * r_val + M[11];

    dst[dst_idx]     = convert_uchar_sat(out_b);
    dst[dst_idx + 1] = convert_uchar_sat(out_g);
    dst[dst_idx + 2] = convert_uchar_sat(out_r);
}
)CL";

// ============================================================================
// GPUBuffer Zero-Copy DMA Allocation & Mapping via cv::UMat
// ============================================================================

GPUBuffer::GPUBuffer(size_t size) : _size(size) {
    // Allocate UMat of 32-bit integers to act as our linear coherent array.
    // On unified memory platforms, this creates memory mapped to host space.
    int cols = static_cast<int>((size + sizeof(int) - 1) / sizeof(int));
    _umat = cv::UMat(1, cols, CV_32SC1);
}

void* GPUBuffer::map(int accessFlags) {
    // getMat maps the buffer to CPU memory space (invokes clEnqueueMapBuffer internally)
    _mappedMat = _umat.getMat(static_cast<cv::AccessFlag>(accessFlags));
    return _mappedMat.data;
}

void GPUBuffer::unmap() {
    // Releasing the mapped cv::Mat triggers clEnqueueUnmapMemObject under the hood
    _mappedMat.release();
}

// ============================================================================
// GPUDevice Implementation
// ============================================================================

GPUDevice& GPUDevice::instance() {
    static GPUDevice dev;
    return dev;
}

bool GPUDevice::isAvailable() const {
#ifdef VISIONPIPE_OPENCL_ENABLED
    try {
        return cv::ocl::useOpenCL() && cv::ocl::haveOpenCL();
    } catch (...) {
        return false;
    }
#else
    return false;
#endif
}

cv::ocl::Program GPUDevice::getProgram(const std::string& name, const std::string& source, const std::string& buildOptions) {
    std::lock_guard<std::mutex> lk(_mutex);
    auto it = _programCache.find(name);
    if (it != _programCache.end()) {
        return it->second;
    }

    cv::ocl::ProgramSource src(source);
    cv::String log;
    cv::ocl::Program prog(src, buildOptions, log);
    if (prog.ptr() == nullptr) {
        std::cerr << "[GPUDevice] Compile failed for '" << name << "':\n" << log << std::endl;
    }
    _programCache[name] = prog;
    return prog;
}

// ============================================================================
// GPU computeMeanBrightness
// ============================================================================

double gpuComputeMeanBrightness(const cv::Mat& frame, 
                                double roiX, double roiY, 
                                double roiW, double roiH, 
                                int subsample)
{
    if (frame.empty()) return 0.0;
    if (frame.channels() != 1 || frame.depth() != CV_8U) {
        return 0.0;
    }

    if (!GPUDevice::instance().isAvailable()) {
        return 0.0;
    }

#ifdef VISIONPIPE_OPENCL_ENABLED
    try {
        int w = frame.cols;
        int h = frame.rows;
        int rx = static_cast<int>(std::clamp(roiX, 0.0, 1.0) * w);
        int ry = static_cast<int>(std::clamp(roiY, 0.0, 1.0) * h);
        int rw = static_cast<int>(std::clamp(roiW, 0.0, 1.0) * w);
        int rh = static_cast<int>(std::clamp(roiH, 0.0, 1.0) * h);

        if (rx + rw > w) rw = w - rx;
        if (ry + rh > h) rh = h - ry;
        if (rw <= 0 || rh <= 0) return 0.0;

        subsample = std::max(1, subsample);

        int roi_cols = (rw + subsample - 1) / subsample;
        int roi_rows = (rh + subsample - 1) / subsample;
        int total_pixels = roi_cols * roi_rows;
        if (total_pixels <= 0) return 0.0;

        // Group size & block size configuration
        size_t localSize = 256;
        size_t numGroups = 64; // Isolated low-density reduction grid
        size_t globalSize = localSize * numGroups;

        // Low-density statistics buffer utilizing coherent DMA map
        static GPUBuffer statsBuffer(numGroups * sizeof(int));

        cv::UMat frameU;
        frame.copyTo(frameU);

        cv::ocl::Program prog = GPUDevice::instance().getProgram("compute_mean_reduction", COMPUTE_MEAN_REDUCTION_CL);
        cv::ocl::Kernel kernel("compute_mean_reduction", prog);
        if (kernel.empty()) {
            return 0.0;
        }

        int arg = 0;
        arg = kernel.set(arg, cv::ocl::KernelArg::ReadOnly(frameU));
        arg = kernel.set(arg, rx);
        arg = kernel.set(arg, ry);
        arg = kernel.set(arg, rw);
        arg = kernel.set(arg, rh);
        arg = kernel.set(arg, subsample);
        arg = kernel.set(arg, cv::ocl::KernelArg::PtrWriteOnly(statsBuffer.umat()));
        // Allocate local memory by passing nullptr as value
        arg = kernel.set(arg, nullptr, localSize * sizeof(int));

        bool runOk = kernel.run(1, &globalSize, &localSize, true);
        if (!runOk) {
            return 0.0;
        }

        // Pinned coherent map: read the tiny group_sums array (64 ints) without copying full frames
        int* mappedSums = (int*)statsBuffer.map(cv::ACCESS_READ);
        if (!mappedSums) {
            return 0.0;
        }

        long long totalSum = 0;
        for (size_t i = 0; i < numGroups; ++i) {
            totalSum += mappedSums[i];
        }
        statsBuffer.unmap();

        return static_cast<double>(totalSum) / total_pixels;

    } catch (const std::exception& e) {
        std::cerr << "[gpuComputeMeanBrightness] Error: " << e.what() << std::endl;
        return 0.0;
    }
#else
    return 0.0;
#endif
}

// ============================================================================
// GPU applyCCM
// ============================================================================

bool gpuApplyCCM(const cv::Mat& src, cv::Mat& dst, const cv::Mat& matrix) {
    if (src.empty()) return false;
    if (!GPUDevice::instance().isAvailable()) {
        return false;
    }

#ifdef VISIONPIPE_OPENCL_ENABLED
    try {
        cv::Mat M = matrix;
        if (M.depth() != CV_32F) {
            M.convertTo(M, CV_32F);
        }
        if (M.rows != 3 || (M.cols != 3 && M.cols != 4)) {
            return false;
        }

        // Expand to 3x4 with zero bias if it is 3x3
        cv::Mat M4 = cv::Mat::zeros(3, 4, CV_32F);
        M.copyTo(M4(cv::Rect(0, 0, M.cols, 3)));

        // Flatten matrix to pass to GPU
        cv::UMat MU;
        M4.copyTo(MU);

        cv::ocl::Program prog = GPUDevice::instance().getProgram("ccm_apply", CCM_APPLY_CL);

        cv::UMat srcU;
        src.copyTo(srcU);
        cv::UMat dstU(src.rows, src.cols, src.type());

        if (src.channels() == 4 && src.depth() == CV_8U) {
            cv::ocl::Kernel kernel("ccm_apply_rgba_vectorized", prog);
            if (kernel.empty()) return false;

            int src_step_elements = srcU.step / 4;
            int dst_step_elements = dstU.step / 4;

            kernel.args(
                cv::ocl::KernelArg::ReadOnlyNoSize(srcU),
                src_step_elements,
                cv::ocl::KernelArg::WriteOnlyNoSize(dstU),
                dst_step_elements,
                src.rows,
                src.cols,
                cv::ocl::KernelArg::PtrReadOnly(MU)
            );

            size_t localSize[2] = { 16, 16 };
            size_t globalSize[2] = {
                (size_t)(((src.cols + 15) / 16) * 16),
                (size_t)(((src.rows + 15) / 16) * 16)
            };

            bool ok = kernel.run(2, globalSize, localSize, true);
            if (!ok) return false;

            dstU.copyTo(dst);
            return true;

        } else if (src.channels() == 3 && src.depth() == CV_8U) {
            cv::ocl::Kernel kernel("ccm_apply_bgr_vectorized", prog);
            if (kernel.empty()) return false;

            int arg = 0;
            arg = kernel.set(arg, cv::ocl::KernelArg::ReadOnly(srcU));
            arg = kernel.set(arg, cv::ocl::KernelArg::WriteOnly(dstU));
            arg = kernel.set(arg, cv::ocl::KernelArg::PtrReadOnly(MU));

            size_t localSize[2] = { 16, 16 };
            size_t globalSize[2] = {
                (size_t)(((src.cols + 15) / 16) * 16),
                (size_t)(((src.rows + 15) / 16) * 16)
            };

            bool ok = kernel.run(2, globalSize, localSize, true);
            if (!ok) return false;

            dstU.copyTo(dst);
            return true;
        }

    } catch (const cv::Exception& e) {
        std::cerr << "[gpuApplyCCM] OpenCL exception: " << e.what() << std::endl;
        return false;
    }
#endif

    return false;
}

} // namespace visionpipe
