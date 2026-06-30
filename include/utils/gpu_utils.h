#ifndef VISIONPIPE_GPU_UTILS_H
#define VISIONPIPE_GPU_UTILS_H

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <string>
#include <vector>
#include <memory>
#include <mutex>

namespace visionpipe {

/**
 * @brief GPUBuffer wraps a cv::UMat to enable portable zero-copy memory mapping
 * (via clEnqueueMapBuffer / clEnqueueUnmapMemObject under OpenCV T-API).
 */
class GPUBuffer {
public:
    GPUBuffer(size_t size);
    ~GPUBuffer() = default;

    // Map buffer to CPU virtual memory space (returns pointer, blocks until GPU is done)
    void* map(int accessFlags);

    // Unmap buffer after CPU access is finished
    void unmap();

    // Get the underlying UMat object
    cv::UMat& umat() { return _umat; }
    const cv::UMat& umat() const { return _umat; }

    size_t size() const { return _size; }

private:
    cv::UMat _umat;
    cv::Mat _mappedMat;
    size_t _size = 0;
};

/**
 * @brief GPUDevice manages custom OpenCL programs, context, and execution queue
 * on top of OpenCV's Transparent API.
 */
class GPUDevice {
public:
    static GPUDevice& instance();

    // Retrieve or compile an OpenCL program
    cv::ocl::Program getProgram(const std::string& name, const std::string& source, const std::string& buildOptions = "");

    // Check if OpenCL is active and available
    bool isAvailable() const;

private:
    GPUDevice() = default;
    ~GPUDevice() = default;

    std::unordered_map<std::string, cv::ocl::Program> _programCache;
    std::mutex _mutex;
};

/**
 * @brief GPU-implemented 3A AE helper: computes the mean brightness of a frame (or ROI)
 * using local-memory parallel reduction in a custom OpenCL kernel.
 * Bypasses copying the full image back to the CPU by reading only the small workgroup sum array.
 * 
 * @param frame Single-channel (grayscale) 8U input frame (as a cv::Mat or cv::UMat)
 * @param roi ROI rectangle in fraction coordinates (0.0 - 1.0)
 * @param subsample Pixel step (e.g. 1 = all, 2 = every second pixel)
 * @return Computed average brightness (0.0 to 255.0)
 */
double gpuComputeMeanBrightness(const cv::Mat& frame, 
                                double roiX = 0.0, double roiY = 0.0, 
                                double roiW = 1.0, double roiH = 1.0, 
                                int subsample = 1);

/**
 * @brief GPU-implemented Color Calibration Matrix (CCM) apply:
 * Vectorized BGRA/RGBA CCM multiplier utilizing uchar4 loading,
 * float4 vector arithmetic, and uchar4 saturated storing in one instruction.
 * 
 * @param src Input BGRA/RGBA image
 * @param dst Output BGRA/RGBA image
 * @param matrix 3x4 color correction matrix (represented as a 12-element flat array)
 * @return True if execution succeeded, false otherwise
 */
bool gpuApplyCCM(const cv::Mat& src, cv::Mat& dst, const cv::Mat& matrix);

} // namespace visionpipe

#endif // VISIONPIPE_GPU_UTILS_H
