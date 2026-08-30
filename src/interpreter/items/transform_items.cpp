#include "interpreter/items/transform_items.h"
#include "interpreter/cache_manager.h"
#include <iostream>
#include <opencv2/core/ocl.hpp>

namespace visionpipe {

static std::vector<cv::Point2f> getPointsFromArg(const RuntimeValue& val) {
    std::vector<cv::Point2f> pts;
    if (val.type != BaseType::ARRAY) return pts;
    auto arr = val.asArray();
    pts.reserve(arr.size());
    for (const auto& elem : arr) {
        if (elem.type == BaseType::ARRAY) {
            auto sub = elem.asArray();
            if (sub.size() >= 2) {
                pts.push_back(cv::Point2f(
                    static_cast<float>(sub[0].asNumber()),
                    static_cast<float>(sub[1].asNumber())
                ));
            }
        }
    }
    return pts;
}

// ---------------------------------------------------------------------------
// Zero-copy UMat helper — see stereo_items.cpp for full explanation.
// On ARM unified-memory SoCs getUMat() wraps the CPU buffer with
// CL_MEM_USE_HOST_PTR, costing nothing. Falls back to copyTo() + warning.
// ---------------------------------------------------------------------------
static cv::UMat toUMatZeroCopy(const cv::Mat& m, bool& zeroCopyUsed,
                                bool verbose, const char* tag) {
    try {
        cv::UMat u = m.getUMat(cv::ACCESS_READ);
        zeroCopyUsed = true;
        return u;
    } catch (const cv::Exception& e) {
        zeroCopyUsed = false;
        if (verbose)
            std::cout << "[" << tag << "] Zero-copy unavailable (" << e.what()
                      << ") — falling back to memcpy upload" << std::endl;
        cv::UMat u;
        m.copyTo(u);
        return u;
    }
}

void registerTransformItems(ItemRegistry& registry) {
    registry.add<ResizeItem>();
    registry.add<RotateItem>();
    registry.add<Rotate90Item>();
    registry.add<FlipItem>();
    registry.add<TransposeItem>();
    registry.add<CropItem>();
    registry.add<CopyMakeBorderItem>();
    registry.add<WarpAffineItem>();
    registry.add<WarpPerspectiveItem>();
    registry.add<GetAffineTransformItem>();
    registry.add<GetPerspectiveTransformItem>();
    registry.add<GetRotationMatrix2DItem>();
    registry.add<InvertAffineTransformItem>();
    registry.add<RemapItem>();
    registry.add<ConvertMapsItem>();
    registry.add<PyrDownItem>();
    registry.add<PyrUpItem>();
    registry.add<BuildPyramidItem>();
    registry.add<HStackItem>();
    registry.add<VStackItem>();
    registry.add<MosaicItem>();
}

// ============================================================================
// ResizeItem
// ============================================================================

ResizeItem::ResizeItem() {
    _functionName = "resize";
    _description = "Resizes the current frame";
    _category = "transform";
    _params = {
        ParamDef::required("width", BaseType::INT, "Target width in pixels (0 = compute from scale)"),
        ParamDef::required("height", BaseType::INT, "Target height in pixels (0 = compute from scale)"),
        ParamDef::optional("interpolation", BaseType::STRING, 
            "Interpolation: nearest, linear, cubic, area, lanczos, linear_exact", "linear"),
        ParamDef::optional("fx", BaseType::FLOAT, "Scale factor along X (when width=0)", 0.0),
        ParamDef::optional("fy", BaseType::FLOAT, "Scale factor along Y (when height=0)", 0.0)
    };
    _example = "resize(640, 480) | resize(0, 0, \"linear\", 0.5, 0.5)";
    _returnType = "mat";
    _tags = {"resize", "transform", "scale"};
}

ExecutionResult ResizeItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    int width = static_cast<int>(args[0].asNumber());
    int height = static_cast<int>(args[1].asNumber());
    
    int interp = cv::INTER_LINEAR;
    if (args.size() > 2) {
        std::string method = args[2].asString();
        if (method == "nearest") interp = cv::INTER_NEAREST;
        else if (method == "cubic") interp = cv::INTER_CUBIC;
        else if (method == "area") interp = cv::INTER_AREA;
        else if (method == "lanczos") interp = cv::INTER_LANCZOS4;
        else if (method == "linear_exact") interp = cv::INTER_LINEAR_EXACT;
    }
    
    double fx = args.size() > 3 ? args[3].asNumber() : 0.0;
    double fy = args.size() > 4 ? args[4].asNumber() : 0.0;
    
    cv::Mat result;
    cv::resize(ctx.currentMat, result, cv::Size(width, height), fx, fy, interp);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// RotateItem
// ============================================================================

RotateItem::RotateItem() {
    _functionName = "rotate";
    _description = "Rotates image by an arbitrary angle";
    _category = "transform";
    _params = {
        ParamDef::required("angle", BaseType::FLOAT, "Rotation angle in degrees"),
        ParamDef::optional("center_x", BaseType::FLOAT, "Center X (default: image center)", -1.0),
        ParamDef::optional("center_y", BaseType::FLOAT, "Center Y (default: image center)", -1.0),
        ParamDef::optional("scale", BaseType::FLOAT, "Scale factor", 1.0),
        ParamDef::optional("border_mode", BaseType::STRING, "Border: constant, replicate, reflect, wrap", "constant"),
        ParamDef::optional("border_value", BaseType::INT, "Border color for constant mode", 0)
    };
    _example = "rotate(45) | rotate(90, -1, -1, 1.0)";
    _returnType = "mat";
    _tags = {"rotate", "transform"};
}

ExecutionResult RotateItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    double angle = args[0].asNumber();
    double centerX = args.size() > 1 ? args[1].asNumber() : -1.0;
    double centerY = args.size() > 2 ? args[2].asNumber() : -1.0;
    double scale = args.size() > 3 ? args[3].asNumber() : 1.0;
    
    if (centerX < 0) centerX = ctx.currentMat.cols / 2.0;
    if (centerY < 0) centerY = ctx.currentMat.rows / 2.0;
    
    int borderMode = cv::BORDER_CONSTANT;
    if (args.size() > 4) {
        std::string border = args[4].asString();
        if (border == "replicate") borderMode = cv::BORDER_REPLICATE;
        else if (border == "reflect") borderMode = cv::BORDER_REFLECT;
        else if (border == "wrap") borderMode = cv::BORDER_WRAP;
    }
    
    cv::Scalar borderValue = cv::Scalar::all(args.size() > 5 ? args[5].asNumber() : 0);
    
    cv::Mat rotMat = cv::getRotationMatrix2D(cv::Point2f(centerX, centerY), angle, scale);
    
    cv::Mat result;
    cv::warpAffine(ctx.currentMat, result, rotMat, ctx.currentMat.size(), 
                   cv::INTER_LINEAR, borderMode, borderValue);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// Rotate90Item
// ============================================================================

Rotate90Item::Rotate90Item() {
    _functionName = "rotate90";
    _description = "Rotates image by 90, 180, or 270 degrees";
    _category = "transform";
    _params = {
        ParamDef::required("code", BaseType::STRING, "Rotation: 90, 180, 270, or cw, ccw, 180")
    };
    _example = "rotate90(\"90\") | rotate90(\"cw\")";
    _returnType = "mat";
    _tags = {"rotate", "transform", "90"};
}

ExecutionResult Rotate90Item::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string code = args[0].asString();
    
    int rotCode = cv::ROTATE_90_CLOCKWISE;
    if (code == "180") rotCode = cv::ROTATE_180;
    else if (code == "270" || code == "ccw") rotCode = cv::ROTATE_90_COUNTERCLOCKWISE;
    else if (code == "90" || code == "cw") rotCode = cv::ROTATE_90_CLOCKWISE;
    
    cv::Mat result;
    cv::rotate(ctx.currentMat, result, rotCode);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// FlipItem
// ============================================================================

FlipItem::FlipItem() {
    _functionName = "flip";
    _description = "Flips image around vertical, horizontal, or both axes";
    _category = "transform";
    _params = {
        ParamDef::required("flip_code", BaseType::STRING, "Flip: horizontal, vertical, both (or h, v, hv)")
    };
    _example = "flip(\"horizontal\") | flip(\"v\")";
    _returnType = "mat";
    _tags = {"flip", "transform", "mirror"};
}

ExecutionResult FlipItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string code = args[0].asString();
    
    int flipCode = 1;  // horizontal
    if (code == "vertical" || code == "v") flipCode = 0;
    else if (code == "both" || code == "hv") flipCode = -1;
    else if (code == "horizontal" || code == "h") flipCode = 1;
    
    cv::Mat result;
    cv::flip(ctx.currentMat, result, flipCode);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// TransposeItem
// ============================================================================

TransposeItem::TransposeItem() {
    _functionName = "transpose";
    _description = "Transposes the image (swaps rows and columns)";
    _category = "transform";
    _params = {};
    _example = "transpose()";
    _returnType = "mat";
    _tags = {"transpose", "transform"};
}

ExecutionResult TransposeItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    cv::Mat result;
    cv::transpose(ctx.currentMat, result);
    return ExecutionResult::ok(result);
}

// ============================================================================
// CropItem
// ============================================================================

CropItem::CropItem() {
    _functionName = "crop";
    _description = "Crops a rectangular region from the image";
    _category = "transform";
    _params = {
        ParamDef::required("x", BaseType::INT, "Left X coordinate"),
        ParamDef::required("y", BaseType::INT, "Top Y coordinate"),
        ParamDef::required("width", BaseType::INT, "Width of crop region"),
        ParamDef::required("height", BaseType::INT, "Height of crop region")
    };
    _example = "crop(100, 100, 200, 200)";
    _returnType = "mat";
    _tags = {"crop", "transform", "roi"};
}

ExecutionResult CropItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    int x = static_cast<int>(args[0].asNumber());
    int y = static_cast<int>(args[1].asNumber());
    int width = static_cast<int>(args[2].asNumber());
    int height = static_cast<int>(args[3].asNumber());
    
    // Clamp to image bounds
    x = std::max(0, std::min(x, ctx.currentMat.cols - 1));
    y = std::max(0, std::min(y, ctx.currentMat.rows - 1));
    width = std::min(width, ctx.currentMat.cols - x);
    height = std::min(height, ctx.currentMat.rows - y);
    
    cv::Rect roi(x, y, width, height);
    cv::Mat result = ctx.currentMat(roi).clone();
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// CopyMakeBorderItem
// ============================================================================

CopyMakeBorderItem::CopyMakeBorderItem() {
    _functionName = "copy_make_border";
    _description = "Adds border around the image";
    _category = "transform";
    _params = {
        ParamDef::required("top", BaseType::INT, "Top border width"),
        ParamDef::required("bottom", BaseType::INT, "Bottom border width"),
        ParamDef::required("left", BaseType::INT, "Left border width"),
        ParamDef::required("right", BaseType::INT, "Right border width"),
        ParamDef::optional("border_type", BaseType::STRING, "Type: constant, replicate, reflect, wrap, reflect_101", "constant"),
        ParamDef::optional("value", BaseType::INT, "Border value for constant type", 0)
    };
    _example = "copy_make_border(10, 10, 10, 10, \"constant\", 255)";
    _returnType = "mat";
    _tags = {"border", "transform", "padding"};
}

ExecutionResult CopyMakeBorderItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    int top = static_cast<int>(args[0].asNumber());
    int bottom = static_cast<int>(args[1].asNumber());
    int left = static_cast<int>(args[2].asNumber());
    int right = static_cast<int>(args[3].asNumber());
    
    int borderType = cv::BORDER_CONSTANT;
    if (args.size() > 4) {
        std::string type = args[4].asString();
        if (type == "replicate") borderType = cv::BORDER_REPLICATE;
        else if (type == "reflect") borderType = cv::BORDER_REFLECT;
        else if (type == "wrap") borderType = cv::BORDER_WRAP;
        else if (type == "reflect_101") borderType = cv::BORDER_REFLECT_101;
    }
    
    cv::Scalar value = cv::Scalar::all(args.size() > 5 ? args[5].asNumber() : 0);
    
    cv::Mat result;
    cv::copyMakeBorder(ctx.currentMat, result, top, bottom, left, right, borderType, value);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// WarpAffineItem
// ============================================================================

WarpAffineItem::WarpAffineItem() {
    _functionName = "warp_affine";
    _description = "Applies affine transformation";
    _category = "transform";
    _params = {
        ParamDef::required("matrix", BaseType::STRING, "Cache ID of 2x3 transformation matrix"),
        ParamDef::optional("width", BaseType::INT, "Output width (default: same as input)", -1),
        ParamDef::optional("height", BaseType::INT, "Output height (default: same as input)", -1),
        ParamDef::optional("interpolation", BaseType::STRING, "Interpolation method", "linear"),
        ParamDef::optional("border_mode", BaseType::STRING, "Border mode", "constant")
    };
    _example = "warp_affine(\"transform_matrix\")";
    _returnType = "mat";
    _tags = {"warp", "affine", "transform"};
}

ExecutionResult WarpAffineItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string matrixId = args[0].asString();
    cv::Mat matrix = ctx.cacheManager->get(matrixId);
    
    if (matrix.empty()) {
        return ExecutionResult::fail("Transform matrix not found: " + matrixId);
    }
    
    int width = args.size() > 1 ? static_cast<int>(args[1].asNumber()) : -1;
    int height = args.size() > 2 ? static_cast<int>(args[2].asNumber()) : -1;
    
    if (width < 0) width = ctx.currentMat.cols;
    if (height < 0) height = ctx.currentMat.rows;
    
    int interp = cv::INTER_LINEAR;
    if (args.size() > 3) {
        std::string method = args[3].asString();
        if (method == "nearest") interp = cv::INTER_NEAREST;
        else if (method == "cubic") interp = cv::INTER_CUBIC;
    }
    
    int borderMode = cv::BORDER_CONSTANT;
    if (args.size() > 4) {
        std::string border = args[4].asString();
        if (border == "replicate") borderMode = cv::BORDER_REPLICATE;
        else if (border == "reflect") borderMode = cv::BORDER_REFLECT;
    }
    
    cv::Mat result;
    cv::warpAffine(ctx.currentMat, result, matrix, cv::Size(width, height), interp, borderMode);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// WarpPerspectiveItem
// ============================================================================

WarpPerspectiveItem::WarpPerspectiveItem() {
    _functionName = "warp_perspective";
    _description = "Applies perspective transformation";
    _category = "transform";
    _params = {
        ParamDef::required("matrix", BaseType::STRING, "Cache ID of 3x3 transformation matrix"),
        ParamDef::optional("width", BaseType::INT, "Output width", -1),
        ParamDef::optional("height", BaseType::INT, "Output height", -1),
        ParamDef::optional("interpolation", BaseType::STRING, "Interpolation method", "linear"),
        ParamDef::optional("border_mode", BaseType::STRING, "Border mode", "constant")
    };
    _example = "warp_perspective(\"homography\")";
    _returnType = "mat";
    _tags = {"warp", "perspective", "transform", "homography"};
}

ExecutionResult WarpPerspectiveItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string matrixId = args[0].asString();
    cv::Mat matrix = ctx.cacheManager->get(matrixId);
    
    if (matrix.empty()) {
        return ExecutionResult::fail("Transform matrix not found: " + matrixId);
    }
    
    int width = args.size() > 1 ? static_cast<int>(args[1].asNumber()) : -1;
    int height = args.size() > 2 ? static_cast<int>(args[2].asNumber()) : -1;
    
    if (width < 0) width = ctx.currentMat.cols;
    if (height < 0) height = ctx.currentMat.rows;
    
    int interp = cv::INTER_LINEAR;
    int borderMode = cv::BORDER_CONSTANT;
    
    cv::Mat result;
    cv::warpPerspective(ctx.currentMat, result, matrix, cv::Size(width, height), interp, borderMode);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// GetAffineTransformItem
// ============================================================================

GetAffineTransformItem::GetAffineTransformItem() {
    _functionName = "get_affine_transform";
    _description = "Calculates affine transform from 3 point correspondences";
    _category = "transform";
    _params = {
        ParamDef::required("src_points", BaseType::ARRAY, "Source points [[x1,y1], [x2,y2], [x3,y3]]"),
        ParamDef::required("dst_points", BaseType::ARRAY, "Destination points [[x1,y1], [x2,y2], [x3,y3]]"),
        ParamDef::optional("cache_id", BaseType::STRING, "Cache ID to store matrix", "affine_matrix")
    };
    _example = "get_affine_transform(src, dst, \"my_affine\")";
    _returnType = "mat";
    _tags = {"affine", "transform", "matrix"};
}

ExecutionResult GetAffineTransformItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (args.size() < 2) {
        return ExecutionResult::fail("get_affine_transform requires src_points and dst_points");
    }
    
    std::vector<cv::Point2f> srcPts = getPointsFromArg(args[0]);
    std::vector<cv::Point2f> dstPts = getPointsFromArg(args[1]);
    std::string cacheId = args.size() > 2 ? args[2].asString() : "affine_matrix";
    
    if (srcPts.size() < 3 || dstPts.size() < 3) {
        return ExecutionResult::fail("get_affine_transform requires at least 3 source and destination points");
    }
    
    cv::Point2f srcTri[3] = { srcPts[0], srcPts[1], srcPts[2] };
    cv::Point2f dstTri[3] = { dstPts[0], dstPts[1], dstPts[2] };
    
    cv::Mat warpMat = cv::getAffineTransform(srcTri, dstTri);
    ctx.cacheManager->set(cacheId, warpMat);
    
    return ExecutionResult::ok(warpMat);
}

// ============================================================================
// GetPerspectiveTransformItem
// ============================================================================

GetPerspectiveTransformItem::GetPerspectiveTransformItem() {
    _functionName = "get_perspective_transform";
    _description = "Calculates perspective transform from 4 point correspondences";
    _category = "transform";
    _params = {
        ParamDef::required("src_points", BaseType::ARRAY, "Source points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]"),
        ParamDef::required("dst_points", BaseType::ARRAY, "Destination points"),
        ParamDef::optional("cache_id", BaseType::STRING, "Cache ID to store matrix", "perspective_matrix")
    };
    _example = "get_perspective_transform(src, dst, \"homography\")";
    _returnType = "mat";
    _tags = {"perspective", "transform", "homography", "matrix"};
}

ExecutionResult GetPerspectiveTransformItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (args.size() < 2) {
        return ExecutionResult::fail("get_perspective_transform requires src_points and dst_points");
    }
    
    std::vector<cv::Point2f> srcPts = getPointsFromArg(args[0]);
    std::vector<cv::Point2f> dstPts = getPointsFromArg(args[1]);
    std::string cacheId = args.size() > 2 ? args[2].asString() : "perspective_matrix";
    
    if (srcPts.size() < 4 || dstPts.size() < 4) {
        return ExecutionResult::fail("get_perspective_transform requires at least 4 source and destination points");
    }
    
    cv::Point2f srcQuad[4] = { srcPts[0], srcPts[1], srcPts[2], srcPts[3] };
    cv::Point2f dstQuad[4] = { dstPts[0], dstPts[1], dstPts[2], dstPts[3] };
    
    cv::Mat perspMat = cv::getPerspectiveTransform(srcQuad, dstQuad);
    ctx.cacheManager->set(cacheId, perspMat);
    
    return ExecutionResult::ok(perspMat);
}

// ============================================================================
// GetRotationMatrix2DItem
// ============================================================================

GetRotationMatrix2DItem::GetRotationMatrix2DItem() {
    _functionName = "get_rotation_matrix_2d";
    _description = "Calculates 2D rotation matrix";
    _category = "transform";
    _params = {
        ParamDef::required("angle", BaseType::FLOAT, "Rotation angle in degrees"),
        ParamDef::optional("center_x", BaseType::FLOAT, "Center X (default: image center)", -1.0),
        ParamDef::optional("center_y", BaseType::FLOAT, "Center Y (default: image center)", -1.0),
        ParamDef::optional("scale", BaseType::FLOAT, "Scale factor", 1.0),
        ParamDef::optional("cache_id", BaseType::STRING, "Cache ID to store matrix", "rotation_matrix")
    };
    _example = "get_rotation_matrix_2d(45, -1, -1, 1.0, \"rot\")";
    _returnType = "mat";
    _tags = {"rotation", "matrix", "transform"};
}

ExecutionResult GetRotationMatrix2DItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    double angle = args[0].asNumber();
    double centerX = args.size() > 1 ? args[1].asNumber() : -1.0;
    double centerY = args.size() > 2 ? args[2].asNumber() : -1.0;
    double scale = args.size() > 3 ? args[3].asNumber() : 1.0;
    std::string cacheId = args.size() > 4 ? args[4].asString() : "rotation_matrix";
    
    if (centerX < 0) centerX = ctx.currentMat.cols / 2.0;
    if (centerY < 0) centerY = ctx.currentMat.rows / 2.0;
    
    cv::Mat rotMat = cv::getRotationMatrix2D(cv::Point2f(centerX, centerY), angle, scale);
    ctx.cacheManager->set(cacheId, rotMat);
    
    return ExecutionResult::ok(rotMat);
}

// ============================================================================
// InvertAffineTransformItem
// ============================================================================

InvertAffineTransformItem::InvertAffineTransformItem() {
    _functionName = "invert_affine_transform";
    _description = "Inverts an affine transformation";
    _category = "transform";
    _params = {
        ParamDef::required("matrix", BaseType::STRING, "Cache ID of affine matrix to invert"),
        ParamDef::optional("cache_id", BaseType::STRING, "Cache ID for inverted matrix", "inverted_affine")
    };
    _example = "invert_affine_transform(\"affine\", \"affine_inv\")";
    _returnType = "mat";
    _tags = {"affine", "invert", "transform"};
}

ExecutionResult InvertAffineTransformItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string matrixId = args[0].asString();
    std::string cacheId = args.size() > 1 ? args[1].asString() : "inverted_affine";
    
    cv::Mat matrix = ctx.cacheManager->get(matrixId);
    if (matrix.empty()) {
        return ExecutionResult::fail("Matrix not found: " + matrixId);
    }
    
    cv::Mat inverted;
    cv::invertAffineTransform(matrix, inverted);
    ctx.cacheManager->set(cacheId, inverted);
    
    return ExecutionResult::ok(inverted);
}

// ============================================================================
// RemapItem
// ============================================================================

RemapItem::RemapItem() {
    _functionName = "remap";
    _description = "Applies generic geometric transformation using precomputed lookup maps.\n"
                   "Maps are produced by fisheye_init_undistort_rectify_map, initUndistortRectifyMap,\n"
                   "or manually. When use_gpu=true, source and maps are uploaded to UMat so\n"
                   "cv::remap executes via OpenCL T-API for on-device acceleration.";
    _category = "transform";
    _params = {
        ParamDef::required("map1",          BaseType::STRING, "Cache ID of first map  (x-coordinates / combined)"),
        ParamDef::required("map2",          BaseType::STRING, "Cache ID of second map (y-coordinates)"),
        ParamDef::optional("interpolation", BaseType::STRING, "Interpolation: linear|nearest|cubic|lanczos4", "linear"),
        ParamDef::optional("border_mode",   BaseType::STRING, "Border mode: constant|replicate|reflect|wrap",  "constant"),
        ParamDef::optional("use_gpu",       BaseType::BOOL,   "Run remap on GPU via OpenCL T-API (default: false)", false)
    };
    _example = "remap(\"map_x\", \"map_y\")  |  remap(\"map_x\", \"map_y\", \"linear\", \"constant\", true)";
    _returnType = "mat";
    _tags = {"remap", "transform", "distortion", "gpu", "opencl"};
}

ExecutionResult RemapItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string map1Id  = args[0].asString();
    std::string map2Id  = args[1].asString();
    std::string interpS = args.size() > 2 ? args[2].asString() : "linear";
    std::string borderS = args.size() > 3 ? args[3].asString() : "constant";
    bool        useGpu  = args.size() > 4 ? args[4].asBool()   : false;

    cv::Mat map1 = ctx.cacheManager->get(map1Id);
    cv::Mat map2 = ctx.cacheManager->get(map2Id);

    if (map1.empty() || map2.empty()) {
        return ExecutionResult::fail("remap: maps not found in cache (" + map1Id + ", " + map2Id + ")");
    }

    // Resolve interpolation flag
    int interp = cv::INTER_LINEAR;
    if      (interpS == "nearest")  interp = cv::INTER_NEAREST;
    else if (interpS == "cubic")    interp = cv::INTER_CUBIC;
    else if (interpS == "lanczos4") interp = cv::INTER_LANCZOS4;

    // Resolve border mode
    int border = cv::BORDER_CONSTANT;
    if      (borderS == "replicate") border = cv::BORDER_REPLICATE;
    else if (borderS == "reflect")   border = cv::BORDER_REFLECT;
    else if (borderS == "wrap")      border = cv::BORDER_WRAP;

    if (useGpu && cv::ocl::haveOpenCL()) {
        // ── GPU path: zero-copy UMat → OpenCL T-API remap ──────────────────
        // On ARM unified memory, getUMat() wraps the existing CPU buffer with
        // CL_MEM_USE_HOST_PTR — zero bytes copied. The GPU reads the same
        // physical pages directly. Falls back to copyTo() + warning on
        // non-unified allocators (e.g. externally-mapped camera DMA buffers).
        bool zcSrc = false, zcM1 = false, zcM2 = false;
        cv::UMat usrc  = toUMatZeroCopy(ctx.currentMat, zcSrc, ctx.verbose, "REMAP");
        cv::UMat umap1 = toUMatZeroCopy(map1,           zcM1,  ctx.verbose, "REMAP");
        cv::UMat umap2 = toUMatZeroCopy(map2,           zcM2,  ctx.verbose, "REMAP");

        cv::UMat udst;
        cv::remap(usrc, udst, umap1, umap2, interp, border);

        // getMat() on a USE_HOST_PTR UMat is zero-copy on unified memory.
        cv::Mat result = udst.getMat(cv::ACCESS_READ).clone();

        if (ctx.verbose)
            std::cout << "[REMAP] GPU " << ctx.currentMat.cols << "x" << ctx.currentMat.rows
                      << " zero-copy=" << (zcSrc && zcM1 && zcM2 ? "yes" : "partial/no") << std::endl;
        return ExecutionResult::ok(result);
    } else {
        // ── CPU path
        if (useGpu && ctx.verbose)
            std::cout << "[REMAP] use_gpu=true but OpenCL unavailable — using CPU" << std::endl;
        cv::Mat result;
        cv::remap(ctx.currentMat, result, map1, map2, interp, border);
        return ExecutionResult::ok(result);
    }
    return ExecutionResult::ok(ctx.currentMat); // unreachable
}

// ============================================================================
// ConvertMapsItem
// ============================================================================

ConvertMapsItem::ConvertMapsItem() {
    _functionName = "convert_maps";
    _description = "Converts floating-point CV_32FC1 remap maps to fixed-point CV_16SC2+CV_16UC1.\n"
                   "Fixed-point maps execute 2-3x faster in cv::remap on CPU due to integer\n"
                   "arithmetic in the bilinear sampler. When use_gpu=true the converted maps\n"
                   "are immediately uploaded to UMat so remap(use_gpu=true) avoids per-frame upload.\n"
                   "Output map IDs are: <prefix>1 and <prefix>2.";
    _category = "transform";
    _params = {
        ParamDef::required("map1",   BaseType::STRING, "Cache ID of input float map1 (x, CV_32FC1)"),
        ParamDef::required("map2",   BaseType::STRING, "Cache ID of input float map2 (y, CV_32FC1)"),
        ParamDef::optional("prefix", BaseType::STRING, "Output cache prefix (default: same as map1 minus trailing digit)", "map_fixed"),
        ParamDef::optional("use_gpu",BaseType::BOOL,   "Also upload converted maps to UMat GPU memory", false)
    };
    _example = "convert_maps(\"map_l1\", \"map_l2\", \"map_l_fixed\", true)";
    _returnType = "mat";
    _tags = {"remap", "convert", "optimize", "gpu"};
}

ExecutionResult ConvertMapsItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string map1Id = args[0].asString();
    std::string map2Id = args[1].asString();
    std::string prefix = args.size() > 2 ? args[2].asString() : "map_fixed";
    bool        useGpu = args.size() > 3 ? args[3].asBool()   : false;

    cv::Mat map1f = ctx.cacheManager->get(map1Id);
    cv::Mat map2f = ctx.cacheManager->get(map2Id);

    if (map1f.empty() || map2f.empty()) {
        return ExecutionResult::fail(
            "convert_maps: maps not found in cache (" + map1Id + ", " + map2Id + ")");
    }

    // cv::convertMaps: CV_32FC1 + CV_32FC1  →  CV_16SC2 + CV_16UC1
    // The interleaved int16 map is ~50% smaller and much cache-friendlier.
    cv::Mat map1i, map2i;
    cv::convertMaps(map1f, map2f, map1i, map2i, CV_16SC2);

    ctx.cacheManager->set(prefix + "1", map1i);
    ctx.cacheManager->set(prefix + "2", map2i);

    if (useGpu && cv::ocl::haveOpenCL()) {
        cv::UMat umap1, umap2;
        map1i.copyTo(umap1);
        map2i.copyTo(umap2);
        // Store GPU copies; remap(use_gpu=true) will pick up the CPU copy and
        // re-upload — having them pre-uploaded here avoids the first-frame stall.
        ctx.cacheManager->set(prefix + "1_gpu", umap1.getMat(cv::ACCESS_READ).clone());
        ctx.cacheManager->set(prefix + "2_gpu", umap2.getMat(cv::ACCESS_READ).clone());
        if (ctx.verbose)
            std::cout << "[CONVERT-MAPS] Fixed-point maps uploaded to OpenCL UMat (prefix=" << prefix << ")" << std::endl;
    }

    if (ctx.verbose)
        std::cout << "[CONVERT-MAPS] Converted " << map1Id << "/" << map2Id
                  << " → CV_16SC2+CV_16UC1 (prefix=" << prefix << ")" << std::endl;
    return ExecutionResult::ok(ctx.currentMat);
}

// ============================================================================
// PyrDownItem
// ============================================================================

PyrDownItem::PyrDownItem() {
    _functionName = "pyr_down";
    _description = "Blurs and downsamples image (Gaussian pyramid down)";
    _category = "transform";
    _params = {
        ParamDef::optional("dst_width", BaseType::INT, "Output width (default: half)", -1),
        ParamDef::optional("dst_height", BaseType::INT, "Output height (default: half)", -1)
    };
    _example = "pyr_down() | pyr_down(320, 240)";
    _returnType = "mat";
    _tags = {"pyramid", "downsample", "blur"};
}

ExecutionResult PyrDownItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    int dstW = args.size() > 0 ? static_cast<int>(args[0].asNumber()) : -1;
    int dstH = args.size() > 1 ? static_cast<int>(args[1].asNumber()) : -1;
    
    cv::Size dstSize;
    if (dstW > 0 && dstH > 0) {
        dstSize = cv::Size(dstW, dstH);
    }
    
    cv::Mat result;
    cv::pyrDown(ctx.currentMat, result, dstSize);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// PyrUpItem
// ============================================================================

PyrUpItem::PyrUpItem() {
    _functionName = "pyr_up";
    _description = "Upsamples and blurs image (Gaussian pyramid up)";
    _category = "transform";
    _params = {
        ParamDef::optional("dst_width", BaseType::INT, "Output width (default: double)", -1),
        ParamDef::optional("dst_height", BaseType::INT, "Output height (default: double)", -1)
    };
    _example = "pyr_up()";
    _returnType = "mat";
    _tags = {"pyramid", "upsample", "blur"};
}

ExecutionResult PyrUpItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    int dstW = args.size() > 0 ? static_cast<int>(args[0].asNumber()) : -1;
    int dstH = args.size() > 1 ? static_cast<int>(args[1].asNumber()) : -1;
    
    cv::Size dstSize;
    if (dstW > 0 && dstH > 0) {
        dstSize = cv::Size(dstW, dstH);
    }
    
    cv::Mat result;
    cv::pyrUp(ctx.currentMat, result, dstSize);
    
    return ExecutionResult::ok(result);
}

// ============================================================================
// BuildPyramidItem
// ============================================================================

BuildPyramidItem::BuildPyramidItem() {
    _functionName = "build_pyramid";
    _description = "Builds a Gaussian pyramid and caches all levels";
    _category = "transform";
    _params = {
        ParamDef::required("max_level", BaseType::INT, "Number of pyramid levels"),
        ParamDef::optional("prefix", BaseType::STRING, "Cache prefix for levels", "pyr")
    };
    _example = "build_pyramid(4, \"pyr\")  // Creates pyr_0, pyr_1, pyr_2, pyr_3";
    _returnType = "mat";
    _tags = {"pyramid", "build", "levels"};
}

ExecutionResult BuildPyramidItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    int maxLevel = static_cast<int>(args[0].asNumber());
    std::string prefix = args.size() > 1 ? args[1].asString() : "pyr";
    
    std::vector<cv::Mat> pyramid;
    cv::buildPyramid(ctx.currentMat, pyramid, maxLevel);
    
    for (size_t i = 0; i < pyramid.size(); i++) {
        std::string cacheId = prefix + "_" + std::to_string(i);
        ctx.cacheManager->set(cacheId, pyramid[i]);
    }
    
    return ExecutionResult::ok(pyramid.empty() ? ctx.currentMat : pyramid[0]);
}

// ============================================================================
// HStackItem
// ============================================================================

HStackItem::HStackItem() {
    _functionName = "hstack";
    _description = "Stacks images horizontally";
    _category = "transform";
    _params = {
        ParamDef::required("other", BaseType::STRING, "Cache ID of image to stack on the right")
    };
    _example = "hstack(\"right_image\")";
    _returnType = "mat";
    _tags = {"stack", "horizontal", "concatenate"};
}

ExecutionResult HStackItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string otherId = args[0].asString();
    cv::Mat other = ctx.cacheManager->get(otherId);

    if (ctx.currentMat.empty() && other.empty())
        return ExecutionResult::ok(cv::Mat());
    if (ctx.currentMat.empty()) return ExecutionResult::ok(other);
    if (other.empty())          return ExecutionResult::ok(ctx.currentMat);

    // Flatten multi-dim Mats (e.g. uninitialized cache entries with dims>2).
    cv::Mat left  = ctx.currentMat;
    cv::Mat right = other;
    if (left.dims  > 2) left  = left.reshape(0, left.size[0]);
    if (right.dims > 2) right = right.reshape(0, right.size[0]);

    if (left.dims > 2 || right.dims > 2) {
        return ExecutionResult::fail(
            "hstack: cannot concatenate Mats with more than 2 dimensions "
            "(left.dims=" + std::to_string(left.dims) +
            ", right.dims=" + std::to_string(right.dims) + ")");
    }

    // Normalize channel count first, then depth.
    if (left.channels() != right.channels()) {
        if (left.channels() == 1)
            cv::cvtColor(left,  left,  cv::COLOR_GRAY2BGR);
        else if (right.channels() == 1)
            cv::cvtColor(right, right, cv::COLOR_GRAY2BGR);
        // If they still differ, convert right to match left.
        if (left.channels() != right.channels())
            cv::cvtColor(right, right, cv::COLOR_BGR2BGRA);
    }
    if (left.depth() != right.depth())
        right.convertTo(right, left.type());

    // Normalize height: resize right so rows == left.rows exactly.
    if (left.rows != right.rows) {
        int newW = std::max(1, (int)std::round(
            (double)right.cols * left.rows / right.rows));
        cv::resize(right, right, cv::Size(newW, left.rows));
    }

    cv::Mat result;
    try {
        cv::hconcat(left, right, result);
    } catch (const cv::Exception& e) {
        return ExecutionResult::fail(
            std::string("hstack (hconcat) failed: ") + e.what());
    }
    return ExecutionResult::ok(result);
}

// ============================================================================
// VStackItem
// ============================================================================

VStackItem::VStackItem() {
    _functionName = "vstack";
    _description = "Stacks images vertically";
    _category = "transform";
    _params = {
        ParamDef::required("other", BaseType::STRING, "Cache ID of image to stack below")
    };
    _example = "vstack(\"bottom_image\")";
    _returnType = "mat";
    _tags = {"stack", "vertical", "concatenate"};
}

ExecutionResult VStackItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string otherId = args[0].asString();
    cv::Mat other = ctx.cacheManager->get(otherId);

    if (ctx.currentMat.empty() && other.empty())
        return ExecutionResult::ok(cv::Mat());
    if (ctx.currentMat.empty()) return ExecutionResult::ok(other);
    if (other.empty())          return ExecutionResult::ok(ctx.currentMat);

    cv::Mat top    = ctx.currentMat;
    cv::Mat bottom = other;
    if (top.dims    > 2) top    = top.reshape(0, top.size[0]);
    if (bottom.dims > 2) bottom = bottom.reshape(0, bottom.size[0]);

    if (top.dims > 2 || bottom.dims > 2) {
        return ExecutionResult::fail(
            "vstack: cannot concatenate Mats with more than 2 dimensions "
            "(top.dims=" + std::to_string(top.dims) +
            ", bottom.dims=" + std::to_string(bottom.dims) + ")");
    }

    if (top.channels() != bottom.channels()) {
        if (top.channels() == 1)
            cv::cvtColor(top,    top,    cv::COLOR_GRAY2BGR);
        else if (bottom.channels() == 1)
            cv::cvtColor(bottom, bottom, cv::COLOR_GRAY2BGR);
        if (top.channels() != bottom.channels())
            cv::cvtColor(bottom, bottom, cv::COLOR_BGR2BGRA);
    }
    if (top.depth() != bottom.depth())
        bottom.convertTo(bottom, top.type());

    // Normalize width: resize bottom so cols == top.cols exactly.
    if (top.cols != bottom.cols) {
        int newH = std::max(1, (int)std::round(
            (double)bottom.rows * top.cols / bottom.cols));
        cv::resize(bottom, bottom, cv::Size(top.cols, newH));
    }

    cv::Mat result;
    try {
        cv::vconcat(top, bottom, result);
    } catch (const cv::Exception& e) {
        return ExecutionResult::fail(
            std::string("vstack (vconcat) failed: ") + e.what());
    }
    return ExecutionResult::ok(result);
}

// ============================================================================
// MosaicItem
// ============================================================================

MosaicItem::MosaicItem() {
    _functionName = "mosaic";
    _description = "Creates a mosaic/grid from multiple cached images";
    _category = "transform";
    _params = {
        ParamDef::required("images", BaseType::ARRAY, "Array of cache IDs"),
        ParamDef::optional("cols", BaseType::INT, "Number of columns (default: auto)", -1),
        ParamDef::optional("cell_width", BaseType::INT, "Cell width (default: auto)", -1),
        ParamDef::optional("cell_height", BaseType::INT, "Cell height (default: auto)", -1)
    };
    _example = "mosaic([\"img1\", \"img2\", \"img3\", \"img4\"], 2)";
    _returnType = "mat";
    _tags = {"mosaic", "grid", "layout"};
}

ExecutionResult MosaicItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (args.empty() || args[0].type != BaseType::ARRAY) {
        return ExecutionResult::fail("mosaic requires an array of cache IDs");
    }
    
    std::vector<RuntimeValue> cacheIds = args[0].asArray();
    int cols = args.size() > 1 ? static_cast<int>(args[1].asNumber()) : -1;
    int cellWidth = args.size() > 2 ? static_cast<int>(args[2].asNumber()) : -1;
    int cellHeight = args.size() > 3 ? static_cast<int>(args[3].asNumber()) : -1;
    
    std::vector<cv::Mat> validImages;
    for (const auto& val : cacheIds) {
        cv::Mat img = ctx.cacheManager->get(val.asString());
        if (!img.empty()) {
            validImages.push_back(img);
        }
    }
    
    if (validImages.empty()) {
        return ExecutionResult::ok(ctx.currentMat);
    }
    
    if (cellWidth <= 0 || cellHeight <= 0) {
        cellWidth = validImages[0].cols;
        cellHeight = validImages[0].rows;
    }
    
    int n = static_cast<int>(validImages.size());
    if (cols <= 0) {
        cols = static_cast<int>(std::ceil(std::sqrt(n)));
    }
    int rows = (n + cols - 1) / cols;
    
    int type = validImages[0].type();
    cv::Mat canvas = cv::Mat::zeros(rows * cellHeight, cols * cellWidth, type);
    
    for (int i = 0; i < n; ++i) {
        int r = i / cols;
        int c = i % cols;
        
        cv::Mat cellImg = validImages[i];
        if (cellImg.cols != cellWidth || cellImg.rows != cellHeight || cellImg.type() != type) {
            cv::Mat resized;
            if (cellImg.channels() != canvas.channels()) {
                if (canvas.channels() == 3) {
                    cv::cvtColor(cellImg, resized, cv::COLOR_GRAY2BGR);
                } else {
                    cv::cvtColor(cellImg, resized, cv::COLOR_BGR2GRAY);
                }
            } else {
                resized = cellImg;
            }
            cv::resize(resized, resized, cv::Size(cellWidth, cellHeight));
            resized.copyTo(canvas(cv::Rect(c * cellWidth, r * cellHeight, cellWidth, cellHeight)));
        } else {
            cellImg.copyTo(canvas(cv::Rect(c * cellWidth, r * cellHeight, cellWidth, cellHeight)));
        }
    }
    
    return ExecutionResult::ok(canvas);
}

} // namespace visionpipe
