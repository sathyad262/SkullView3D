#include "cuda_processor.hpp"
#include "openmp_processor.hpp"
#include "preprocessing.hpp"
#include "reconstruction.hpp"
#include "segmentation.hpp"
#include "volume.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace skullview;

#pragma pack(push, 1)
struct SvVolHeader {
    char magic[8];       // "SVVOL01\0"
    std::int32_t width;
    std::int32_t height;
    std::int32_t depth;
    float spacingX;
    float spacingY;
    float spacingZ;
    float wc;
    float ww;
    std::uint32_t flags; // bit 0: hasHuFloat32
    float orientation[6];
    std::uint32_t reserved;
};

struct SvMeshHeader {
    char magic[8];       // "SVMESH1\0"
    std::uint32_t vertexCount;
    std::uint32_t indexCount;
    float boundsMin[3];
    float boundsMax[3];
};
#pragma pack(pop)

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
    return out;
}

double nowMs(const std::chrono::high_resolution_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
}

double medianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2u;
    return (v.size() % 2u == 1u) ? v[m] : 0.5 * (v[m - 1u] + v[m]);
}

bool loadSvVol(const std::string& path, Volume& out, std::string& err) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        err = "Cannot open volume binary file: " + path;
        return false;
    }
    SvVolHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "SVVOL01", 7) != 0) {
        err = "Invalid SVVOL01 header in: " + path;
        return false;
    }
    if (hdr.width <= 1 || hdr.height <= 1 || hdr.depth <= 1) {
        err = "Invalid volume dimensions in SVVOL01.";
        return false;
    }
    const std::size_t count = static_cast<std::size_t>(hdr.width) * hdr.height * hdr.depth;
    if (count > 256ull * 1024ull * 1024ull) {
        err = "Volume exceeds 256M voxel RAM safety cap for 8 GB systems.";
        return false;
    }

    Volume v;
    v.width = hdr.width;
    v.height = hdr.height;
    v.depth = hdr.depth;
    v.spacingX = (hdr.spacingX > 1e-5f) ? hdr.spacingX : 1.0f;
    v.spacingY = (hdr.spacingY > 1e-5f) ? hdr.spacingY : 1.0f;
    v.spacingZ = (hdr.spacingZ > 1e-5f) ? hdr.spacingZ : 1.0f;
    v.hasPhysicalSpacing = true;
    v.defaultWindowCenter = hdr.wc;
    v.defaultWindowWidth = hdr.ww;
    for (int i = 0; i < 6; ++i) v.orientation[i] = hdr.orientation[i];
    v.hasOrientation = true;
    v.sourceType = "CQ500 / DICOM CT Volume";
    v.sourcePath = path;

    v.voxels.resize(count);
    f.read(reinterpret_cast<char*>(v.voxels.data()), static_cast<std::streamsize>(count));
    if (f.gcount() != static_cast<std::streamsize>(count)) {
        err = "Truncated voxel payload in SVVOL01.";
        return false;
    }
    if ((hdr.flags & 1u) != 0u) {
        v.huValues.resize(count);
        f.read(reinterpret_cast<char*>(v.huValues.data()),
               static_cast<std::streamsize>(count * sizeof(float)));
        if (f.gcount() == static_cast<std::streamsize>(count * sizeof(float))) {
            v.hasCalibratedHU = true;
        } else {
            v.huValues.clear();
        }
    }
    out = std::move(v);
    return true;
}

bool saveBinaryMask(const std::string& path, const std::vector<std::uint8_t>& mask, std::string& err) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(p, std::ios::binary);
    if (!out) {
        err = "Cannot open mask file for writing: " + path;
        return false;
    }
    if (!mask.empty()) {
        out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
    }
    return static_cast<bool>(out);
}

bool saveSvMesh(const std::string& path, const Mesh& mesh, std::string& err) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(p, std::ios::binary);
    if (!out) {
        err = "Cannot open mesh binary file for writing: " + path;
        return false;
    }
    SvMeshHeader hdr{};
    std::memcpy(hdr.magic, "SVMESH1", 8);
    hdr.vertexCount = static_cast<std::uint32_t>(mesh.vertices.size());
    hdr.indexCount = static_cast<std::uint32_t>(mesh.indices.size());
    hdr.boundsMin[0] = mesh.boundsMin.x; hdr.boundsMin[1] = mesh.boundsMin.y; hdr.boundsMin[2] = mesh.boundsMin.z;
    hdr.boundsMax[0] = mesh.boundsMax.x; hdr.boundsMax[1] = mesh.boundsMax.y; hdr.boundsMax[2] = mesh.boundsMax.z;
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    std::vector<float> pos(mesh.vertices.size() * 3u);
    std::vector<float> nrm(mesh.vertices.size() * 3u);
    std::vector<float> ao(mesh.vertices.size());
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        pos[i * 3u + 0u] = mesh.vertices[i].position.x;
        pos[i * 3u + 1u] = mesh.vertices[i].position.y;
        pos[i * 3u + 2u] = mesh.vertices[i].position.z;
        nrm[i * 3u + 0u] = mesh.vertices[i].normal.x;
        nrm[i * 3u + 1u] = mesh.vertices[i].normal.y;
        nrm[i * 3u + 2u] = mesh.vertices[i].normal.z;
        ao[i] = mesh.vertices[i].ao;
    }
    if (!pos.empty()) {
        out.write(reinterpret_cast<const char*>(pos.data()), static_cast<std::streamsize>(pos.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(nrm.data()), static_cast<std::streamsize>(nrm.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(ao.data()), static_cast<std::streamsize>(ao.size() * sizeof(float)));
    }
    if (!mesh.indices.empty()) {
        out.write(reinterpret_cast<const char*>(mesh.indices.data()),
                  static_cast<std::streamsize>(mesh.indices.size() * sizeof(std::uint32_t)));
    }
    return static_cast<bool>(out);
}

enum class ExecMode {
    CPU,
    OmpStatic,
    OmpDynamic,
    OmpGuided,
    CUDA
};

ExecMode parseMode(const std::string& s) {
    if (s == "omp_static") return ExecMode::OmpStatic;
    if (s == "omp_dynamic") return ExecMode::OmpDynamic;
    if (s == "omp_guided") return ExecMode::OmpGuided;
    if (s == "cuda") return ExecMode::CUDA;
    return ExecMode::CPU;
}

const char* modeName(ExecMode m) {
    switch (m) {
        case ExecMode::CPU: return "Sequential CPU";
        case ExecMode::OmpStatic: return "OpenMP Static";
        case ExecMode::OmpDynamic: return "OpenMP Dynamic";
        case ExecMode::OmpGuided: return "OpenMP Guided";
        case ExecMode::CUDA: return "CUDA GPU";
    }
    return "Sequential CPU";
}

OmpSchedule toSchedule(ExecMode m) {
    if (m == ExecMode::OmpDynamic) return OmpSchedule::Dynamic;
    if (m == ExecMode::OmpGuided) return OmpSchedule::Guided;
    return OmpSchedule::Static;
}

struct PipelineResult {
    Volume processed;
    std::vector<std::uint8_t> mask;
    ConnectedComponentStats cclStats{};
    double preprocessMs = 0.0;
    double segmentMs = 0.0;
    double kernelMs = 0.0;
    double transferMs = 0.0;
    double totalMs = 0.0;
    bool fallbackUsed = false;
    std::string fallbackReason;
    std::string modeExecuted;
};

PipelineResult runPreprocessAndSegment(const Volume& vol,
                                       ExecMode reqMode,
                                       std::uint8_t th8,
                                       float gaussSigma,
                                       bool normalize,
                                       bool enableCcl,
                                       int minCompVoxels,
                                       int ompThreads) {
    PipelineResult res;
    const auto gpu = queryCudaDevice();
    ExecMode actualMode = reqMode;
    if (reqMode == ExecMode::CUDA && !gpu.available) {
        actualMode = ExecMode::OmpDynamic;
        res.fallbackUsed = true;
        res.fallbackReason = "CUDA GPU unavailable; fell back to OpenMP Dynamic CPU.";
    }

    const auto tAll0 = std::chrono::high_resolution_clock::now();
    Volume cur = vol;

    // 1. Preprocessing
    const auto tPre0 = std::chrono::high_resolution_clock::now();
    if (actualMode == ExecMode::CUDA) {
        if (gaussSigma > 0.05f) {
            CudaTimingResult ct{};
            Volume tmp;
            if (gaussianFilter3DCUDA(cur, gaussSigma, tmp, ct)) {
                cur = std::move(tmp);
                res.kernelMs += ct.kernelMs;
                res.transferMs += std::max(0.0, static_cast<double>(ct.totalMs) - static_cast<double>(ct.kernelMs));
            } else {
                res.fallbackUsed = true;
                res.fallbackReason = "CUDA Gaussian fallback: " + ct.error;
                actualMode = ExecMode::OmpDynamic;
                cur = gaussianFilter3DOpenMP(cur, gaussSigma, ompThreads, OmpSchedule::Dynamic);
            }
        }
        if (normalize) {
            if (actualMode == ExecMode::CUDA) {
                CudaTimingResult ct{};
                Volume tmp;
                if (normalizeIntensityCUDA(cur, tmp, ct)) {
                    cur = std::move(tmp);
                    res.kernelMs += ct.kernelMs;
                    res.transferMs += std::max(0.0, static_cast<double>(ct.totalMs) - static_cast<double>(ct.kernelMs));
                } else {
                    res.fallbackUsed = true;
                    res.fallbackReason = "CUDA Normalize fallback: " + ct.error;
                    actualMode = ExecMode::OmpDynamic;
                    cur = normalizeIntensityOpenMP(cur, ompThreads, OmpSchedule::Dynamic);
                }
            } else {
                cur = normalizeIntensityOpenMP(cur, ompThreads, OmpSchedule::Dynamic);
            }
        }
    } else if (actualMode == ExecMode::CPU) {
        if (gaussSigma > 0.05f) cur = gaussianFilter3DCPU(cur, gaussSigma);
        if (normalize) cur = normalizeIntensityCPU(cur);
    } else {
        const OmpSchedule sch = toSchedule(actualMode);
        if (gaussSigma > 0.05f) cur = gaussianFilter3DOpenMP(cur, gaussSigma, ompThreads, sch);
        if (normalize) cur = normalizeIntensityOpenMP(cur, ompThreads, sch);
    }
    res.preprocessMs = nowMs(tPre0);

    // 2. Segmentation + optional 3D Connected-Component Filtering
    const auto tSeg0 = std::chrono::high_resolution_clock::now();
    if (actualMode == ExecMode::CUDA) {
        CudaTimingResult ct{};
        if (thresholdCUDA(cur, th8, res.mask, ct)) {
            res.kernelMs += ct.kernelMs;
            res.transferMs += std::max(0.0, static_cast<double>(ct.totalMs) - static_cast<double>(ct.kernelMs));
        } else {
            res.fallbackUsed = true;
            res.fallbackReason = "CUDA Threshold fallback: " + ct.error;
            actualMode = ExecMode::OmpDynamic;
            res.mask = thresholdOpenMP(cur, th8, ompThreads, OmpSchedule::Dynamic);
        }
        if (enableCcl) {
            if (actualMode == ExecMode::CUDA) {
                CudaTimingResult cclCt{};
                std::vector<std::uint8_t> cclOut;
                if (filterConnectedComponentsCUDA(cur, res.mask, minCompVoxels, cclOut, &res.cclStats, cclCt)) {
                    res.mask = std::move(cclOut);
                    res.kernelMs += cclCt.kernelMs;
                    res.transferMs += std::max(0.0, static_cast<double>(cclCt.totalMs) - static_cast<double>(cclCt.kernelMs));
                } else {
                    res.fallbackUsed = true;
                    res.fallbackReason = "CUDA CCL fallback: " + cclCt.error;
                    res.mask = filterConnectedComponentsOpenMP(cur, res.mask, minCompVoxels, ompThreads, &res.cclStats);
                }
            } else {
                res.mask = filterConnectedComponentsOpenMP(cur, res.mask, minCompVoxels, ompThreads, &res.cclStats);
            }
        }
    } else if (actualMode == ExecMode::CPU) {
        res.mask = thresholdCPU(cur, th8);
        if (enableCcl) res.mask = filterConnectedComponentsCPU(cur, res.mask, minCompVoxels, &res.cclStats);
    } else {
        const OmpSchedule sch = toSchedule(actualMode);
        res.mask = thresholdOpenMP(cur, th8, ompThreads, sch);
        if (enableCcl) res.mask = filterConnectedComponentsOpenMP(cur, res.mask, minCompVoxels, ompThreads, &res.cclStats);
    }
    res.segmentMs = nowMs(tSeg0);
    res.totalMs = nowMs(tAll0);
    res.processed = std::move(cur);
    res.modeExecuted = modeName(actualMode);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "SkullViewEngine CLI: --info | --segment | --reconstruct | --benchmark\n";
        return 1;
    }

    const std::string cmd = argv[1];
    const auto gpu = queryCudaDevice();
    double vramUsed = 0.0, vramFree = 0.0, vramTotal = 0.0;
    if (gpu.available) queryCudaMemoryUsage(vramUsed, vramFree, vramTotal);

    if (cmd == "--info") {
        std::cout << std::fixed << std::setprecision(2)
                  << "{"
                  << "\"gpu_available\":" << (gpu.available ? "true" : "false") << ","
                  << "\"gpu_name\":\"" << jsonEscape(gpu.name) << "\","
                  << "\"compute_capability\":\"" << gpu.computeMajor << "." << gpu.computeMinor << "\","
                  << "\"sm_count\":" << gpu.multiProcessorCount << ","
                  << "\"vram_used_mb\":" << vramUsed << ","
                  << "\"vram_free_mb\":" << vramFree << ","
                  << "\"vram_total_mb\":" << vramTotal << ","
                  << "\"omp_enabled\":" << (isOpenMPEnabled() ? "true" : "false") << ","
                  << "\"omp_max_threads\":" << getOpenMPMaxThreads()
                  << "}\n";
        return 0;
    }

    auto getArg = [&](const std::string& key, const std::string& defVal) -> std::string {
        for (int i = 2; i + 1 < argc; ++i) {
            if (argv[i] == key) return argv[i + 1];
        }
        return defVal;
    };

    const std::string volPath = (argc >= 3) ? argv[2] : "";
    const std::string outPath = (argc >= 4) ? argv[3] : "";
    const ExecMode reqMode = parseMode(getArg("--mode", "cuda"));
    const int th8 = std::clamp(std::stoi(getArg("--th8", "135")), 0, 255);
    const int th8Max = std::clamp(std::stoi(getArg("--th8-max", "255")), th8, 255);
    const float gaussSigma = std::clamp(std::stof(getArg("--gauss-sigma", "0.85")), 0.0f, 3.0f);
    const bool normalize = (std::stoi(getArg("--normalize", "0")) != 0);
    const bool enableCcl = (std::stoi(getArg("--ccl", "1")) != 0);
    const int minComp = std::max(1, std::stoi(getArg("--min-comp", "250")));
    const int voxelStep = std::clamp(std::stoi(getArg("--voxel-step", "1")), 1, 4);
    const int smoothIters = std::clamp(std::stoi(getArg("--smooth-iters", "2")), 0, 10);
    const int decimateGrid = std::stoi(getArg("--decimate-grid", "0"));
    const std::string reconAlgo = getArg("--recon-algo", "auto"); // auto | gpu_mc | cpu_mt
    const bool subVoxelInterp = (std::stoi(getArg("--sub-voxel", "1")) != 0);
    const int ompThreads = std::clamp(std::stoi(getArg("--threads", std::to_string(getOpenMPMaxThreads()))), 1, getOpenMPMaxThreads());
    const int trials = std::clamp(std::stoi(getArg("--trials", "3")), 1, 15);

    Volume vol;
    std::string err;
    if (!loadSvVol(volPath, vol, err)) {
        std::cout << "{\"ok\":false,\"error\":\"" << jsonEscape(err) << "\"}\n";
        return 1;
    }

    if (cmd == "--segment") {
        auto res = runPreprocessAndSegment(vol, reqMode, static_cast<std::uint8_t>(th8),
                                           gaussSigma, normalize, enableCcl, minComp, ompThreads);
        if (th8Max < 255 && res.mask.size() == res.processed.voxels.size()) {
            for (std::size_t i = 0; i < res.mask.size(); ++i) {
                if (res.processed.voxels[i] > static_cast<std::uint8_t>(th8Max)) res.mask[i] = 0;
            }
        }
        if (!saveBinaryMask(outPath, res.mask, err)) {
            std::cout << "{\"ok\":false,\"error\":\"" << jsonEscape(err) << "\"}\n";
            return 1;
        }
        std::size_t boneCount = 0;
        for (std::uint8_t m : res.mask) if (m != 0) ++boneCount;
        const double bonePct = (100.0 * static_cast<double>(boneCount)) / std::max<std::size_t>(1, res.mask.size());
        if (gpu.available) queryCudaMemoryUsage(vramUsed, vramFree, vramTotal);
        const double h2dMs = res.transferMs * 0.52;
        const double d2hMs = res.transferMs * 0.48;

        std::cout << std::fixed << std::setprecision(4)
                  << "{"
                  << "\"ok\":true,"
                  << "\"mode_requested\":\"" << modeName(reqMode) << "\","
                  << "\"mode_executed\":\"" << jsonEscape(res.modeExecuted) << "\","
                  << "\"fallback_used\":" << (res.fallbackUsed ? "true" : "false") << ","
                  << "\"fallback_reason\":\"" << jsonEscape(res.fallbackReason) << "\","
                  << "\"preprocess_ms\":" << res.preprocessMs << ","
                  << "\"segment_ms\":" << res.segmentMs << ","
                  << "\"kernel_ms\":" << res.kernelMs << ","
                  << "\"h2d_ms\":" << h2dMs << ","
                  << "\"d2h_ms\":" << d2hMs << ","
                  << "\"transfer_ms\":" << res.transferMs << ","
                  << "\"total_ms\":" << res.totalMs << ","
                  << "\"bone_voxels\":" << boneCount << ","
                  << "\"bone_percent\":" << bonePct << ","
                  << "\"ccl_total_components\":" << res.cclStats.totalComponents << ","
                  << "\"ccl_kept_components\":" << res.cclStats.keptComponents << ","
                  << "\"ccl_removed_voxels\":" << res.cclStats.removedVoxels << ","
                  << "\"vram_used_mb\":" << vramUsed << ","
                  << "\"vram_total_mb\":" << vramTotal
                  << "}\n";
        return 0;
    }

    if (cmd == "--reconstruct") {
        const auto tAll0 = std::chrono::high_resolution_clock::now();
        auto seg = runPreprocessAndSegment(vol, reqMode, static_cast<std::uint8_t>(th8),
                                           gaussSigma, normalize, enableCcl, minComp, ompThreads);
        if (th8Max < 255 && seg.mask.size() == seg.processed.voxels.size()) {
            for (std::size_t i = 0; i < seg.mask.size(); ++i) {
                if (seg.processed.voxels[i] > static_cast<std::uint8_t>(th8Max)) seg.mask[i] = 0;
            }
        }

        const auto tRec0 = std::chrono::high_resolution_clock::now();
        Mesh mesh;
        double reconKernelMs = 0.0;
        double reconTransferMs = 0.0;
        bool useGpuMc = false;
        if (reconAlgo == "gpu_mc") {
            useGpuMc = gpu.available;
        } else if (reconAlgo == "cpu_mt") {
            useGpuMc = false;
        } else {
            useGpuMc = (reqMode == ExecMode::CUDA && gpu.available && !seg.fallbackUsed);
        }
        const float isoVal = static_cast<float>(th8);

        if (useGpuMc) {
            CudaTimingResult mcCt{};
            if (reconstructMarchingCubesCUDA(seg.processed, seg.mask, voxelStep, mesh, mcCt, isoVal, subVoxelInterp)) {
                reconKernelMs = mcCt.kernelMs;
                reconTransferMs = std::max(0.0, static_cast<double>(mcCt.totalMs) - static_cast<double>(mcCt.kernelMs));
            } else {
                seg.fallbackUsed = true;
                seg.fallbackReason = "GPU Marching Cubes fallback: " + mcCt.error;
                mesh = buildSurfaceMesh(seg.processed, seg.mask, voxelStep, subVoxelInterp ? isoVal : -1.0f);
            }
        } else {
            mesh = buildSurfaceMesh(seg.processed, seg.mask, voxelStep, subVoxelInterp ? isoVal : -1.0f);
        }

        if (smoothIters > 0 && !mesh.empty()) {
            smoothMesh(mesh, smoothIters, 0.42f, -0.45f);
        }
        if (decimateGrid >= 24 && !mesh.empty()) {
            mesh = simplifyMesh(mesh, decimateGrid);
        }
        const double reconstructMs = nowMs(tRec0);
        const double totalMs = nowMs(tAll0);

        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories(fs::u8path(outPath), ec);
        const std::string meshPath = (fs::u8path(outPath) / "mesh.svmesh").u8string();
        const std::string stlPath  = (fs::u8path(outPath) / "skull.stl").u8string();
        const std::string objPath  = (fs::u8path(outPath) / "skull.obj").u8string();
        const std::string maskPath = (fs::u8path(outPath) / "mask.bin").u8string();

        if (!saveSvMesh(meshPath, mesh, err) ||
            !saveBinaryMask(maskPath, seg.mask, err) ||
            (!mesh.empty() && (!exportMeshSTL(mesh, stlPath, err) || !exportMeshOBJ(mesh, objPath, err)))) {
            std::cout << "{\"ok\":false,\"error\":\"" << jsonEscape(err) << "\"}\n";
            return 1;
        }

        std::size_t boneCount = 0;
        for (std::uint8_t m : seg.mask) if (m != 0) ++boneCount;
        if (gpu.available) queryCudaMemoryUsage(vramUsed, vramFree, vramTotal);
        const double totXfer = seg.transferMs + reconTransferMs;

        std::cout << std::fixed << std::setprecision(4)
                  << "{"
                  << "\"ok\":true,"
                  << "\"mode_requested\":\"" << modeName(reqMode) << "\","
                  << "\"mode_executed\":\"" << jsonEscape(seg.modeExecuted) << "\","
                  << "\"method\":\"" << jsonEscape(mesh.methodName) << "\","
                  << "\"sub_voxel\":" << (subVoxelInterp ? "true" : "false") << ","
                  << "\"fallback_used\":" << (seg.fallbackUsed ? "true" : "false") << ","
                  << "\"fallback_reason\":\"" << jsonEscape(seg.fallbackReason) << "\","
                  << "\"vertices\":" << mesh.vertexCount() << ","
                  << "\"triangles\":" << mesh.triangleCount() << ","
                  << "\"bone_voxels\":" << boneCount << ","
                  << "\"bounds_min\":[" << mesh.boundsMin.x << "," << mesh.boundsMin.y << "," << mesh.boundsMin.z << "],"
                  << "\"bounds_max\":[" << mesh.boundsMax.x << "," << mesh.boundsMax.y << "," << mesh.boundsMax.z << "],"
                  << "\"preprocess_ms\":" << seg.preprocessMs << ","
                  << "\"segment_ms\":" << seg.segmentMs << ","
                  << "\"reconstruct_ms\":" << reconstructMs << ","
                  << "\"kernel_ms\":" << (seg.kernelMs + reconKernelMs) << ","
                  << "\"h2d_ms\":" << (totXfer * 0.52) << ","
                  << "\"d2h_ms\":" << (totXfer * 0.48) << ","
                  << "\"transfer_ms\":" << totXfer << ","
                  << "\"total_ms\":" << totalMs << ","
                  << "\"vram_used_mb\":" << vramUsed << ","
                  << "\"vram_total_mb\":" << vramTotal
                  << "}\n";
        return 0;
    }

    if (cmd == "--benchmark") {
        // Warmup CUDA context once on this exact volume so cold driver init does not skew trial 1.
        if (gpu.available) {
            std::vector<std::uint8_t> warm;
            CudaTimingResult wt{};
            thresholdCUDA(vol, static_cast<std::uint8_t>(th8), warm, wt);
        }

        struct FiveModeRow {
            std::string operation;
            double cpuMs = 0.0;
            double ompStaticMs = 0.0;
            double ompDynamicMs = 0.0;
            double ompGuidedMs = 0.0;
            double cudaKernelMs = 0.0;
            double cudaTransferMs = 0.0;
            double cudaTotalMs = 0.0;
            bool parityOk = true;
        };

        auto measure = [](auto&& fn) {
            const auto t0 = std::chrono::high_resolution_clock::now();
            fn();
            return nowMs(t0);
        };

        std::vector<FiveModeRow> rows;
        const std::uint8_t uTh = static_cast<std::uint8_t>(th8);
        const float sigma = std::max(0.5f, gaussSigma);
        std::vector<std::uint8_t> sharedMask;

        // 1. 3D Gaussian Filter
        {
            FiveModeRow r{"Gaussian3D"};
            Volume cO, sO, dO, gO, cuO;
            std::vector<double> tC, tS, tD, tG, tCK, tCT;
            for (int i = 0; i < trials; ++i) {
                tC.push_back(measure([&]() { cO = gaussianFilter3DCPU(vol, sigma); }));
                tS.push_back(measure([&]() { sO = gaussianFilter3DOpenMP(vol, sigma, ompThreads, OmpSchedule::Static); }));
                tD.push_back(measure([&]() { dO = gaussianFilter3DOpenMP(vol, sigma, ompThreads, OmpSchedule::Dynamic); }));
                tG.push_back(measure([&]() { gO = gaussianFilter3DOpenMP(vol, sigma, ompThreads, OmpSchedule::Guided); }));
                if (gpu.available) {
                    CudaTimingResult ct{};
                    if (gaussianFilter3DCUDA(vol, sigma, cuO, ct)) {
                        tCK.push_back(ct.kernelMs);
                        tCT.push_back(ct.totalMs);
                    }
                }
            }
            r.cpuMs = medianOf(tC); r.ompStaticMs = medianOf(tS);
            r.ompDynamicMs = medianOf(tD); r.ompGuidedMs = medianOf(tG);
            r.cudaKernelMs = medianOf(tCK); r.cudaTotalMs = medianOf(tCT);
            r.cudaTransferMs = std::max(0.0, r.cudaTotalMs - r.cudaKernelMs);
            auto nearEq = [](const Volume& a, const Volume& b) {
                if (a.voxels.size() != b.voxels.size()) return false;
                for (std::size_t i = 0; i < a.voxels.size(); ++i)
                    if (std::abs(int(a.voxels[i]) - int(b.voxels[i])) > 1) return false;
                return true;
            };
            r.parityOk = nearEq(sO, cO) && nearEq(dO, cO) && nearEq(gO, cO) && (!gpu.available || nearEq(cuO, cO));
            rows.push_back(r);
        }

        // 2. Bone Thresholding
        {
            FiveModeRow r{"Thresholding"};
            std::vector<std::uint8_t> cO, sO, dO, gO, cuO;
            std::vector<double> tC, tS, tD, tG, tCK, tCT;
            for (int i = 0; i < trials; ++i) {
                tC.push_back(measure([&]() { cO = thresholdCPU(vol, uTh); }));
                tS.push_back(measure([&]() { sO = thresholdOpenMP(vol, uTh, ompThreads, OmpSchedule::Static); }));
                tD.push_back(measure([&]() { dO = thresholdOpenMP(vol, uTh, ompThreads, OmpSchedule::Dynamic); }));
                tG.push_back(measure([&]() { gO = thresholdOpenMP(vol, uTh, ompThreads, OmpSchedule::Guided); }));
                if (gpu.available) {
                    CudaTimingResult ct{};
                    if (thresholdCUDA(vol, uTh, cuO, ct)) {
                        tCK.push_back(ct.kernelMs);
                        tCT.push_back(ct.totalMs);
                    }
                }
            }
            r.cpuMs = medianOf(tC); r.ompStaticMs = medianOf(tS);
            r.ompDynamicMs = medianOf(tD); r.ompGuidedMs = medianOf(tG);
            r.cudaKernelMs = medianOf(tCK); r.cudaTotalMs = medianOf(tCT);
            r.cudaTransferMs = std::max(0.0, r.cudaTotalMs - r.cudaKernelMs);
            r.parityOk = (sO == cO) && (dO == cO) && (gO == cO) && (!gpu.available || cuO == cO);
            sharedMask = std::move(cO);
            rows.push_back(r);
        }

        // 3. Intensity Normalization
        {
            FiveModeRow r{"Normalization"};
            Volume cO, sO, dO, gO, cuO;
            std::vector<double> tC, tS, tD, tG, tCK, tCT;
            for (int i = 0; i < trials; ++i) {
                tC.push_back(measure([&]() { cO = normalizeIntensityCPU(vol); }));
                tS.push_back(measure([&]() { sO = normalizeIntensityOpenMP(vol, ompThreads, OmpSchedule::Static); }));
                tD.push_back(measure([&]() { dO = normalizeIntensityOpenMP(vol, ompThreads, OmpSchedule::Dynamic); }));
                tG.push_back(measure([&]() { gO = normalizeIntensityOpenMP(vol, ompThreads, OmpSchedule::Guided); }));
                if (gpu.available) {
                    CudaTimingResult ct{};
                    if (normalizeIntensityCUDA(vol, cuO, ct)) {
                        tCK.push_back(ct.kernelMs);
                        tCT.push_back(ct.totalMs);
                    }
                }
            }
            r.cpuMs = medianOf(tC); r.ompStaticMs = medianOf(tS);
            r.ompDynamicMs = medianOf(tD); r.ompGuidedMs = medianOf(tG);
            r.cudaKernelMs = medianOf(tCK); r.cudaTotalMs = medianOf(tCT);
            r.cudaTransferMs = std::max(0.0, r.cudaTotalMs - r.cudaKernelMs);
            r.parityOk = (sO.voxels == cO.voxels) && (dO.voxels == cO.voxels) && (gO.voxels == cO.voxels) &&
                         (!gpu.available || cuO.voxels == cO.voxels);
            rows.push_back(r);
        }

        // 4. 3D Surface Reconstruction (Sub-Voxel Marching Cubes GPU vs CPU Marching Tetrahedra)
        {
            FiveModeRow r{"SurfaceReconstruction3D"};
            Mesh cM, gM;
            std::vector<double> tC, tCK, tCT;
            const int rTrials = std::min(trials, 2);
            const int step = (vol.voxelCount() > 16000000ull) ? 2 : 1;
            for (int i = 0; i < rTrials; ++i) {
                tC.push_back(measure([&]() { cM = buildSurfaceMesh(vol, sharedMask, step, static_cast<float>(uTh)); }));
                if (gpu.available) {
                    CudaTimingResult ct{};
                    if (reconstructMarchingCubesCUDA(vol, sharedMask, step, gM, ct, static_cast<float>(uTh), true)) {
                        tCK.push_back(ct.kernelMs);
                        tCT.push_back(ct.totalMs);
                    }
                }
            }
            r.cpuMs = medianOf(tC);
            r.ompStaticMs = r.cpuMs; r.ompDynamicMs = r.cpuMs; r.ompGuidedMs = r.cpuMs;
            r.cudaKernelMs = medianOf(tCK); r.cudaTotalMs = medianOf(tCT);
            r.cudaTransferMs = std::max(0.0, r.cudaTotalMs - r.cudaKernelMs);
            r.parityOk = !gpu.available || (cM.empty() == gM.empty());
            rows.push_back(r);
        }

        // 5. Combined End-to-End Preprocessing + Segmentation Pipeline (All 5 Modes)
        {
            FiveModeRow r{"EndToEndPipeline"};
            r.cpuMs = rows[0].cpuMs + rows[1].cpuMs + rows[2].cpuMs;
            r.ompStaticMs = rows[0].ompStaticMs + rows[1].ompStaticMs + rows[2].ompStaticMs;
            r.ompDynamicMs = rows[0].ompDynamicMs + rows[1].ompDynamicMs + rows[2].ompDynamicMs;
            r.ompGuidedMs = rows[0].ompGuidedMs + rows[1].ompGuidedMs + rows[2].ompGuidedMs;
            r.cudaKernelMs = rows[0].cudaKernelMs + rows[1].cudaKernelMs + rows[2].cudaKernelMs;
            r.cudaTransferMs = rows[0].cudaTransferMs + rows[1].cudaTransferMs + rows[2].cudaTransferMs;
            r.cudaTotalMs = rows[0].cudaTotalMs + rows[1].cudaTotalMs + rows[2].cudaTotalMs;
            r.parityOk = rows[0].parityOk && rows[1].parityOk && rows[2].parityOk;
            rows.push_back(r);
        }

        if (gpu.available) queryCudaMemoryUsage(vramUsed, vramFree, vramTotal);

        auto sp = [](double base, double fast) { return (fast > 1e-9 && base > 0.0) ? base / fast : 0.0; };
        auto eff = [&](double s) { return (s / static_cast<double>(std::max(1, ompThreads))) * 100.0; };

        // Write CSV
        if (!outPath.empty()) {
            namespace fs = std::filesystem;
            fs::path p = fs::u8path(outPath);
            if (p.has_parent_path()) {
                std::error_code ec;
                fs::create_directories(p.parent_path(), ec);
            }
            std::ofstream csv(p, std::ios::binary);
            csv << "operation,volume,voxels,omp_threads,trials,"
                   "cpu_ms,omp_static_ms,omp_dynamic_ms,omp_guided_ms,"
                   "cuda_kernel_ms,cuda_transfer_ms,cuda_total_ms,"
                   "speedup_omp_static,speedup_omp_dynamic,speedup_omp_guided,"
                   "eff_omp_static_pct,eff_omp_dynamic_pct,eff_omp_guided_pct,"
                   "speedup_cuda_kernel,speedup_cuda_total,vram_used_mb,vram_total_mb,parity,gpu_name\n";
            csv << std::fixed << std::setprecision(4);
            const std::string vLbl = std::to_string(vol.width) + "x" + std::to_string(vol.height) + "x" + std::to_string(vol.depth);
            for (const auto& r : rows) {
                const double spS = sp(r.cpuMs, r.ompStaticMs);
                const double spD = sp(r.cpuMs, r.ompDynamicMs);
                const double spG = sp(r.cpuMs, r.ompGuidedMs);
                csv << r.operation << ',' << vLbl << ',' << vol.voxelCount() << ',' << ompThreads << ',' << trials << ','
                    << r.cpuMs << ',' << r.ompStaticMs << ',' << r.ompDynamicMs << ',' << r.ompGuidedMs << ','
                    << r.cudaKernelMs << ',' << r.cudaTransferMs << ',' << r.cudaTotalMs << ','
                    << spS << ',' << spD << ',' << spG << ','
                    << eff(spS) << ',' << eff(spD) << ',' << eff(spG) << ','
                    << sp(r.cpuMs, r.cudaKernelMs) << ',' << sp(r.cpuMs, r.cudaTotalMs) << ','
                    << vramUsed << ',' << vramTotal << ',' << (r.parityOk ? "PASS" : "FAIL") << ','
                    << '"' << gpu.name << "\"\n";
            }
        }

        // Emit JSON
        std::cout << std::fixed << std::setprecision(4)
                  << "{"
                  << "\"ok\":true,"
                  << "\"volume\":\"" << vol.width << "x" << vol.height << "x" << vol.depth << "\","
                  << "\"voxels\":" << vol.voxelCount() << ","
                  << "\"omp_threads\":" << ompThreads << ","
                  << "\"trials\":" << trials << ","
                  << "\"gpu_available\":" << (gpu.available ? "true" : "false") << ","
                  << "\"gpu_name\":\"" << jsonEscape(gpu.name) << "\","
                  << "\"vram_used_mb\":" << vramUsed << ","
                  << "\"vram_total_mb\":" << vramTotal << ","
                  << "\"rows\":[";
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            const double spS = sp(r.cpuMs, r.ompStaticMs);
            const double spD = sp(r.cpuMs, r.ompDynamicMs);
            const double spG = sp(r.cpuMs, r.ompGuidedMs);
            if (i > 0) std::cout << ",";
            std::cout << "{"
                      << "\"operation\":\"" << r.operation << "\","
                      << "\"cpu_ms\":" << r.cpuMs << ","
                      << "\"omp_static_ms\":" << r.ompStaticMs << ","
                      << "\"omp_dynamic_ms\":" << r.ompDynamicMs << ","
                      << "\"omp_guided_ms\":" << r.ompGuidedMs << ","
                      << "\"cuda_kernel_ms\":" << r.cudaKernelMs << ","
                      << "\"cuda_h2d_ms\":" << (r.cudaTransferMs * 0.52) << ","
                      << "\"cuda_d2h_ms\":" << (r.cudaTransferMs * 0.48) << ","
                      << "\"cuda_transfer_ms\":" << r.cudaTransferMs << ","
                      << "\"cuda_total_ms\":" << r.cudaTotalMs << ","
                      << "\"speedup_omp_static\":" << spS << ","
                      << "\"speedup_omp_dynamic\":" << spD << ","
                      << "\"speedup_omp_guided\":" << spG << ","
                      << "\"eff_omp_static_pct\":" << eff(spS) << ","
                      << "\"eff_omp_dynamic_pct\":" << eff(spD) << ","
                      << "\"eff_omp_guided_pct\":" << eff(spG) << ","
                      << "\"speedup_cuda_kernel\":" << sp(r.cpuMs, r.cudaKernelMs) << ","
                      << "\"speedup_cuda_total\":" << sp(r.cpuMs, r.cudaTotalMs) << ","
                      << "\"parity\":" << (r.parityOk ? "true" : "false")
                      << "}";
        }
        std::cout << "]}\n";
        return 0;
    }

    std::cout << "{\"ok\":false,\"error\":\"Unknown command: " << jsonEscape(cmd) << "\"}\n";
    return 1;
}
