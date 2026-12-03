#include "gui.hpp"

#include "annotations.hpp"
#include "benchmark.hpp"
#include "cuda_processor.hpp"
#include "image_loader.hpp"
#include "openmp_processor.hpp"
#include "pdf_report.hpp"
#include "preprocessing.hpp"
#include "reconstruction.hpp"
#include "renderer.hpp"
#include "segmentation.hpp"
#include "session.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#endif

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#ifdef _WIN32
#include <GLFW/glfw3native.h>
#endif
#include <GL/gl.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <mutex>
#include <string>
#include <vector>

namespace skullview {

namespace {

enum class NavTab {
    Dashboard = 0,
    DatasetManager,
    SliceViewer,
    MPR,
    Preprocessing,
    Segmentation,
    Reconstruction3D,
    VolumeRendering,
    Measurements,
    Benchmark,
    ExportCenter,
    SettingsAbout
};

enum class ComputeBackend {
    CUDA = 0,
    OpenMP = 1,
    SequentialCPU = 2
};

enum class MeasureToolMode {
    None = 0,
    Distance = 1,
    Angle = 2,
    Marker = 3
};

struct DatasetRecord {
    std::string label;
    Volume volume;
};

struct BenchmarkHistoryEntry {
    std::string label;
    std::vector<BenchmarkRow> rows;
};

struct AppState {
    NavTab activeTab = NavTab::Dashboard;
    bool showLeftSidebar = true;
    bool showRightPanel = true;
    bool dashboardUseVolumeRender = false;

    CudaDeviceInfo gpuInfo;
    CudaVolumeSession cudaSession;
    bool cudaSessionReady = false;
    double vramUsedMB = 0.0;
    double vramFreeMB = 0.0;
    double vramTotalMB = 0.0;

    // Multi-dataset workspace
    std::vector<DatasetRecord> datasets;
    int activeDatasetIdx = -1;

    Volume rawVolume;
    Volume windowedVolume;
    Volume activeVolume;
    QualityReport quality;
    VolumeStats stats;
    ConnectedComponentStats cclStats;
    std::array<std::uint32_t, 256> histogram{};
    std::vector<std::uint8_t> mask;
    Mesh mesh;
    Mesh rawBeforeMesh;

    // Processing & reconstruction parameters
    PreprocessConfig preprocessCfg;
    SegmentationParams segParams;
    ComputeBackend backend = ComputeBackend::CUDA;
    int ompThreads = 4;
    OmpSchedule ompSchedule = OmpSchedule::Static;
    bool useGpuMarchingCubes = true;
    bool subVoxelInterpolate = true;
    bool autoTaubinSmooth = true;
    bool compareBeforeAfter3D = false;
    bool liveRebuild3D = true;
    int meshVoxelStep = 1;
    int smoothIterations = 2;
    int simplifyGridCells = 72;

    // Window / Level & MPR Crosshair
    float windowCenter = 128.0f;
    float windowWidth = 255.0f;
    bool enableWindowLevel = false;
    int crossX = 48;
    int crossY = 48;
    int crossZ = 48;
    float sliceZoom = 1.0f;
    float slicePanX = 0.0f;
    float slicePanY = 0.0f;
    bool sliceShowOverlay = true;
    bool sliceMaskOnly = false;
    bool sliceCompareOriginal = false;
    bool mprDirty = true;

    // 3D & Volume Renderer
    CameraSettings camera;
    RenderSettings render;
    VolumeRenderSettings vr;
    bool tfDirty = true;
    SkullRenderer renderer;

    // Measurements & Annotations
    AnnotationSet annotations;
    MeasureToolMode measureMode = MeasureToolMode::None;
    std::vector<VoxelPoint> pendingPoints;
    char newLabelBuf[128] = "Cranial Feature";
    char newNoteBuf[256] = "Educational marker";
    float newMarkerColor[3] = {0.28f, 0.85f, 0.92f};
    VoxelPoint hoverVoxel{0, 0, 0};
    bool hasHoverVoxel = false;
    int hoverIntensity = 0;
    float hoverHU = 0.0f;

    // Dataset loader UI buffers
    char folderPathBuf[512] = "data/sample_ct_slices";
    char dicomPathBuf[512] = "";
    char niftiPathBuf[512] = "";
    char rawPathBuf[512] = "";
    int rawW = 96, rawH = 96, rawD = 96;
    int demoResolution = 112;
    int downsampleFactor = 1;
    bool autoResampleIsotropic = false;
    std::vector<std::string> loadWarnings;

    // Export & Session paths
    char stlPathBuf[512] = "exports/skull_mesh.stl";
    char objPathBuf[512] = "exports/skull_mesh.obj";
    char pngPathBuf[512] = "screenshots/skullview_capture.png";
    char csvPathBuf[512] = "benchmarks/benchmark_results.csv";
    char pdfPathBuf[512] = "exports/skullview_report.pdf";
    char sessionPathBuf[512] = "exports/session.svproj";
    char annotPathBuf[512] = "exports/annotations.txt";

    // Timings
    double lastPreprocessMs = 0.0;
    double lastPreprocessKernelMs = 0.0;
    double lastSegCpuMs = 0.0;
    double lastSegOmpMs = 0.0;
    double lastSegCudaKernelMs = 0.0;
    double lastSegCudaTotalMs = 0.0;
    double lastReconKernelMs = 0.0;
    bool lastCpuGpuMatch = false;
    std::string lastBackendUsed = "None";

    // Benchmarks & History
    std::vector<BenchmarkRow> benchRows;
    std::vector<BenchmarkHistoryEntry> benchHistory;
    int benchTrials = 5;

    // Async background job management
    std::atomic<bool> bgBusy{false};
    std::atomic<float> bgProgress{0.0f};
    std::mutex bgMsgMutex;
    std::string bgLabel;
    std::future<std::vector<BenchmarkRow>> bgBenchFuture;

    // Undo / Redo & Activity Log
    std::vector<OperationSnapshot> undoStack;
    std::vector<OperationSnapshot> redoStack;
    ActivityLog log;
    std::string statusText = "Ready.";
    std::string errorText;
};

void refreshVramStats(AppState& st) {
    if (st.gpuInfo.available) {
        queryCudaMemoryUsage(st.vramUsedMB, st.vramFreeMB, st.vramTotalMB);
        st.gpuInfo.usedMemoryMB = st.vramUsedMB;
        st.gpuInfo.freeMemoryMB = st.vramFreeMB;
    }
}

OperationSnapshot captureSnapshot(const AppState& st, const std::string& desc) {
    OperationSnapshot s;
    s.description = desc;
    s.enableGaussian = st.preprocessCfg.enableGaussian;
    s.gaussianPasses = st.preprocessCfg.gaussianPasses;
    s.enableMedian = st.preprocessCfg.enableMedian;
    s.enableNormalize = st.preprocessCfg.enableNormalize;
    s.enableIsolatedNoiseRemoval = st.segParams.removeIsolatedNoise;
    s.enableConnectedComponents = st.segParams.enableConnectedComponents;
    s.minComponentVoxels = st.segParams.minComponentVoxels;
    s.boneThreshold = st.segParams.boneThreshold;
    s.softTissueMin = st.segParams.softTissueMin;
    s.denseBoneMin = st.segParams.denseBoneMin;
    s.useGpuMarchingCubes = st.useGpuMarchingCubes;
    s.smoothIterations = st.smoothIterations;
    s.windowCenter = st.windowCenter;
    s.windowWidth = st.windowWidth;
    return s;
}

void pushUndoSnapshot(AppState& st, const std::string& desc) {
    st.undoStack.push_back(captureSnapshot(st, desc));
    if (st.undoStack.size() > 30) st.undoStack.erase(st.undoStack.begin());
    st.redoStack.clear();
}

void applySnapshotParams(AppState& st, const OperationSnapshot& s) {
    st.preprocessCfg.enableGaussian = s.enableGaussian;
    st.preprocessCfg.gaussianPasses = s.gaussianPasses;
    st.preprocessCfg.enableMedian = s.enableMedian;
    st.preprocessCfg.enableNormalize = s.enableNormalize;
    st.segParams.removeIsolatedNoise = s.enableIsolatedNoiseRemoval;
    st.segParams.enableConnectedComponents = s.enableConnectedComponents;
    st.segParams.minComponentVoxels = s.minComponentVoxels;
    st.segParams.boneThreshold = s.boneThreshold;
    st.segParams.softTissueMin = s.softTissueMin;
    st.segParams.denseBoneMin = s.denseBoneMin;
    st.useGpuMarchingCubes = s.useGpuMarchingCubes;
    st.smoothIterations = s.smoothIterations;
    st.windowCenter = s.windowCenter;
    st.windowWidth = s.windowWidth;
}

void applyMedicalDarkTheme() {
    ImGui::StyleColorsDark();
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 5.0f;
    s.ChildRounding = 5.0f;
    s.FrameRounding = 4.0f;
    s.GrabRounding = 4.0f;
    s.ScrollbarRounding = 5.0f;
    s.TabRounding = 4.0f;
    s.WindowPadding = ImVec2(10.0f, 8.0f);
    s.FramePadding = ImVec2(7.0f, 4.0f);
    s.ItemSpacing = ImVec2(7.0f, 6.0f);
    s.WindowBorderSize = 1.0f;
    s.FrameBorderSize = 0.0f;

    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.059f, 0.075f, 0.106f, 1.00f);
    c[ImGuiCol_ChildBg]          = ImVec4(0.080f, 0.100f, 0.138f, 1.00f);
    c[ImGuiCol_PopupBg]          = ImVec4(0.078f, 0.098f, 0.138f, 0.98f);
    c[ImGuiCol_Border]           = ImVec4(0.175f, 0.225f, 0.305f, 0.72f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.118f, 0.150f, 0.205f, 1.00f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.158f, 0.206f, 0.280f, 1.00f);
    c[ImGuiCol_FrameBgActive]    = ImVec4(0.192f, 0.258f, 0.348f, 1.00f);
    c[ImGuiCol_TitleBg]          = ImVec4(0.050f, 0.066f, 0.095f, 1.00f);
    c[ImGuiCol_TitleBgActive]    = ImVec4(0.070f, 0.095f, 0.135f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.125f, 0.315f, 0.400f, 0.78f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.155f, 0.430f, 0.530f, 0.88f);
    c[ImGuiCol_HeaderActive]     = ImVec4(0.185f, 0.520f, 0.630f, 1.00f);
    c[ImGuiCol_Button]           = ImVec4(0.135f, 0.345f, 0.440f, 0.88f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.170f, 0.465f, 0.580f, 0.96f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.200f, 0.550f, 0.670f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.240f, 0.695f, 0.790f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.345f, 0.810f, 0.895f, 1.00f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.300f, 0.795f, 0.880f, 1.00f);
    c[ImGuiCol_PlotHistogram]    = ImVec4(0.224f, 0.678f, 0.788f, 1.00f);
    c[ImGuiCol_Separator]        = ImVec4(0.175f, 0.225f, 0.305f, 0.80f);
    c[ImGuiCol_TableHeaderBg]    = ImVec4(0.110f, 0.142f, 0.194f, 1.00f);
    c[ImGuiCol_TableRowBgAlt]    = ImVec4(0.094f, 0.118f, 0.160f, 0.55f);
}

void rebuildMeshOnly(AppState& st) {
    if (!st.activeVolume.valid()) return;
    st.lastReconKernelMs = 0.0;
    const float isoVal = static_cast<float>(st.segParams.boneThreshold);
    if (st.useGpuMarchingCubes && st.gpuInfo.available) {
        CudaTimingResult ct{};
        if (reconstructMarchingCubesCUDA(st.activeVolume, st.mask, st.meshVoxelStep, st.mesh, ct,
                                         isoVal, st.subVoxelInterpolate)) {
            st.lastReconKernelMs = ct.kernelMs;
        } else {
            st.errorText = "GPU Marching Cubes fallback: " + ct.error;
            st.mesh = buildSurfaceMesh(st.activeVolume, st.mask, st.meshVoxelStep,
                                       st.subVoxelInterpolate ? isoVal : -1.0f);
        }
    } else {
        st.mesh = buildSurfaceMesh(st.activeVolume, st.mask, st.meshVoxelStep,
                                   st.subVoxelInterpolate ? isoVal : -1.0f);
    }
    if (st.autoTaubinSmooth && st.smoothIterations > 0 && !st.mesh.empty()) {
        smoothMesh(st.mesh, st.smoothIterations, 0.42f, -0.45f);
    }
    st.renderer.uploadMesh(st.mesh);

    // Build raw unrefined baseline mesh on demand for side-by-side Before vs After comparison.
    if (st.compareBeforeAfter3D) {
        auto rawMask = thresholdCPU(st.rawVolume, static_cast<std::uint8_t>(std::clamp(st.segParams.boneThreshold, 0, 255)));
        CudaTimingResult rawCt{};
        if (st.gpuInfo.available &&
            reconstructMarchingCubesCUDA(st.rawVolume, rawMask, st.meshVoxelStep, st.rawBeforeMesh, rawCt, isoVal, false)) {
            // Raw binary midpoint mesh without smoothing or volumetric AO
        } else {
            st.rawBeforeMesh = buildSurfaceMesh(st.rawVolume, rawMask, st.meshVoxelStep, -1.0f);
        }
        for (auto& v : st.rawBeforeMesh.vertices) v.ao = 1.0f;
        st.renderer.uploadRawMesh(st.rawBeforeMesh);
    }
    refreshVramStats(st);
}

void runSegmentationAndMesh(AppState& st, bool rebuildMesh, bool runCrossCheck) {
    if (!st.activeVolume.valid()) return;
    st.errorText.clear();
    st.cclStats = {};

    const std::uint8_t th = static_cast<std::uint8_t>(std::clamp(st.segParams.boneThreshold, 0, 255));
    const std::uint8_t soft = static_cast<std::uint8_t>(std::clamp(st.segParams.softTissueMin, 0, 255));
    const std::uint8_t dense = static_cast<std::uint8_t>(std::clamp(st.segParams.denseBoneMin, 0, 255));

    std::vector<std::uint8_t> cpuRef;
    if (runCrossCheck || st.backend == ComputeBackend::SequentialCPU) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        cpuRef = thresholdCPU(st.activeVolume, th);
        const auto t1 = std::chrono::high_resolution_clock::now();
        st.lastSegCpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    if (runCrossCheck || st.backend == ComputeBackend::OpenMP) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        auto ompMask = thresholdOpenMP(st.activeVolume, th, st.ompThreads, st.ompSchedule);
        const auto t1 = std::chrono::high_resolution_clock::now();
        st.lastSegOmpMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (st.backend == ComputeBackend::OpenMP) {
            if (st.segParams.removeIsolatedNoise) {
                ompMask = removeIsolatedNoiseOpenMP(st.activeVolume, ompMask, st.segParams.minNeighbors,
                                                    st.ompThreads, st.ompSchedule);
            }
            if (st.segParams.enableConnectedComponents) {
                ompMask = filterConnectedComponentsOpenMP(st.activeVolume, ompMask, st.segParams.minComponentVoxels,
                                                          st.ompThreads, &st.cclStats);
            }
            st.mask = std::move(ompMask);
            st.stats = computeStatsOpenMP(st.activeVolume, th, soft, dense, st.ompThreads);
            st.histogram = computeHistogramOpenMP(st.activeVolume, st.ompThreads);
            st.lastBackendUsed = "OpenMP CPU (" + std::to_string(st.ompThreads) + "T)";
        }
    }

    if (st.backend == ComputeBackend::CUDA && st.gpuInfo.available && st.cudaSessionReady) {
        CudaTimingResult ct{};
        if (st.cudaSession.runSegmentAndStats(th, soft, dense,
                                              st.segParams.removeIsolatedNoise, st.segParams.minNeighbors,
                                              st.segParams.enableConnectedComponents, st.segParams.minComponentVoxels,
                                              st.mask, st.stats, st.histogram, &st.cclStats, ct)) {
            st.lastSegCudaKernelMs = ct.kernelMs;
            st.lastSegCudaTotalMs = ct.totalMs;
            st.lastBackendUsed = "CUDA GPU (" + st.gpuInfo.name + ")";
        } else {
            st.errorText = "CUDA segmentation fallback: " + ct.error;
            st.mask = thresholdOpenMP(st.activeVolume, th, st.ompThreads, st.ompSchedule);
            st.stats = computeStatsOpenMP(st.activeVolume, th, soft, dense, st.ompThreads);
            st.histogram = computeHistogramOpenMP(st.activeVolume, st.ompThreads);
            st.lastBackendUsed = "OpenMP Fallback";
        }
    } else if (st.backend == ComputeBackend::SequentialCPU) {
        auto m = cpuRef;
        if (st.segParams.removeIsolatedNoise) {
            m = removeIsolatedNoiseCPU(st.activeVolume, m, st.segParams.minNeighbors);
        }
        if (st.segParams.enableConnectedComponents) {
            m = filterConnectedComponentsCPU(st.activeVolume, m, st.segParams.minComponentVoxels, &st.cclStats);
        }
        st.mask = std::move(m);
        st.stats = computeStatsCPU(st.activeVolume, th, soft, dense);
        st.histogram = computeHistogramCPU(st.activeVolume);
        st.lastBackendUsed = "Sequential CPU";
    } else if (st.backend == ComputeBackend::CUDA && !st.gpuInfo.available) {
        st.mask = thresholdOpenMP(st.activeVolume, th, st.ompThreads, st.ompSchedule);
        st.stats = computeStatsOpenMP(st.activeVolume, th, soft, dense, st.ompThreads);
        st.histogram = computeHistogramOpenMP(st.activeVolume, st.ompThreads);
        st.lastBackendUsed = "OpenMP Fallback (No CUDA)";
    }

    if (runCrossCheck && !cpuRef.empty()) {
        if (!st.segParams.removeIsolatedNoise && !st.segParams.enableConnectedComponents) {
            st.lastCpuGpuMatch = (st.mask == cpuRef);
        } else {
            auto expected = cpuRef;
            if (st.segParams.removeIsolatedNoise) {
                expected = removeIsolatedNoiseCPU(st.activeVolume, expected, st.segParams.minNeighbors);
            }
            if (st.segParams.enableConnectedComponents) {
                expected = filterConnectedComponentsCPU(st.activeVolume, expected, st.segParams.minComponentVoxels);
            }
            st.lastCpuGpuMatch = (st.mask == expected);
        }
    }

    st.mprDirty = true;

    if (rebuildMesh) {
        rebuildMeshOnly(st);
    }

    char status[256];
    std::snprintf(status, sizeof(status),
                  "Th %d | %s | Bone: %.2f%% | %s: %zu tris (%.1f ms)",
                  st.segParams.boneThreshold, st.lastBackendUsed.c_str(),
                  st.stats.aboveThresholdPercent, st.mesh.methodName.c_str(),
                  st.mesh.triangleCount(), st.mesh.buildTimeMs);
    st.statusText = status;
}

void runPreprocessingPipeline(AppState& st) {
    if (!st.rawVolume.valid()) return;
    st.errorText.clear();

    // Step 1: Window / Level mapping into windowedVolume.
    st.windowedVolume = st.rawVolume;
    if (st.enableWindowLevel) {
        applyWindowLevel(st.rawVolume, st.windowedVolume.voxels, st.windowCenter, st.windowWidth);
    }
    st.activeVolume = st.windowedVolume;

    if (st.gpuInfo.available) {
        std::string err;
        st.cudaSessionReady = st.cudaSession.uploadVolume(st.windowedVolume, err);
        if (!st.cudaSessionReady) st.errorText = err;
    }

    const bool needWork = (st.preprocessCfg.enableGaussian && st.preprocessCfg.gaussianSigma > 0.05f) ||
                          st.preprocessCfg.enableBilateral ||
                          st.preprocessCfg.enableMedian || st.preprocessCfg.enableNormalize;

    if (st.backend == ComputeBackend::CUDA && st.gpuInfo.available && st.cudaSessionReady) {
        CudaTimingResult ct{};
        if (st.cudaSession.runPreprocess(st.preprocessCfg.enableGaussian,
                                         st.preprocessCfg.gaussianSigma,
                                         st.preprocessCfg.enableBilateral,
                                         st.preprocessCfg.bilateralRangeSigma,
                                         st.preprocessCfg.enableMedian,
                                         st.preprocessCfg.enableNormalize,
                                         st.activeVolume, ct)) {
            st.lastPreprocessKernelMs = ct.kernelMs;
            st.lastPreprocessMs = ct.totalMs;
        } else {
            st.errorText = "CUDA preprocessing error: " + ct.error;
        }
    } else if (needWork) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (st.preprocessCfg.enableMedian) {
            st.activeVolume = (st.backend == ComputeBackend::OpenMP)
                ? medianFilterOpenMP(st.activeVolume, st.ompThreads, st.ompSchedule)
                : medianFilterCPU(st.activeVolume);
        }
        if (st.preprocessCfg.enableBilateral) {
            st.activeVolume = (st.backend == ComputeBackend::OpenMP)
                ? bilateralFilter3DOpenMP(st.activeVolume, 1.0f, st.preprocessCfg.bilateralRangeSigma, st.ompThreads, st.ompSchedule)
                : bilateralFilter3DCPU(st.activeVolume, 1.0f, st.preprocessCfg.bilateralRangeSigma);
        }
        if (st.preprocessCfg.enableGaussian && st.preprocessCfg.gaussianSigma > 0.05f) {
            st.activeVolume = (st.backend == ComputeBackend::OpenMP)
                ? gaussianFilter3DOpenMP(st.activeVolume, st.preprocessCfg.gaussianSigma, st.ompThreads, st.ompSchedule)
                : gaussianFilter3DCPU(st.activeVolume, st.preprocessCfg.gaussianSigma);
        }
        if (st.preprocessCfg.enableNormalize) {
            st.activeVolume = (st.backend == ComputeBackend::OpenMP)
                ? normalizeIntensityOpenMP(st.activeVolume, st.ompThreads, st.ompSchedule)
                : normalizeIntensityCPU(st.activeVolume);
        }
        const auto t1 = std::chrono::high_resolution_clock::now();
        st.lastPreprocessMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st.lastPreprocessKernelMs = 0.0;
        if (st.gpuInfo.available && st.cudaSessionReady) {
            std::string upErr;
            st.cudaSession.uploadVolume(st.activeVolume, upErr);
        }
    } else {
        st.lastPreprocessMs = 0.0;
        st.lastPreprocessKernelMs = 0.0;
    }

    st.quality = validateVolumeQuality(st.activeVolume);
    st.renderer.uploadVolume3D(st.activeVolume);
    st.renderer.updateRawAxialTexture(st.rawVolume, st.crossZ);
    runSegmentationAndMesh(st, true, true);
    refreshVramStats(st);
}

void activateDatasetByIndex(AppState& st, int idx) {
    if (idx < 0 || idx >= static_cast<int>(st.datasets.size())) return;
    st.activeDatasetIdx = idx;
    st.rawVolume = st.datasets[static_cast<std::size_t>(idx)].volume;
    st.crossX = st.rawVolume.width / 2;
    st.crossY = st.rawVolume.height / 2;
    st.crossZ = st.rawVolume.depth / 2;
    st.windowCenter = st.rawVolume.hasCalibratedHU ? st.rawVolume.defaultWindowCenter : 128.0f;
    st.windowWidth = st.rawVolume.hasCalibratedHU ? st.rawVolume.defaultWindowWidth : 255.0f;
    st.enableWindowLevel = false;
    st.meshVoxelStep = (st.rawVolume.voxelCount() > 16000000ull) ? 2 : 1;
    st.camera.reset();
    st.log.add(LogLevel::Info, "Activated dataset: " + st.datasets[static_cast<std::size_t>(idx)].label +
               " (" + std::to_string(st.rawVolume.width) + "x" + std::to_string(st.rawVolume.height) +
               "x" + std::to_string(st.rawVolume.depth) + ")");
    runPreprocessingPipeline(st);
}

void addAndActivateDataset(AppState& st, Volume&& vol, const std::string& customLabel = "") {
    if (st.autoResampleIsotropic && vol.isAnisotropic()) {
        vol = resampleIsotropicTrilinear(vol, 0.0f);
    }
    if (st.downsampleFactor > 1) {
        vol = downsampleVolume(vol, st.downsampleFactor);
    }
    std::string lbl = customLabel.empty()
        ? (vol.sourceType + " [" + std::to_string(vol.width) + "x" + std::to_string(vol.height) + "x" + std::to_string(vol.depth) + "]")
        : customLabel;
    st.datasets.push_back({lbl, std::move(vol)});
    // Keep at most 5 loaded datasets in workspace to respect 8 GB RAM budget.
    if (st.datasets.size() > 5) {
        st.datasets.erase(st.datasets.begin());
    }
    activateDatasetByIndex(st, static_cast<int>(st.datasets.size()) - 1);
}

void triggerUndo(AppState& st) {
    if (st.undoStack.empty()) return;
    st.redoStack.push_back(captureSnapshot(st, "Redo state"));
    OperationSnapshot prev = st.undoStack.back();
    st.undoStack.pop_back();
    applySnapshotParams(st, prev);
    st.log.add(LogLevel::Info, "Undo: " + prev.description);
    runPreprocessingPipeline(st);
}

void triggerRedo(AppState& st) {
    if (st.redoStack.empty()) return;
    st.undoStack.push_back(captureSnapshot(st, "Undo state"));
    OperationSnapshot next = st.redoStack.back();
    st.redoStack.pop_back();
    applySnapshotParams(st, next);
    st.log.add(LogLevel::Info, "Redo: " + next.description);
    runPreprocessingPipeline(st);
}

void drawBarComparisonChart(const char* title,
                            const char* const* labels,
                            const float* values,
                            const ImU32* colors,
                            int count,
                            const char* unit,
                            float height) {
    ImGui::TextUnformatted(title);
    ImVec2 avail = ImGui::GetContentRegionAvail();
    const float chartW = std::max(220.0f, avail.x);
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 p1(p0.x + chartW, p0.y + height);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(16, 22, 32, 255), 5.0f);
    dl->AddRect(p0, p1, IM_COL32(46, 60, 82, 220), 5.0f);

    float maxVal = 0.001f;
    for (int i = 0; i < count; ++i) maxVal = std::max(maxVal, values[i]);

    const float padL = 165.0f;
    const float padR = 92.0f;
    const float barAreaW = std::max(40.0f, chartW - padL - padR);
    const float rowH = (height - 14.0f) / static_cast<float>(std::max(1, count));

    for (int i = 0; i < count; ++i) {
        const float yTop = p0.y + 7.0f + i * rowH + 2.0f;
        const float yBot = p0.y + 7.0f + (i + 1) * rowH - 4.0f;
        const float frac = std::clamp(values[i] / maxVal, 0.0f, 1.0f);
        const float barW = std::max(2.0f, frac * barAreaW);

        dl->AddText(ImVec2(p0.x + 10.0f, yTop + 1.0f), IM_COL32(215, 226, 240, 255), labels[i]);
        dl->AddRectFilled(ImVec2(p0.x + padL, yTop), ImVec2(p0.x + padL + barW, yBot), colors[i], 3.0f);

        char valTxt[48];
        std::snprintf(valTxt, sizeof(valTxt), "%.3f %s", values[i], unit);
        dl->AddText(ImVec2(p0.x + padL + barW + 8.0f, yTop + 1.0f), IM_COL32(230, 238, 248, 255), valTxt);
    }
    ImGui::Dummy(ImVec2(chartW, height));
}

void handle3DCameraMouse(AppState& st) {
    if (!ImGui::IsItemHovered()) return;
    ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        st.camera.yawDeg += io.MouseDelta.x * 0.45f;
        st.camera.pitchDeg = std::clamp(st.camera.pitchDeg + io.MouseDelta.y * 0.45f, -89.0f, 89.0f);
    }
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
        st.camera.panX += io.MouseDelta.x * 0.004f * st.camera.distance;
        st.camera.panY -= io.MouseDelta.y * 0.004f * st.camera.distance;
    }
    if (std::fabs(io.MouseWheel) > 0.001f) {
        st.camera.distance = std::clamp(st.camera.distance - io.MouseWheel * 0.22f, 1.05f, 10.0f);
    }
}

void syncHuThresholdToWorking8Bit(AppState& st) {
    if (!st.rawVolume.hasCalibratedHU) return;
    const float wc = st.enableWindowLevel ? st.windowCenter : st.rawVolume.defaultWindowCenter;
    const float ww = std::max(1.0f, st.enableWindowLevel ? st.windowWidth : st.rawVolume.defaultWindowWidth);
    const float lo = wc - ww * 0.5f;
    const float mapped = (st.segParams.boneThresholdHU - lo) * (255.0f / ww);
    st.segParams.boneThreshold = std::clamp(static_cast<int>(std::lround(mapped)), 0, 255);
}

void drawCameraViewButtons(CameraSettings& cam) {
    const float w = std::max(44.0f, (ImGui::GetContentRegionAvail().x - 14.0f) / 3.0f);
    if (ImGui::Button("Front", ImVec2(w, 0))) cam.setFront();
    ImGui::SameLine();
    if (ImGui::Button("Left", ImVec2(w, 0))) cam.setLeft();
    ImGui::SameLine();
    if (ImGui::Button("Right", ImVec2(w, 0))) cam.setRight();
    if (ImGui::Button("Rear", ImVec2(w, 0))) cam.setRear();
    ImGui::SameLine();
    if (ImGui::Button("Top", ImVec2(w, 0))) cam.setTop();
    ImGui::SameLine();
    if (ImGui::Button("3/4 View", ImVec2(w, 0))) cam.reset();
}

void renderInteractive3DSurface(AppState& st, const char* label, ImVec2 avail) {
    const int vpW = std::max(128, static_cast<int>(avail.x));
    const int vpH = std::max(128, static_cast<int>(avail.y));
    const unsigned int texId = st.renderer.render3D(vpW, vpH, st.camera, st.render);

    ImGui::Image(static_cast<ImTextureID>(static_cast<std::uintptr_t>(texId)),
                 ImVec2(static_cast<float>(vpW), static_cast<float>(vpH)),
                 ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    handle3DCameraMouse(st);

    ImVec2 pMin = ImGui::GetItemRectMin();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    char info[192];
    std::snprintf(info, sizeof(info), "%s | %s | %zu tris | %zu verts",
                  label, st.mesh.methodName.c_str(), st.mesh.triangleCount(), st.mesh.vertexCount());
    const float boxW = std::min(static_cast<float>(vpW) - 16.0f, 640.0f);
    dl->AddRectFilled(ImVec2(pMin.x + 8, pMin.y + 8), ImVec2(pMin.x + 8 + boxW, pMin.y + 30), IM_COL32(10, 14, 22, 195), 4.0f);
    dl->AddText(ImVec2(pMin.x + 14, pMin.y + 12), IM_COL32(215, 234, 248, 255), info);
    if (st.mesh.empty()) {
        dl->AddText(ImVec2(pMin.x + 16, pMin.y + 42), IM_COL32(255, 195, 110, 255),
                    "Empty surface mesh - lower bone threshold or disable strict CCL filtering.");
    }
}

void renderRaw3DSurface(AppState& st, const char* label, ImVec2 avail) {
    const int vpW = std::max(128, static_cast<int>(avail.x));
    const int vpH = std::max(128, static_cast<int>(avail.y));
    RenderSettings rawSettings = st.render;
    rawSettings.aoStrength = 0.0f;
    const unsigned int texId = st.renderer.renderRaw3D(vpW, vpH, st.camera, rawSettings);

    ImGui::Image(static_cast<ImTextureID>(static_cast<std::uintptr_t>(texId)),
                 ImVec2(static_cast<float>(vpW), static_cast<float>(vpH)),
                 ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    handle3DCameraMouse(st);

    ImVec2 pMin = ImGui::GetItemRectMin();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    char info[192];
    std::snprintf(info, sizeof(info), "%s | %zu tris", label, st.rawBeforeMesh.triangleCount());
    const float boxW = std::min(static_cast<float>(vpW) - 16.0f, 520.0f);
    dl->AddRectFilled(ImVec2(pMin.x + 8, pMin.y + 8), ImVec2(pMin.x + 8 + boxW, pMin.y + 30), IM_COL32(36, 18, 18, 200), 4.0f);
    dl->AddText(ImVec2(pMin.x + 14, pMin.y + 12), IM_COL32(255, 210, 175, 255), info);
}

void renderInteractiveVolumeRayCast(AppState& st, ImVec2 avail) {
    if (st.tfDirty) {
        st.renderer.updateTransferFunction(st.vr);
        st.tfDirty = false;
    }
    const int vpW = std::max(128, static_cast<int>(avail.x));
    const int vpH = std::max(128, static_cast<int>(avail.y));
    const unsigned int texId = st.renderer.renderVolumeRayCast(vpW, vpH, st.activeVolume, st.camera, st.vr);

    ImGui::Image(static_cast<ImTextureID>(static_cast<std::uintptr_t>(texId)),
                 ImVec2(static_cast<float>(vpW), static_cast<float>(vpH)),
                 ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    handle3DCameraMouse(st);

    ImVec2 pMin = ImGui::GetItemRectMin();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    char info[192];
    std::snprintf(info, sizeof(info), "GLSL 3D Ray-Cast Volume | Step %.4f | Frame %.2f ms (%.0f FPS) | Drag: Rotate | Wheel: Zoom",
                  st.vr.stepSize, st.vr.lastRenderMs,
                  st.vr.lastRenderMs > 0.01 ? std::min(999.0, 1000.0 / st.vr.lastRenderMs) : 60.0);
    dl->AddRectFilled(ImVec2(pMin.x + 8, pMin.y + 8), ImVec2(pMin.x + 660, pMin.y + 30), IM_COL32(10, 14, 22, 190), 4.0f);
    dl->AddText(ImVec2(pMin.x + 14, pMin.y + 12), IM_COL32(180, 238, 248, 255), info);
}

void ensureMprUpdated(AppState& st) {
    if (!st.mprDirty || !st.activeVolume.valid()) return;
    st.renderer.updateMprTextures(st.activeVolume, st.mask, st.crossX, st.crossY, st.crossZ,
                                  st.sliceShowOverlay, st.sliceMaskOnly);
    st.renderer.updateRawAxialTexture(st.rawVolume, st.crossZ);
    st.mprDirty = false;
}

// Draws a 2D slice plane with physical aspect ratio, optional crosshair, interactive click/scroll,
// and optional measurement/annotation vector overlays on the Axial plane.
void drawSlicePlaneWidget(AppState& st,
                          const char* childId,
                          const SliceTextureSlot& slot,
                          float aspectW, float aspectH,
                          ImVec2 avail,
                          int planeType, // 0=Axial(XY), 1=Coronal(XZ), 2=Sagittal(YZ), 3=RawAxial
                          bool drawCrosshair,
                          bool allowZoomPan,
                          bool allowMeasureClick) {
    const ImVec2 reg = ImGui::GetContentRegionAvail();
    const float boxW = (avail.x > 1.0f) ? avail.x : reg.x;
    const float boxH = (avail.y > 1.0f) ? avail.y : reg.y;

    const float dispW = std::max(1.0f, static_cast<float>(slot.width) * aspectW);
    const float dispH = std::max(1.0f, static_cast<float>(slot.height) * aspectH);
    const float fit = std::min((boxW - 18.0f) / dispW, (boxH - 18.0f) / dispH);
    const float zoom = allowZoomPan ? st.sliceZoom : 1.0f;
    const ImVec2 imgSize(std::max(16.0f, dispW * fit * zoom), std::max(16.0f, dispH * fit * zoom));

    ImGui::BeginChild(childId, ImVec2(boxW, boxH), true, ImGuiWindowFlags_HorizontalScrollbar);
    const ImVec2 inner = ImGui::GetContentRegionAvail();
    const float offX = (imgSize.x < inner.x) ? (inner.x - imgSize.x) * 0.5f : 0.0f;
    const float offY = (imgSize.y < inner.y) ? (inner.y - imgSize.y) * 0.5f : 0.0f;
    ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + offX + (allowZoomPan ? st.slicePanX : 0.0f),
                               ImGui::GetCursorPosY() + offY + (allowZoomPan ? st.slicePanY : 0.0f)));

    ImGui::Image(static_cast<ImTextureID>(static_cast<std::uintptr_t>(slot.texId)), imgSize);

    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    if (drawCrosshair && st.activeVolume.valid()) {
        float nx = 0.5f, ny = 0.5f;
        if (planeType == 0 || planeType == 3) {
            nx = static_cast<float>(st.crossX) / std::max(1, st.activeVolume.width - 1);
            ny = static_cast<float>(st.crossY) / std::max(1, st.activeVolume.height - 1);
        } else if (planeType == 1) {
            nx = static_cast<float>(st.crossX) / std::max(1, st.activeVolume.width - 1);
            ny = 1.0f - static_cast<float>(st.crossZ) / std::max(1, st.activeVolume.depth - 1);
        } else {
            nx = static_cast<float>(st.crossY) / std::max(1, st.activeVolume.height - 1);
            ny = 1.0f - static_cast<float>(st.crossZ) / std::max(1, st.activeVolume.depth - 1);
        }
        const float cx = p0.x + nx * (p1.x - p0.x);
        const float cy = p0.y + ny * (p1.y - p0.y);
        dl->AddLine(ImVec2(cx, p0.y), ImVec2(cx, p1.y), IM_COL32(64, 224, 240, 175), 1.0f);
        dl->AddLine(ImVec2(p0.x, cy), ImVec2(p1.x, cy), IM_COL32(64, 224, 240, 175), 1.0f);
    }

    // Draw measurements & markers on Axial slice.
    if (planeType == 0 && st.activeVolume.valid()) {
        auto toScreen = [&](const VoxelPoint& vp) -> ImVec2 {
            const float u = vp.x / std::max(1, st.activeVolume.width - 1);
            const float v = vp.y / std::max(1, st.activeVolume.height - 1);
            return ImVec2(p0.x + u * (p1.x - p0.x), p0.y + v * (p1.y - p0.y));
        };
        const char* unit = st.activeVolume.hasPhysicalSpacing ? "mm" : "vx";
        for (const auto& d : st.annotations.distances) {
            if (std::fabs(d.a.z - st.crossZ) > 3.5f && std::fabs(d.b.z - st.crossZ) > 3.5f) continue;
            const ImVec2 sa = toScreen(d.a), sb = toScreen(d.b);
            dl->AddLine(sa, sb, IM_COL32(75, 240, 175, 235), 2.0f);
            dl->AddCircleFilled(sa, 3.5f, IM_COL32(75, 240, 175, 255));
            dl->AddCircleFilled(sb, 3.5f, IM_COL32(75, 240, 175, 255));
            char txt[64];
            std::snprintf(txt, sizeof(txt), "%s: %.1f %s", d.label.c_str(), computeDistanceMM(d, st.activeVolume), unit);
            dl->AddText(ImVec2(0.5f * (sa.x + sb.x) + 4, 0.5f * (sa.y + sb.y) - 12), IM_COL32(120, 255, 195, 255), txt);
        }
        for (const auto& a : st.annotations.angles) {
            if (std::fabs(a.vertex.z - st.crossZ) > 3.5f) continue;
            const ImVec2 sa = toScreen(a.a), sv = toScreen(a.vertex), sc = toScreen(a.c);
            dl->AddLine(sv, sa, IM_COL32(255, 200, 75, 235), 2.0f);
            dl->AddLine(sv, sc, IM_COL32(255, 200, 75, 235), 2.0f);
            dl->AddCircleFilled(sv, 4.0f, IM_COL32(255, 200, 75, 255));
            char txt[64];
            std::snprintf(txt, sizeof(txt), "%s: %.1f deg", a.label.c_str(), computeAngleDegrees(a, st.activeVolume));
            dl->AddText(ImVec2(sv.x + 6, sv.y - 14), IM_COL32(255, 220, 110, 255), txt);
        }
        for (const auto& m : st.annotations.markers) {
            if (std::fabs(m.pos.z - st.crossZ) > 3.5f) continue;
            const ImVec2 sm = toScreen(m.pos);
            const ImU32 col = IM_COL32(static_cast<int>(m.color[0] * 255),
                                       static_cast<int>(m.color[1] * 255),
                                       static_cast<int>(m.color[2] * 255), 255);
            dl->AddCircleFilled(sm, 4.5f, col);
            dl->AddText(ImVec2(sm.x + 7, sm.y - 7), col, m.label.c_str());
        }
        for (const auto& pp : st.pendingPoints) {
            dl->AddCircleFilled(toScreen(pp), 4.5f, IM_COL32(255, 95, 95, 255));
        }
    }

    // Hover readout, wheel slice scrolling, crosshair clicking & measurement picking.
    if (ImGui::IsItemHovered() && st.activeVolume.valid()) {
        ImGuiIO& io = ImGui::GetIO();
        const float u = std::clamp((io.MousePos.x - p0.x) / std::max(1.0f, p1.x - p0.x), 0.0f, 1.0f);
        const float v = std::clamp((io.MousePos.y - p0.y) / std::max(1.0f, p1.y - p0.y), 0.0f, 1.0f);

        int vx = st.crossX, vy = st.crossY, vz = st.crossZ;
        if (planeType == 0 || planeType == 3) {
            vx = static_cast<int>(std::lround(u * (st.activeVolume.width - 1)));
            vy = static_cast<int>(std::lround(v * (st.activeVolume.height - 1)));
        } else if (planeType == 1) {
            vx = static_cast<int>(std::lround(u * (st.activeVolume.width - 1)));
            vz = static_cast<int>(std::lround((1.0f - v) * (st.activeVolume.depth - 1)));
        } else {
            vy = static_cast<int>(std::lround(u * (st.activeVolume.height - 1)));
            vz = static_cast<int>(std::lround((1.0f - v) * (st.activeVolume.depth - 1)));
        }

        const std::size_t idx = (static_cast<std::size_t>(vz) * st.activeVolume.height + vy) * st.activeVolume.width + vx;
        st.hoverVoxel = {static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
        st.hasHoverVoxel = true;
        st.hoverIntensity = st.activeVolume.voxels[idx];
        st.hoverHU = (st.rawVolume.hasCalibratedHU && idx < st.rawVolume.huValues.size()) ? st.rawVolume.huValues[idx] : 0.0f;

        if (std::fabs(io.MouseWheel) > 0.001f) {
            const int delta = (io.MouseWheel > 0.0f) ? 1 : -1;
            if (planeType == 0 || planeType == 3) st.crossZ = std::clamp(st.crossZ + delta, 0, st.activeVolume.depth - 1);
            else if (planeType == 1) st.crossY = std::clamp(st.crossY + delta, 0, st.activeVolume.height - 1);
            else st.crossX = std::clamp(st.crossX + delta, 0, st.activeVolume.width - 1);
            st.mprDirty = true;
        }

        if (allowZoomPan && ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
            st.slicePanX += io.MouseDelta.x;
            st.slicePanY += io.MouseDelta.y;
        }

        if (allowMeasureClick && st.measureMode != MeasureToolMode::None && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            VoxelPoint pt{static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
            if (st.measureMode == MeasureToolMode::Distance) {
                st.pendingPoints.push_back(pt);
                if (st.pendingPoints.size() >= 2) {
                    DistanceMeasurement dm{st.newLabelBuf, st.pendingPoints[0], st.pendingPoints[1]};
                    st.annotations.distances.push_back(dm);
                    st.pendingPoints.clear();
                    st.log.add(LogLevel::Info, "Added distance measurement: " + dm.label);
                }
            } else if (st.measureMode == MeasureToolMode::Angle) {
                st.pendingPoints.push_back(pt);
                if (st.pendingPoints.size() >= 3) {
                    AngleMeasurement am{st.newLabelBuf, st.pendingPoints[0], st.pendingPoints[1], st.pendingPoints[2]};
                    st.annotations.angles.push_back(am);
                    st.pendingPoints.clear();
                    st.log.add(LogLevel::Info, "Added angle measurement: " + am.label);
                }
            } else if (st.measureMode == MeasureToolMode::Marker) {
                RegionMarker rm{};
                rm.label = st.newLabelBuf;
                rm.note = st.newNoteBuf;
                rm.pos = pt;
                rm.color[0] = st.newMarkerColor[0];
                rm.color[1] = st.newMarkerColor[1];
                rm.color[2] = st.newMarkerColor[2];
                st.annotations.markers.push_back(rm);
                st.log.add(LogLevel::Info, "Placed anatomical marker: " + rm.label);
            }
        } else if (drawCrosshair && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            st.crossX = vx;
            st.crossY = vy;
            st.crossZ = vz;
            st.mprDirty = true;
        }
    }

    ImGui::EndChild();
}

void drawTopToolbar(AppState& st, GLFWwindow* window) {
    ImGui::BeginChild("TopToolbar", ImVec2(0.0f, 38.0f), true, ImGuiWindowFlags_NoScrollbar);
    if (ImGui::Button(st.showLeftSidebar ? "Hide Nav" : "Show Nav")) st.showLeftSidebar = !st.showLeftSidebar;
    ImGui::SameLine();
    ImGui::TextColored(ImVec4(0.32f, 0.85f, 0.94f, 1.0f), "SKULLVIEW 3D PRO");
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();

    // Multi-dataset quick switcher
    ImGui::SetNextItemWidth(250.0f);
    const char* curLabel = (st.activeDatasetIdx >= 0 && st.activeDatasetIdx < static_cast<int>(st.datasets.size()))
        ? st.datasets[static_cast<std::size_t>(st.activeDatasetIdx)].label.c_str()
        : "No Dataset";
    if (ImGui::BeginCombo("##DatasetSelect", curLabel)) {
        for (int i = 0; i < static_cast<int>(st.datasets.size()); ++i) {
            const bool sel = (i == st.activeDatasetIdx);
            if (ImGui::Selectable(st.datasets[static_cast<std::size_t>(i)].label.c_str(), sel)) {
                activateDatasetByIndex(st, i);
            }
        }
        ImGui::EndCombo();
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(st.undoStack.empty());
    if (ImGui::Button("Undo")) triggerUndo(st);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(st.redoStack.empty());
    if (ImGui::Button("Redo")) triggerRedo(st);
    ImGui::EndDisabled();

    ImGui::SameLine();
    if (ImGui::Button("Reset View")) st.camera.reset();
    ImGui::SameLine();
    if (ImGui::Button("Screenshot")) {
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        std::string err;
        if (SkullRenderer::saveFramebufferImage(fbW, fbH, st.pngPathBuf, err)) {
            st.statusText = std::string("Saved screenshot: ") + st.pngPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else {
            st.errorText = err;
        }
    }

    ImGui::SameLine();
    if (st.gpuInfo.available) {
        ImGui::TextColored(ImVec4(0.38f, 0.90f, 0.60f, 1.0f), "RTX VRAM: %.0f/%.0f MB",
                           st.vramUsedMB, st.vramTotalMB);
    } else {
        ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.35f, 1.0f), "CPU Mode");
    }

    ImGui::SameLine();
    if (st.activeVolume.hasCalibratedHU) {
        ImGui::TextColored(ImVec4(0.42f, 0.88f, 0.96f, 1.0f), "[HU Calibrated]");
    } else {
        ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "[8-bit Uncalibrated]");
    }

    ImGui::SameLine(ImGui::GetWindowWidth() - 95.0f);
    if (ImGui::Button(st.showRightPanel ? "Hide Props" : "Show Props")) st.showRightPanel = !st.showRightPanel;
    ImGui::EndChild();
}

void drawLeftSidebar(AppState& st) {
    ImGui::BeginChild("LeftNav", ImVec2(215.0f, -34.0f), true);

    struct NavItem { NavTab tab; const char* label; };
    static constexpr NavItem kNav[12] = {
        {NavTab::Dashboard,        "1. Dashboard"},
        {NavTab::DatasetManager,   "2. Dataset Manager"},
        {NavTab::SliceViewer,      "3. CT Slice Viewer"},
        {NavTab::MPR,              "4. Multi-Planar (MPR)"},
        {NavTab::Preprocessing,    "5. Image Preprocessing"},
        {NavTab::Segmentation,     "6. Bone Segmentation"},
        {NavTab::Reconstruction3D, "7. 3D Reconstruction"},
        {NavTab::VolumeRendering,  "8. Volume Rendering"},
        {NavTab::Measurements,     "9. Measurement Tools"},
        {NavTab::Benchmark,        "10. GPU Benchmarking"},
        {NavTab::ExportCenter,     "11. Export Center"},
        {NavTab::SettingsAbout,    "12. Settings & About"},
    };

    for (const auto& item : kNav) {
        const bool sel = (st.activeTab == item.tab);
        ImGui::PushStyleColor(ImGuiCol_Button, sel ? ImVec4(0.16f, 0.48f, 0.60f, 1.0f)
                                                   : ImVec4(0.10f, 0.13f, 0.18f, 0.85f));
        if (ImGui::Button(item.label, ImVec2(-1.0f, 30.0f))) st.activeTab = item.tab;
        ImGui::PopStyleColor();
    }

    ImGui::Separator();
    ImGui::Text("Hardware & Volume");
    if (st.gpuInfo.available) {
        ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.55f, 1.0f), "CUDA CC %d.%d (%d SMs)",
                           st.gpuInfo.computeMajor, st.gpuInfo.computeMinor, st.gpuInfo.multiProcessorCount);
        ImGui::TextWrapped("%s", st.gpuInfo.name.c_str());
    } else {
        ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "CUDA Unavailable");
    }
    ImGui::Text("OpenMP: %d/%d threads", st.ompThreads, getOpenMPMaxThreads());
    if (st.activeVolume.valid()) {
        ImGui::Text("Grid: %dx%dx%d", st.activeVolume.width, st.activeVolume.height, st.activeVolume.depth);
        ImGui::Text("RAM: %.2f MB", st.activeVolume.memoryMB());
        ImGui::Text("Tris: %zu", st.mesh.triangleCount());
    }
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "Educational Prototype");
    ImGui::TextWrapped("Not clinically validated. Do not use for medical diagnosis.");
    ImGui::EndChild();
}

void drawRightPropertiesPanel(AppState& st) {
    ImGui::BeginChild("RightProps", ImVec2(250.0f, -34.0f), true);
    ImGui::TextColored(ImVec4(0.32f, 0.85f, 0.94f, 1.0f), "PROPERTIES & RENDERING");
    ImGui::Separator();

    // Quick segmentation threshold
    ImGui::Text("Bone Segmentation");
    bool thChanged = false;
    if (st.rawVolume.hasCalibratedHU) {
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::SliderFloat("##QuickHU", &st.segParams.boneThresholdHU, -200.0f, 1800.0f, "Bone: %.0f HU")) {
            syncHuThresholdToWorking8Bit(st);
            thChanged = true;
        }
    }
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::SliderInt("##QuickTh", &st.segParams.boneThreshold, 0, 255, "Threshold: %d")) thChanged = true;
    if (ImGui::Button("-5", ImVec2(48, 0))) { st.segParams.boneThreshold = std::max(0, st.segParams.boneThreshold - 5); thChanged = true; }
    ImGui::SameLine();
    if (ImGui::Button("+5", ImVec2(48, 0))) { st.segParams.boneThreshold = std::min(255, st.segParams.boneThreshold + 5); thChanged = true; }
    ImGui::SameLine();
    if (ImGui::Checkbox("Overlay", &st.sliceShowOverlay)) st.mprDirty = true;
    if (thChanged) {
        pushUndoSnapshot(st, "Adjust threshold");
        runSegmentationAndMesh(st, st.liveRebuild3D, true);
    }

    ImGui::Separator();
    ImGui::Text("Anatomical Camera Views");
    drawCameraViewButtons(st.camera);

    ImGui::Separator();
    ImGui::Text("3D PBR Surface Shading");
    int m = static_cast<int>(st.render.mode);
    const char* modeNames[] = {"Solid PBR", "Wireframe", "Solid + Wireframe", "Transparent (X-Ray)"};
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::Combo("##RenderMode", &m, modeNames, 4)) st.render.mode = static_cast<RenderMode>(m);
    if (st.render.mode == RenderMode::Transparent) {
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::SliderFloat("##Alpha", &st.render.surfaceAlpha, 0.15f, 0.90f, "Opacity: %.2f");
    }

    ImGui::Checkbox("Auto-Rotate 3D", &st.camera.autoRotate);
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##Light", &st.render.lightIntensity, 0.3f, 2.0f, "Light: %.2f");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##Rough", &st.render.roughness, 0.22f, 0.92f, "Roughness: %.2f");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##AO", &st.render.aoStrength, 0.0f, 1.0f, "AO Depth: %.2f");

    ImGui::Separator();
    ImGui::Text("Reconstruction Engine");
    if (ImGui::RadioButton("GPU Marching Cubes", st.useGpuMarchingCubes)) {
        st.useGpuMarchingCubes = true;
        rebuildMeshOnly(st);
    }
    if (ImGui::RadioButton("CPU Marching Tetrahedra", !st.useGpuMarchingCubes)) {
        st.useGpuMarchingCubes = false;
        rebuildMeshOnly(st);
    }
    if (ImGui::Checkbox("Sub-Voxel Interp", &st.subVoxelInterpolate)) rebuildMeshOnly(st);
    if (ImGui::Checkbox("Auto Taubin Smooth", &st.autoTaubinSmooth)) rebuildMeshOnly(st);
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::SliderInt("##Step", &st.meshVoxelStep, 1, 3, "Voxel Step: %dx")) rebuildMeshOnly(st);

    ImGui::Separator();
    ImGui::Text("Compute Backend");
    const char* bNames[] = {"CUDA GPU", "OpenMP CPU", "Sequential CPU"};
    int bIdx = static_cast<int>(st.backend);
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::Combo("##QuickBackend", &bIdx, bNames, 3)) {
        st.backend = static_cast<ComputeBackend>(bIdx);
        runPreprocessingPipeline(st);
    }

    ImGui::Separator();
    ImGui::Text("Live Telemetry");
    ImGui::BulletText("CUDA Kern: %.3f ms", st.lastSegCudaKernelMs);
    ImGui::BulletText("CUDA Total: %.3f ms", st.lastSegCudaTotalMs);
    ImGui::BulletText("OpenMP: %.3f ms", st.lastSegOmpMs);
    ImGui::BulletText("CPU Ref: %.3f ms", st.lastSegCpuMs);
    ImGui::BulletText("Mesh Build: %.1f ms", st.mesh.buildTimeMs);
    ImGui::BulletText("VR RayCast: %.2f ms", st.vr.lastRenderMs);
    if (st.hasHoverVoxel) {
        ImGui::Separator();
        ImGui::Text("Cursor Voxel");
        ImGui::Text("(%d, %d, %d) I=%d", static_cast<int>(st.hoverVoxel.x),
                    static_cast<int>(st.hoverVoxel.y), static_cast<int>(st.hoverVoxel.z), st.hoverIntensity);
        if (st.rawVolume.hasCalibratedHU) ImGui::Text("HU: %.1f", st.hoverHU);
    }

    ImGui::EndChild();
}

void startAsyncBenchmark(AppState& st, bool scalingSuite) {
    if (st.bgBusy.load()) return;
    st.bgBusy.store(true);
    st.bgProgress.store(0.15f);
    {
        std::lock_guard<std::mutex> lk(st.bgMsgMutex);
        st.bgLabel = scalingSuite ? "Running Multi-Size Scaling Suite (64^3..192^3)..." : "Running 10-Operation Volume Benchmark...";
    }
    Volume volCopy = st.activeVolume;
    const std::uint8_t th = static_cast<std::uint8_t>(st.segParams.boneThreshold);
    const int threads = st.ompThreads;
    const int trials = st.benchTrials;

    st.bgBenchFuture = std::async(std::launch::async, [volCopy, th, threads, trials, scalingSuite, &st]() {
        auto rows = scalingSuite ? runScalingBenchmarkSuite(threads, trials)
                                 : runVolumeBenchmarks(volCopy, th, threads, trials);
        st.bgProgress.store(1.0f);
        return rows;
    });
}

void pollAsyncJobs(AppState& st) {
    if (st.bgBusy.load() && st.bgBenchFuture.valid()) {
        if (st.bgBenchFuture.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
            st.benchRows = st.bgBenchFuture.get();
            st.bgBusy.store(false);
            st.bgProgress.store(0.0f);
            std::string lbl = "Run #" + std::to_string(st.benchHistory.size() + 1) +
                              " (" + std::to_string(st.benchRows.size()) + " rows)";
            st.benchHistory.push_back({lbl, st.benchRows});
            st.statusText = "Benchmark complete: " + std::to_string(st.benchRows.size()) + " operations measured.";
            st.log.add(LogLevel::Info, st.statusText);
            refreshVramStats(st);
        } else {
            float p = st.bgProgress.load();
            if (p < 0.92f) st.bgProgress.store(p + 0.004f);
        }
    }
}

void drawDashboardPage(AppState& st) {
    ensureMprUpdated(st);

    if (ImGui::BeginTable("DashTop", 4, ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        ImGui::TextDisabled("ACTIVE DATASET");
        ImGui::Text("%s", st.activeVolume.sourceType.c_str());
        ImGui::TextDisabled("%dx%dx%d | %.2f MB", st.activeVolume.width, st.activeVolume.height,
                            st.activeVolume.depth, st.activeVolume.memoryMB());

        ImGui::TableNextColumn();
        ImGui::TextDisabled("CUDA GPU ENGINE");
        ImGui::TextColored(st.gpuInfo.available ? ImVec4(0.35f, 0.92f, 0.55f, 1.0f) : ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                           "%s", st.gpuInfo.name.c_str());
        ImGui::TextDisabled("Kern %.3f ms | Total %.3f ms", st.lastSegCudaKernelMs, st.lastSegCudaTotalMs);

        ImGui::TableNextColumn();
        ImGui::TextDisabled("3D RECONSTRUCTION");
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.98f, 1.0f), "%s",
                           st.useGpuMarchingCubes ? "GPU Marching Cubes" : "CPU Marching Tetrahedra");
        ImGui::TextDisabled("%zu tris | %zu verts (%.1f ms)", st.mesh.triangleCount(), st.mesh.vertexCount(), st.mesh.buildTimeMs);

        ImGui::TableNextColumn();
        ImGui::TextDisabled("VERIFICATION");
        ImGui::TextColored(st.lastCpuGpuMatch ? ImVec4(0.35f, 0.92f, 0.55f, 1.0f) : ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                           "CPU/GPU Parity: %s", st.lastCpuGpuMatch ? "VERIFIED" : "CHECK");
        ImGui::TextDisabled("OpenMP %dT (%s)", st.ompThreads, st.ompSchedule == OmpSchedule::Static ? "Static" : "Dynamic");
        ImGui::EndTable();
    }

    ImGui::Separator();

    if (ImGui::RadioButton("3D Surface Mesh", !st.dashboardUseVolumeRender)) st.dashboardUseVolumeRender = false;
    ImGui::SameLine();
    if (ImGui::RadioButton("GPU Volume Ray-Cast", st.dashboardUseVolumeRender)) st.dashboardUseVolumeRender = true;
    ImGui::SameLine();
    ImGui::BeginDisabled(st.bgBusy.load());
    if (ImGui::Button("Run 10-Op Benchmark")) startAsyncBenchmark(st, false);
    ImGui::EndDisabled();

    const float midH = std::max(300.0f, ImGui::GetContentRegionAvail().y - 148.0f);
    const float leftW = std::max(260.0f, ImGui::GetContentRegionAvail().x * 0.35f);

    ImGui::BeginChild("DashSlice", ImVec2(leftW, midH), true);
    ImGui::Text("Axial CT Slice (%d / %d)", st.crossZ + 1, st.activeVolume.depth);
    if (ImGui::SliderInt("##DashZ", &st.crossZ, 0, std::max(0, st.activeVolume.depth - 1))) st.mprDirty = true;
    drawSlicePlaneWidget(st, "DashAxialImg", st.renderer.getAxialSlice(),
                         st.activeVolume.spacingX, st.activeVolume.spacingY,
                         ImGui::GetContentRegionAvail(), 0, true, false, false);
    ImGui::EndChild();

    ImGui::SameLine();

    ImGui::BeginChild("Dash3D", ImVec2(0.0f, midH), true);
    if (st.dashboardUseVolumeRender) {
        renderInteractiveVolumeRayCast(st, ImGui::GetContentRegionAvail());
    } else {
        renderInteractive3DSurface(st, "3D Skull Surface", ImGui::GetContentRegionAvail());
    }
    ImGui::EndChild();

    const char* labels[4] = {"Sequential CPU", "OpenMP CPU", "CUDA Total (H2D+D2H)", "CUDA Kernel Only"};
    float vals[4] = {
        static_cast<float>(st.lastSegCpuMs),
        static_cast<float>(st.lastSegOmpMs),
        static_cast<float>(st.lastSegCudaTotalMs),
        static_cast<float>(st.lastSegCudaKernelMs)
    };
    if (!st.benchRows.empty()) {
        vals[0] = static_cast<float>(st.benchRows[0].cpuMs);
        vals[1] = static_cast<float>(st.benchRows[0].ompDynamicMs);
        vals[2] = static_cast<float>(st.benchRows[0].cudaTotalMs);
        vals[3] = static_cast<float>(st.benchRows[0].cudaKernelMs);
    }
    const ImU32 cols[4] = {
        IM_COL32(224, 122, 95, 255),
        IM_COL32(84, 160, 232, 255),
        IM_COL32(129, 178, 154, 255),
        IM_COL32(56, 206, 178, 255)
    };
    drawBarComparisonChart("Live Segmentation Performance (Measured Median Values, Lower is Faster)",
                           labels, vals, cols, 4, "ms", 112.0f);
}

void drawDatasetManagerPage(AppState& st, GLFWwindow* window) {
    void* hwnd = nullptr;
#ifdef _WIN32
    hwnd = glfwGetWin32Window(window);
#else
    (void)window;
#endif
    ImGui::Text("Dataset Manager & Multi-Dataset Workspace");
    ImGui::Separator();

    ImGui::SetNextItemWidth(220.0f);
    const char* dsItems[] = {"1x (Full Resolution)", "2x Downsample (1/8 RAM)", "4x Downsample (1/64 RAM)"};
    int dsIdx = (st.downsampleFactor == 2) ? 1 : (st.downsampleFactor == 4 ? 2 : 0);
    if (ImGui::Combo("Load Downsampling (8 GB RAM Guard)", &dsIdx, dsItems, 3)) {
        st.downsampleFactor = (dsIdx == 1) ? 2 : (dsIdx == 2 ? 4 : 1);
    }
    ImGui::SameLine();
    ImGui::Checkbox("Auto-Resample Anisotropic CT to Isotropic (Trilinear)", &st.autoResampleIsotropic);

    if (ImGui::CollapsingHeader("0. Bundled 5-Case Educational Skull CT Dataset Pack (1-Click Load)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextWrapped("Educational synthetic CT skull cases stored as real 80-slice BMP image stacks in data/datasets/ (not clinical patient data).");
        struct CaseBtn { const char* title; const char* folder; SkullPhantomCase kind; const char* hint; };
        static constexpr CaseBtn kCases[5] = {
            {"1. Normal Skull (Intact)",               "data/datasets/01_normal_skull",                   SkullPhantomCase::Normal,                   "Intact baseline cranium, orbits, nasal aperture & jaw"},
            {"2. Frontal Depressed Fracture (Damaged)","data/datasets/02_frontal_depressed_fracture",     SkullPhantomCase::FrontalDepressedFracture, "Inward depressed fracture + radiating cracks above right orbit"},
            {"3. Temporal Linear Fracture (Damaged)",  "data/datasets/03_temporal_linear_fracture",       SkullPhantomCase::TemporalLinearFracture,   "Branching linear fissure across left temporo-parietal vault"},
            {"4. Parietal Craniotomy Defect",          "data/datasets/04_craniotomy_defect",              SkullPhantomCase::CraniotomyDefect,         "Clean oval surgical bone-window opening in left parietal bone"},
            {"5. Cranioplasty Titanium Implant",       "data/datasets/05_cranioplasty_implant",           SkullPhantomCase::CranioplastyImplant,      "High-density plate + 4 screws (raise threshold > 235 to isolate implant!)"}
        };

        auto loadCaseFolderOrSynth = [&](const CaseBtn& cb) {
            Volume vol;
            std::string err;
            if (std::filesystem::exists(cb.folder) &&
                loadImageStackFolder(cb.folder, vol, err, &st.loadWarnings, nullptr, st.gpuInfo.available)) {
                addAndActivateDataset(st, std::move(vol), cb.title);
            } else {
                addAndActivateDataset(st, makeSkullPhantom(cb.kind, st.demoResolution), cb.title);
            }
        };

        for (int c = 0; c < 5; ++c) {
            ImGui::PushID(1000 + c);
            if (ImGui::Button(kCases[c].title, ImVec2(290.0f, 0.0f))) {
                loadCaseFolderOrSynth(kCases[c]);
            }
            ImGui::SameLine();
            ImGui::TextDisabled("%s", kCases[c].hint);
            ImGui::PopID();
        }
        if (ImGui::Button("Load All 5 Cases into Multi-Dataset Workspace")) {
            st.datasets.clear();
            for (int c = 0; c < 5; ++c) loadCaseFolderOrSynth(kCases[c]);
            activateDatasetByIndex(st, 0);
        }
    }

    if (ImGui::CollapsingHeader("1. Direct DICOM Series (.dcm) - Preserves Calibrated HU, Spacing & Orientation", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::InputText("DICOM Folder", st.dicomPathBuf, sizeof(st.dicomPathBuf));
        ImGui::SameLine();
        if (ImGui::Button("Browse DICOM...")) {
            std::string p = browseForFolderDialog(hwnd);
            if (!p.empty()) std::snprintf(st.dicomPathBuf, sizeof(st.dicomPathBuf), "%s", p.c_str());
        }
        if (ImGui::Button("Load DICOM CT Series")) {
            Volume vol;
            std::string err;
            if (loadDicomSeriesFolder(st.dicomPathBuf, vol, err, &st.loadWarnings)) {
                addAndActivateDataset(st, std::move(vol));
            } else {
                st.errorText = err;
                st.log.add(LogLevel::Error, err);
            }
        }
    }

    if (ImGui::CollapsingHeader("2. NIfTI-1 Medical Volume (.nii) - Preserves Spacing & HU", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::InputText("NIfTI File", st.niftiPathBuf, sizeof(st.niftiPathBuf));
        ImGui::SameLine();
        if (ImGui::Button("Browse .nii...")) {
            std::string p = browseForFileDialog(L"NIfTI-1 (*.nii)\0*.nii\0All (*.*)\0*.*\0", hwnd);
            if (!p.empty()) std::snprintf(st.niftiPathBuf, sizeof(st.niftiPathBuf), "%s", p.c_str());
        }
        if (ImGui::Button("Load NIfTI-1 Volume")) {
            Volume vol;
            std::string err;
            if (loadNiftiVolume(st.niftiPathBuf, vol, err)) {
                addAndActivateDataset(st, std::move(vol));
            } else {
                st.errorText = err;
                st.log.add(LogLevel::Error, err);
            }
        }
    }

    if (ImGui::CollapsingHeader("3. CT Image Stack Folder (PNG / JPG / BMP / TIFF - Uncalibrated 8-bit)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::InputText("Image Folder", st.folderPathBuf, sizeof(st.folderPathBuf));
        ImGui::SameLine();
        if (ImGui::Button("Browse Folder...")) {
            std::string p = browseForFolderDialog(hwnd);
            if (!p.empty()) std::snprintf(st.folderPathBuf, sizeof(st.folderPathBuf), "%s", p.c_str());
        }
        if (ImGui::Button("Load CT Image Folder")) {
            Volume vol;
            std::string err;
            if (loadImageStackFolder(st.folderPathBuf, vol, err, &st.loadWarnings, nullptr, st.gpuInfo.available)) {
                addAndActivateDataset(st, std::move(vol));
            } else {
                st.errorText = err;
                st.log.add(LogLevel::Error, err);
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Load Bundled Sample Stack (data/sample_ct_slices)")) {
            Volume vol;
            std::string err;
            if (loadImageStackFolder("data/sample_ct_slices", vol, err, &st.loadWarnings, nullptr, st.gpuInfo.available)) {
                addAndActivateDataset(st, std::move(vol), "Bundled Sample CT Stack (64^3)");
            } else {
                st.errorText = err;
            }
        }
    }

    if (ImGui::CollapsingHeader("4. 8-bit RAW Volume & Synthetic Skull Phantom")) {
        ImGui::InputText("RAW File", st.rawPathBuf, sizeof(st.rawPathBuf));
        ImGui::SameLine();
        if (ImGui::Button("Browse .raw...")) {
            std::string p = browseForFileDialog(L"RAW (*.raw)\0*.raw\0All (*.*)\0*.*\0", hwnd);
            if (!p.empty()) std::snprintf(st.rawPathBuf, sizeof(st.rawPathBuf), "%s", p.c_str());
        }
        ImGui::SetNextItemWidth(90); ImGui::InputInt("W", &st.rawW); ImGui::SameLine();
        ImGui::SetNextItemWidth(90); ImGui::InputInt("H", &st.rawH); ImGui::SameLine();
        ImGui::SetNextItemWidth(90); ImGui::InputInt("D", &st.rawD); ImGui::SameLine();
        if (ImGui::Button("Load RAW")) {
            Volume vol;
            std::string err;
            if (loadRawVolume(st.rawPathBuf, st.rawW, st.rawH, st.rawD, vol, err)) addAndActivateDataset(st, std::move(vol));
            else st.errorText = err;
        }
        ImGui::Separator();
        ImGui::SetNextItemWidth(200);
        ImGui::SliderInt("Synthetic Size (N^3)", &st.demoResolution, 48, 192);
        ImGui::SameLine();
        if (ImGui::Button("Generate Anatomical Skull Phantom")) {
            addAndActivateDataset(st, makeSkullPhantom(SkullPhantomCase::Normal, st.demoResolution),
                                  "Anatomical Skull Phantom (" + std::to_string(st.demoResolution) + "^3)");
        }
    }

    ImGui::Separator();
    ImGui::Text("Loaded Workspace Datasets (%zu / 5):", st.datasets.size());
    for (int i = 0; i < static_cast<int>(st.datasets.size()); ++i) {
        ImGui::PushID(i);
        const bool isAct = (i == st.activeDatasetIdx);
        if (ImGui::Selectable(st.datasets[static_cast<std::size_t>(i)].label.c_str(), isAct, 0, ImVec2(420, 0))) {
            activateDatasetByIndex(st, i);
        }
        if (st.datasets.size() > 1) {
            ImGui::SameLine();
            if (ImGui::SmallButton("Remove")) {
                st.datasets.erase(st.datasets.begin() + i);
                if (st.activeDatasetIdx >= static_cast<int>(st.datasets.size())) {
                    st.activeDatasetIdx = static_cast<int>(st.datasets.size()) - 1;
                }
                activateDatasetByIndex(st, st.activeDatasetIdx);
                ImGui::PopID();
                break;
            }
        }
        ImGui::PopID();
    }

    ImGui::Separator();
    ImGui::Text("Active Dataset Metadata & Calibration");
    ImGui::BulletText("Source: %s (%s)", st.activeVolume.sourceType.c_str(), st.activeVolume.sourcePath.c_str());
    ImGui::BulletText("Modality: %s | Dimensions: %dx%dx%d | Memory: %.2f MB",
                      st.activeVolume.modality.c_str(), st.activeVolume.width, st.activeVolume.height,
                      st.activeVolume.depth, st.activeVolume.memoryMB());
    ImGui::BulletText("Voxel Spacing: %.3f x %.3f x %.3f mm (%s, %s)",
                      st.activeVolume.spacingX, st.activeVolume.spacingY, st.activeVolume.spacingZ,
                      st.activeVolume.hasPhysicalSpacing ? "Preserved" : "Assumed Isotropic",
                      st.activeVolume.isAnisotropic() ? "Anisotropic" : "Isotropic");
    if (st.rawVolume.isAnisotropic()) {
        if (ImGui::Button("Resample Active Volume to Isotropic (3D Trilinear)")) {
            Volume isoVol = resampleIsotropicTrilinear(st.rawVolume, 0.0f);
            addAndActivateDataset(st, std::move(isoVol), st.rawVolume.sourceType + " [Isotropic Resampled]");
        }
    }
    ImGui::TextWrapped("Calibration: %s", st.activeVolume.calibrationNote.c_str());
}

void drawSliceViewerPage(AppState& st) {
    ensureMprUpdated(st);
    ImGui::Text("2D CT Slice Viewer - Window/Level, Zoom/Pan, Original vs Processed & 256-Bin GPU Histogram");
    ImGui::Separator();

    if (ImGui::Button("<< -5")) { st.crossZ = std::max(0, st.crossZ - 5); st.mprDirty = true; }
    ImGui::SameLine();
    if (ImGui::Button("< Prev")) { st.crossZ = std::max(0, st.crossZ - 1); st.mprDirty = true; }
    ImGui::SameLine();
    if (ImGui::Button("Next >")) { st.crossZ = std::min(std::max(0, st.activeVolume.depth - 1), st.crossZ + 1); st.mprDirty = true; }
    ImGui::SameLine();
    if (ImGui::Button("+5 >>")) { st.crossZ = std::min(std::max(0, st.activeVolume.depth - 1), st.crossZ + 5); st.mprDirty = true; }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(220);
    if (ImGui::SliderInt("Slice", &st.crossZ, 0, std::max(0, st.activeVolume.depth - 1))) st.mprDirty = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(130);
    ImGui::SliderFloat("Zoom", &st.sliceZoom, 0.5f, 4.0f, "%.2fx");
    ImGui::SameLine();
    if (ImGui::Button("Reset Pan/Zoom")) { st.sliceZoom = 1.0f; st.slicePanX = 0.0f; st.slicePanY = 0.0f; }

    // Window / Level bar
    bool wlChanged = false;
    if (ImGui::Checkbox("Enable Window/Level", &st.enableWindowLevel)) wlChanged = true;
    ImGui::SameLine();
    const float wcMin = st.rawVolume.hasCalibratedHU ? -1000.0f : 0.0f;
    const float wcMax = st.rawVolume.hasCalibratedHU ? 2500.0f : 255.0f;
    const float wwMax = st.rawVolume.hasCalibratedHU ? 4000.0f : 255.0f;
    ImGui::SetNextItemWidth(160);
    if (ImGui::SliderFloat("Level (WC)", &st.windowCenter, wcMin, wcMax, "%.0f")) { st.enableWindowLevel = true; wlChanged = true; }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(160);
    if (ImGui::SliderFloat("Window (WW)", &st.windowWidth, 10.0f, wwMax, "%.0f")) { st.enableWindowLevel = true; wlChanged = true; }
    ImGui::SameLine();
    if (ImGui::SmallButton("Bone Preset")) {
        st.windowCenter = st.rawVolume.hasCalibratedHU ? 400.0f : 165.0f;
        st.windowWidth = st.rawVolume.hasCalibratedHU ? 1800.0f : 150.0f;
        st.enableWindowLevel = true;
        wlChanged = true;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Full Range")) {
        st.enableWindowLevel = false;
        wlChanged = true;
    }
    if (wlChanged) runPreprocessingPipeline(st);

    if (ImGui::Checkbox("Bone Mask Overlay", &st.sliceShowOverlay)) st.mprDirty = true;
    ImGui::SameLine();
    if (ImGui::Checkbox("Binary Mask Only", &st.sliceMaskOnly)) st.mprDirty = true;
    ImGui::SameLine();
    ImGui::Checkbox("Compare Original vs Processed", &st.sliceCompareOriginal);

    const float viewH = std::max(260.0f, ImGui::GetContentRegionAvail().y - 100.0f);
    if (st.sliceCompareOriginal) {
        const float halfW = ImGui::GetContentRegionAvail().x * 0.495f;
        ImGui::BeginChild("OrigPane", ImVec2(halfW, viewH), false);
        ImGui::TextDisabled("Original (Unprocessed) Slice %d", st.crossZ + 1);
        drawSlicePlaneWidget(st, "RawSliceImg", st.renderer.getRawAxialSlice(),
                             st.rawVolume.spacingX, st.rawVolume.spacingY,
                             ImGui::GetContentRegionAvail(), 3, true, true, false);
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("ProcPane", ImVec2(0.0f, viewH), false);
        ImGui::TextDisabled("Processed + Segmented Slice %d", st.crossZ + 1);
        drawSlicePlaneWidget(st, "ProcSliceImg", st.renderer.getAxialSlice(),
                             st.activeVolume.spacingX, st.activeVolume.spacingY,
                             ImGui::GetContentRegionAvail(), 0, true, true, false);
        ImGui::EndChild();
    } else {
        drawSlicePlaneWidget(st, "FullSliceImg", st.renderer.getAxialSlice(),
                             st.activeVolume.spacingX, st.activeVolume.spacingY,
                             ImVec2(0.0f, viewH), 0, true, true, false);
    }

    float histF[64] = {};
    for (int i = 0; i < 256; ++i) histF[i / 4] += static_cast<float>(st.histogram[static_cast<std::size_t>(i)]);
    ImGui::PlotHistogram("256-Bin Volume Intensity Histogram (GPU Computed)", histF, 64, 0, nullptr, 0.0f, FLT_MAX, ImVec2(-1.0f, 75.0f));
}

void drawMprPage(AppState& st) {
    ensureMprUpdated(st);
    ImGui::Text("Multi-Planar Reconstruction (MPR) - Synchronized Axial, Coronal & Sagittal Crosshairs");
    ImGui::SetNextItemWidth(160);
    if (ImGui::SliderInt("X (Sagittal)", &st.crossX, 0, std::max(0, st.activeVolume.width - 1))) st.mprDirty = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(160);
    if (ImGui::SliderInt("Y (Coronal)", &st.crossY, 0, std::max(0, st.activeVolume.height - 1))) st.mprDirty = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(160);
    if (ImGui::SliderInt("Z (Axial)", &st.crossZ, 0, std::max(0, st.activeVolume.depth - 1))) st.mprDirty = true;
    ImGui::SameLine();
    if (ImGui::Button("Center Crosshair")) {
        st.crossX = st.activeVolume.width / 2;
        st.crossY = st.activeVolume.height / 2;
        st.crossZ = st.activeVolume.depth / 2;
        st.mprDirty = true;
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float halfW = std::max(180.0f, avail.x * 0.494f);
    const float halfH = std::max(180.0f, avail.y * 0.490f);

    // Top-Left: Axial (XY)
    ImGui::BeginChild("MprAxial", ImVec2(halfW, halfH), true);
    ImGui::Text("Axial (XY) - Z=%d/%d | Click/Drag Crosshair", st.crossZ + 1, st.activeVolume.depth);
    drawSlicePlaneWidget(st, "MprAxCanvas", st.renderer.getAxialSlice(),
                         st.activeVolume.spacingX, st.activeVolume.spacingY,
                         ImGui::GetContentRegionAvail(), 0, true, false, false);
    ImGui::EndChild();
    ImGui::SameLine();

    // Top-Right: Coronal (XZ)
    ImGui::BeginChild("MprCoronal", ImVec2(0.0f, halfH), true);
    ImGui::Text("Coronal (XZ) - Y=%d/%d", st.crossY + 1, st.activeVolume.height);
    drawSlicePlaneWidget(st, "MprCorCanvas", st.renderer.getCoronalSlice(),
                         st.activeVolume.spacingX, st.activeVolume.spacingZ,
                         ImGui::GetContentRegionAvail(), 1, true, false, false);
    ImGui::EndChild();

    // Bottom-Left: Sagittal (YZ)
    ImGui::BeginChild("MprSagittal", ImVec2(halfW, 0.0f), true);
    ImGui::Text("Sagittal (YZ) - X=%d/%d", st.crossX + 1, st.activeVolume.width);
    drawSlicePlaneWidget(st, "MprSagCanvas", st.renderer.getSagittalSlice(),
                         st.activeVolume.spacingY, st.activeVolume.spacingZ,
                         ImGui::GetContentRegionAvail(), 2, true, false, false);
    ImGui::EndChild();
    ImGui::SameLine();

    // Bottom-Right: Synchronized 3D Surface View
    ImGui::BeginChild("Mpr3D", ImVec2(0.0f, 0.0f), true);
    renderInteractive3DSurface(st, "3D Orientation Reference", ImGui::GetContentRegionAvail());
    ImGui::EndChild();
}

void drawPreprocessingPage(AppState& st) {
    ensureMprUpdated(st);
    ImGui::Text("Image Preprocessing Pipeline (CUDA / OpenMP / CPU) & Quality Validation");
    ImGui::Separator();

    ImGui::Checkbox("3x3 Median Filter (Salt-and-Pepper Denoising)", &st.preprocessCfg.enableMedian);
    ImGui::Checkbox("3D Separable Gaussian Filter (Adjustable Sigma, Preserves Anatomy)", &st.preprocessCfg.enableGaussian);
    if (st.preprocessCfg.enableGaussian) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(180);
        ImGui::SliderFloat("Sigma", &st.preprocessCfg.gaussianSigma, 0.30f, 2.50f, "%.2f");
    }
    ImGui::Checkbox("3D Edge-Preserving Bilateral Filter (CUDA / OpenMP / CPU)", &st.preprocessCfg.enableBilateral);
    if (st.preprocessCfg.enableBilateral) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(180);
        ImGui::SliderFloat("Edge Range Sigma", &st.preprocessCfg.bilateralRangeSigma, 8.0f, 65.0f, "%.1f");
    }
    ImGui::Checkbox("Min-Max Intensity Normalization (0-255)", &st.preprocessCfg.enableNormalize);

    if (ImGui::Button("Apply Preprocessing")) {
        pushUndoSnapshot(st, "Apply preprocessing");
        runPreprocessingPipeline(st);
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset Filters")) {
        pushUndoSnapshot(st, "Reset preprocessing");
        st.preprocessCfg.enableGaussian = false;
        st.preprocessCfg.enableBilateral = false;
        st.preprocessCfg.enableMedian = false;
        st.preprocessCfg.enableNormalize = false;
        runPreprocessingPipeline(st);
    }
    ImGui::SameLine();
    ImGui::Text("Last Time: %.3f ms (CUDA Kernel: %.3f ms)", st.lastPreprocessMs, st.lastPreprocessKernelMs);

    ImGui::Separator();
    ImGui::Text("Image Quality Validation: %s | SNR: %.2f", st.quality.summary.c_str(), st.quality.estimatedSNR);
    for (const auto& w : st.quality.warnings) {
        ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "  * %s", w.c_str());
    }

    ImGui::Separator();
    const float halfW = ImGui::GetContentRegionAvail().x * 0.495f;
    ImGui::BeginChild("PreOrig", ImVec2(halfW, 0.0f), true);
    ImGui::TextDisabled("Original Slice (%d)", st.crossZ + 1);
    drawSlicePlaneWidget(st, "PreOrigCanvas", st.renderer.getRawAxialSlice(),
                         st.rawVolume.spacingX, st.rawVolume.spacingY,
                         ImGui::GetContentRegionAvail(), 3, false, false, false);
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("PreProc", ImVec2(0.0f, 0.0f), true);
    ImGui::TextDisabled("Processed Slice (%d)", st.crossZ + 1);
    drawSlicePlaneWidget(st, "PreProcCanvas", st.renderer.getAxialSlice(),
                         st.activeVolume.spacingX, st.activeVolume.spacingY,
                         ImGui::GetContentRegionAvail(), 0, false, false, false);
    ImGui::EndChild();
}

void drawSegmentationPage(AppState& st) {
    ensureMprUpdated(st);
    ImGui::Text("Bone Segmentation, Multi-Class Tissue Classification & 3D Connected-Component Filtering");
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                       "Educational note: Intensity thresholding & CCL are visualization tools, not clinically validated segmentation.");
    ImGui::Separator();

    bool changed = false;
    if (st.rawVolume.hasCalibratedHU) {
        ImGui::SetNextItemWidth(280);
        if (ImGui::SliderFloat("Bone Threshold (Calibrated HU)", &st.segParams.boneThresholdHU, -200.0f, 1800.0f, "%.0f HU")) {
            syncHuThresholdToWorking8Bit(st);
            changed = true;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Cancellous 150 HU")) { st.segParams.boneThresholdHU = 150.0f; syncHuThresholdToWorking8Bit(st); changed = true; }
        ImGui::SameLine();
        if (ImGui::SmallButton("Cortical 300 HU")) { st.segParams.boneThresholdHU = 300.0f; syncHuThresholdToWorking8Bit(st); changed = true; }
        ImGui::SameLine();
        if (ImGui::SmallButton("Dense 700 HU")) { st.segParams.boneThresholdHU = 700.0f; syncHuThresholdToWorking8Bit(st); changed = true; }
    }
    ImGui::SetNextItemWidth(280);
    if (ImGui::SliderInt("Bone Threshold (0-255 Working Range)", &st.segParams.boneThreshold, 0, 255)) changed = true;
    ImGui::SameLine();
    if (ImGui::Button("-5")) { st.segParams.boneThreshold = std::max(0, st.segParams.boneThreshold - 5); changed = true; }
    ImGui::SameLine();
    if (ImGui::Button("+5")) { st.segParams.boneThreshold = std::min(255, st.segParams.boneThreshold + 5); changed = true; }

    ImGui::SetNextItemWidth(180);
    if (ImGui::SliderInt("Soft Tissue Min", &st.segParams.softTissueMin, 0, 200)) changed = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(180);
    if (ImGui::SliderInt("Dense Bone Min", &st.segParams.denseBoneMin, 50, 255)) changed = true;

    if (ImGui::Checkbox("Remove Isolated 3D Noise Voxels (CUDA/OpenMP/CPU)", &st.segParams.removeIsolatedNoise)) changed = true;
    if (st.segParams.removeIsolatedNoise) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(130);
        if (ImGui::SliderInt("Min 6-Neighbors", &st.segParams.minNeighbors, 1, 5)) changed = true;
    }

    if (ImGui::Checkbox("3D Connected-Component Filtering (CUDA Union-Find / OpenMP / CPU)", &st.segParams.enableConnectedComponents)) changed = true;
    if (st.segParams.enableConnectedComponents) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(170);
        if (ImGui::SliderInt("Min Component Voxels", &st.segParams.minComponentVoxels, 10, 5000)) changed = true;
        ImGui::Text("CCL Report: %d total components | %d kept | %zu noise voxels removed",
                    st.cclStats.totalComponents, st.cclStats.keptComponents, st.cclStats.removedVoxels);
    }

    if (changed) {
        pushUndoSnapshot(st, "Update segmentation");
        runSegmentationAndMesh(st, st.liveRebuild3D, true);
    }

    const double totalV = static_cast<double>(std::max<std::size_t>(1, st.activeVolume.voxelCount()));
    const char* clsLabels[4] = {"Air / Background", "Soft Tissue", "Low-Density Bone", "Dense Cortical Bone"};
    float clsPct[4] = {
        static_cast<float>(100.0 * st.stats.classCounts[0] / totalV),
        static_cast<float>(100.0 * st.stats.classCounts[1] / totalV),
        static_cast<float>(100.0 * st.stats.classCounts[2] / totalV),
        static_cast<float>(100.0 * st.stats.classCounts[3] / totalV)
    };
    const ImU32 clsCols[4] = {
        IM_COL32(72, 86, 110, 255),
        IM_COL32(95, 165, 220, 255),
        IM_COL32(235, 185, 95, 255),
        IM_COL32(240, 232, 212, 255)
    };
    drawBarComparisonChart("Multi-Class Tissue Distribution", clsLabels, clsPct, clsCols, 4, "%", 104.0f);

    drawSlicePlaneWidget(st, "SegPreviewCanvas", st.renderer.getAxialSlice(),
                         st.activeVolume.spacingX, st.activeVolume.spacingY,
                         ImGui::GetContentRegionAvail(), 0, false, false, false);
}

void drawReconstructionPage(AppState& st) {
    ImGui::Text("3D Surface Reconstruction - Sub-Voxel GPU Marching Cubes (Thrust Prefix-Sum), Taubin Refinement, PBR Shading & Before/After");
    ImGui::Separator();

    ImGui::BeginChild("ReconCtrl", ImVec2(290.0f, 0.0f), true);
    ImGui::Text("Extraction & Quality");
    if (ImGui::RadioButton("GPU Marching Cubes (CUDA)", st.useGpuMarchingCubes)) {
        st.useGpuMarchingCubes = true;
        rebuildMeshOnly(st);
    }
    if (ImGui::RadioButton("CPU Marching Tetrahedra", !st.useGpuMarchingCubes)) {
        st.useGpuMarchingCubes = false;
        rebuildMeshOnly(st);
    }
    if (ImGui::Checkbox("Sub-Voxel Edge Interpolation", &st.subVoxelInterpolate)) rebuildMeshOnly(st);
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::SliderInt("##ReconStep", &st.meshVoxelStep, 1, 3, "Quality Step: %dx (1=Best)")) rebuildMeshOnly(st);
    if (ImGui::Checkbox("Compare Before vs After 3D", &st.compareBeforeAfter3D)) {
        if (st.compareBeforeAfter3D) rebuildMeshOnly(st);
    }

    ImGui::Separator();
    ImGui::Text("Mesh Refinement");
    if (ImGui::Checkbox("Auto Taubin Smooth on Rebuild", &st.autoTaubinSmooth)) rebuildMeshOnly(st);
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::SliderInt("##ReconSmooth", &st.smoothIterations, 0, 8, "Smooth Intensity: %d iters")) {
        if (st.autoTaubinSmooth) rebuildMeshOnly(st);
    }
    if (ImGui::Button("Apply Extra Taubin Smooth", ImVec2(-1.0f, 0.0f))) {
        if (st.smoothIterations > 0) {
            smoothMesh(st.mesh, st.smoothIterations, 0.42f, -0.45f);
            st.renderer.uploadMesh(st.mesh);
            st.log.add(LogLevel::Info, "Applied Taubin mesh smoothing (" + std::to_string(st.smoothIterations) + " iters)");
        }
    }

    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderInt("##ReconDetail", &st.simplifyGridCells, 24, 140, "Mesh Detail Grid: %d");
    if (ImGui::Button("Apply Mesh Decimation", ImVec2(-1.0f, 0.0f))) {
        const std::size_t before = st.mesh.triangleCount();
        st.mesh = simplifyMesh(st.mesh, st.simplifyGridCells);
        st.renderer.uploadMesh(st.mesh);
        st.log.add(LogLevel::Info, "Simplified mesh: " + std::to_string(before) + " -> " +
                   std::to_string(st.mesh.triangleCount()) + " triangles");
    }
    if (ImGui::Button("Rebuild Mesh from Volume", ImVec2(-1.0f, 0.0f))) rebuildMeshOnly(st);

    ImGui::Separator();
    ImGui::Text("Anatomical Camera Presets");
    drawCameraViewButtons(st.camera);

    ImGui::Separator();
    ImGui::Text("PBR Ivory Bone & Lighting");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##ReconLight", &st.render.lightIntensity, 0.3f, 2.0f, "Light Intensity: %.2f");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##ReconRough", &st.render.roughness, 0.22f, 0.92f, "Bone Roughness: %.2f");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat("##ReconAO", &st.render.aoStrength, 0.0f, 1.0f, "Ambient Occlusion: %.2f");
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::ColorEdit3("##ReconBoneCol", st.render.boneColor);
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::ColorEdit3("##ReconBgCol", st.render.bgColor);

    ImGui::Separator();
    ImGui::Text("Mesh Statistics");
    ImGui::BulletText("Method: %s", st.mesh.methodName.c_str());
    ImGui::BulletText("Triangles: %zu", st.mesh.triangleCount());
    ImGui::BulletText("Vertices: %zu", st.mesh.vertexCount());
    ImGui::BulletText("Build: %.2f ms (GPU Kern %.2f ms)", st.mesh.buildTimeMs, st.lastReconKernelMs);
    ImGui::BulletText("Bounds: [%.2f..%.2f]", st.mesh.boundsMin.x, st.mesh.boundsMax.x);

    ImGui::Separator();
    if (ImGui::Button("Quick Export Binary STL", ImVec2(-1.0f, 0.0f))) {
        std::string err;
        if (exportMeshSTL(st.mesh, st.stlPathBuf, err)) {
            st.statusText = std::string("Exported STL: ") + st.stlPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }
    if (ImGui::Button("Quick Export Wavefront OBJ", ImVec2(-1.0f, 0.0f))) {
        std::string err;
        if (exportMeshOBJ(st.mesh, st.objPathBuf, err)) {
            st.statusText = std::string("Exported OBJ: ") + st.objPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }
    ImGui::EndChild();

    ImGui::SameLine();

    ImGui::BeginChild("ReconVP", ImVec2(0.0f, 0.0f), true);
    if (st.compareBeforeAfter3D) {
        const ImVec2 vpAvail = ImGui::GetContentRegionAvail();
        const float halfW = std::max(140.0f, vpAvail.x * 0.495f);
        ImGui::BeginChild("RawBeforeVP", ImVec2(halfW, 0.0f), false);
        renderRaw3DSurface(st, "BEFORE: Raw Midpoint MC (No Smooth/AO)", ImGui::GetContentRegionAvail());
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("RefinedAfterVP", ImVec2(0.0f, 0.0f), false);
        renderInteractive3DSurface(st, "AFTER: Sub-Voxel GPU MC + Taubin + PBR AO", ImGui::GetContentRegionAvail());
        ImGui::EndChild();
    } else {
        renderInteractive3DSurface(st, "PBR OpenGL 3.3 Core Viewer", ImGui::GetContentRegionAvail());
    }
    ImGui::EndChild();
}

void drawVolumeRenderingPage(AppState& st) {
    ImGui::Text("GPU Volume Rendering - Interactive GLSL 3D Ray-Casting & Transfer-Function Editor");
    ImGui::Separator();

    ImGui::BeginChild("VrControls", ImVec2(275.0f, 0.0f), true);
    ImGui::Text("Transfer Function Preset");
    const char* presets[] = {"CT Bone", "Soft Tissue + Bone", "Skin + Skull", "MIP (Max Intensity)", "Custom Ramp"};
    int pIdx = static_cast<int>(st.vr.preset);
    if (ImGui::Combo("##VrPreset", &pIdx, presets, 5)) {
        st.vr.preset = static_cast<TransferPreset>(pIdx);
        st.tfDirty = true;
    }

    ImGui::Separator();
    ImGui::Text("Ray-Casting Controls");
    ImGui::SliderFloat("Opacity Scale", &st.vr.opacityScale, 0.1f, 3.0f, "%.2f");
    ImGui::SliderFloat("Sampling Step", &st.vr.stepSize, 0.003f, 0.020f, "%.4f");
    ImGui::Checkbox("3D Gradient Shading", &st.vr.enableShading);
    ImGui::Checkbox("Auto-Rotate", &st.camera.autoRotate);
    if (ImGui::Button("Reset Camera", ImVec2(-1.0f, 0.0f))) st.camera.reset();

    ImGui::Separator();
    ImGui::Text("Transfer Function Editor");
    if (ImGui::SliderFloat("Low Cutoff", &st.vr.tfLow, 0.0f, 0.8f)) { st.vr.preset = TransferPreset::Custom; st.tfDirty = true; }
    if (ImGui::SliderFloat("Mid Tissue", &st.vr.tfMid, 0.1f, 0.9f)) { st.vr.preset = TransferPreset::Custom; st.tfDirty = true; }
    if (ImGui::SliderFloat("High Bone", &st.vr.tfHigh, 0.2f, 1.0f)) { st.vr.preset = TransferPreset::Custom; st.tfDirty = true; }
    if (ImGui::ColorEdit3("Soft Color", st.vr.softColor)) st.tfDirty = true;
    if (ImGui::ColorEdit3("Bone Color", st.vr.boneColor)) st.tfDirty = true;
    ImGui::ColorEdit3("VR Background", st.vr.bgColor);

    ImGui::Separator();
    ImGui::Text("Performance Monitor");
    ImGui::BulletText("Ray-Cast Time: %.2f ms", st.vr.lastRenderMs);
    ImGui::BulletText("Est. FPS: %.0f", st.vr.lastRenderMs > 0.01 ? std::min(999.0, 1000.0 / st.vr.lastRenderMs) : 60.0);
    ImGui::BulletText("3D Tex: %dx%dx%d (R8)", st.activeVolume.width, st.activeVolume.height, st.activeVolume.depth);
    ImGui::EndChild();

    ImGui::SameLine();

    ImGui::BeginChild("VrViewport", ImVec2(0.0f, 0.0f), true);
    renderInteractiveVolumeRayCast(st, ImGui::GetContentRegionAvail());
    ImGui::EndChild();
}

void drawMeasurementsPage(AppState& st) {
    ensureMprUpdated(st);
    ImGui::Text("Measurement & Annotation Tools");
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                       "DISCLAIMER: Measurements & annotations are educational visualization tools, NOT clinically validated.");
    ImGui::Separator();

    ImGui::BeginChild("MeasCtrl", ImVec2(310.0f, 0.0f), true);
    ImGui::Text("Interactive Pick Mode (Click Axial Slice)");
    int mode = static_cast<int>(st.measureMode);
    if (ImGui::RadioButton("Navigate Only", mode == 0)) { st.measureMode = MeasureToolMode::None; st.pendingPoints.clear(); }
    if (ImGui::RadioButton("Distance (2 clicks)", mode == 1)) { st.measureMode = MeasureToolMode::Distance; st.pendingPoints.clear(); }
    if (ImGui::RadioButton("Angle (3 clicks: A, Vertex, C)", mode == 2)) { st.measureMode = MeasureToolMode::Angle; st.pendingPoints.clear(); }
    if (ImGui::RadioButton("Anatomical Marker (1 click)", mode == 3)) { st.measureMode = MeasureToolMode::Marker; st.pendingPoints.clear(); }

    ImGui::InputText("Label", st.newLabelBuf, sizeof(st.newLabelBuf));
    ImGui::InputText("Note", st.newNoteBuf, sizeof(st.newNoteBuf));
    ImGui::ColorEdit3("Marker Color", st.newMarkerColor);

    if (ImGui::SliderInt("Axial Slice Z", &st.crossZ, 0, std::max(0, st.activeVolume.depth - 1))) st.mprDirty = true;

    if (st.hasHoverVoxel) {
        ImGui::Separator();
        ImGui::Text("3D Coordinate Readout:");
        ImGui::Text("Voxel: (%.0f, %.0f, %.0f)", st.hoverVoxel.x, st.hoverVoxel.y, st.hoverVoxel.z);
        ImGui::Text("Physical: (%.1f, %.1f, %.1f) %s",
                    st.hoverVoxel.x * st.activeVolume.spacingX,
                    st.hoverVoxel.y * st.activeVolume.spacingY,
                    st.hoverVoxel.z * st.activeVolume.spacingZ,
                    st.activeVolume.hasPhysicalSpacing ? "mm" : "vx");
        ImGui::Text("Intensity: %d %s", st.hoverIntensity, st.rawVolume.hasCalibratedHU ? "(HU available)" : "(8-bit)");
    }

    ImGui::Separator();
    const char* unit = st.activeVolume.hasPhysicalSpacing ? "mm" : "vx";
    ImGui::Text("Distances (%zu)", st.annotations.distances.size());
    for (std::size_t i = 0; i < st.annotations.distances.size(); ++i) {
        const auto& d = st.annotations.distances[i];
        ImGui::BulletText("%s: %.2f %s", d.label.c_str(), computeDistanceMM(d, st.activeVolume), unit);
    }
    ImGui::Text("Angles (%zu)", st.annotations.angles.size());
    for (std::size_t i = 0; i < st.annotations.angles.size(); ++i) {
        const auto& a = st.annotations.angles[i];
        ImGui::BulletText("%s: %.1f deg", a.label.c_str(), computeAngleDegrees(a, st.activeVolume));
    }
    ImGui::Text("Markers (%zu)", st.annotations.markers.size());
    for (std::size_t i = 0; i < st.annotations.markers.size(); ++i) {
        const auto& m = st.annotations.markers[i];
        ImGui::BulletText("%s (%.0f,%.0f,%.0f)", m.label.c_str(), m.pos.x, m.pos.y, m.pos.z);
    }

    ImGui::Separator();
    ImGui::InputText("File", st.annotPathBuf, sizeof(st.annotPathBuf));
    if (ImGui::Button("Save Annotations")) {
        std::string err;
        if (saveAnnotationsFile(st.annotations, st.annotPathBuf, err)) {
            st.statusText = std::string("Saved annotations: ") + st.annotPathBuf;
        } else st.errorText = err;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reload")) {
        std::string err;
        if (loadAnnotationsFile(st.annotPathBuf, st.annotations, err)) {
            st.statusText = std::string("Loaded annotations: ") + st.annotPathBuf;
        } else st.errorText = err;
    }
    ImGui::SameLine();
    if (ImGui::Button("Clear All")) st.annotations.clear();
    ImGui::EndChild();

    ImGui::SameLine();

    ImGui::BeginChild("MeasCanvasPane", ImVec2(0.0f, 0.0f), true);
    drawSlicePlaneWidget(st, "MeasAxialCanvas", st.renderer.getAxialSlice(),
                         st.activeVolume.spacingX, st.activeVolume.spacingY,
                         ImGui::GetContentRegionAvail(), 0, true, false, true);
    ImGui::EndChild();
}

void drawBenchmarkPage(AppState& st) {
    ImGui::Text("GPU & OpenMP Benchmarking Dashboard (10 Real Operations - Measured Median Values Only)");
    ImGui::Separator();

    ImGui::Text("GPU: %s | CC %d.%d | VRAM: %.0f / %.0f MB | SMs: %d | OpenMP: %d/%d threads",
                st.gpuInfo.name.c_str(), st.gpuInfo.computeMajor, st.gpuInfo.computeMinor,
                st.vramUsedMB, st.vramTotalMB, st.gpuInfo.multiProcessorCount,
                st.ompThreads, getOpenMPMaxThreads());

    ImGui::SetNextItemWidth(150); ImGui::SliderInt("OMP Threads", &st.ompThreads, 1, getOpenMPMaxThreads());
    ImGui::SameLine();
    ImGui::SetNextItemWidth(130); ImGui::SliderInt("Median Trials", &st.benchTrials, 1, 15);
    ImGui::SameLine();
    ImGui::BeginDisabled(st.bgBusy.load());
    if (ImGui::Button("Run 10-Op Active Benchmark")) startAsyncBenchmark(st, false);
    ImGui::SameLine();
    if (ImGui::Button("Run Scaling Suite (64^3..192^3)")) startAsyncBenchmark(st, true);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Export CSV")) {
        std::string err;
        if (exportBenchmarksCSV(st.benchRows, st.csvPathBuf, err)) {
            st.statusText = std::string("Exported CSV: ") + st.csvPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }

    if (!st.benchHistory.empty()) {
        ImGui::Text("Benchmark History (%zu runs):", st.benchHistory.size());
        for (std::size_t i = 0; i < st.benchHistory.size(); ++i) {
            ImGui::SameLine();
            if (ImGui::SmallButton(st.benchHistory[i].label.c_str())) {
                st.benchRows = st.benchHistory[i].rows;
            }
        }
    }

    ImGui::Separator();
    if (st.benchRows.empty()) {
        ImGui::TextDisabled("Click 'Run 10-Op Active Benchmark' to execute real CPU, OpenMP Static/Dynamic, CUDA Kernel & CUDA Total benchmarks.");
        return;
    }

    if (st.benchRows.size() >= 3) {
        const auto& r0 = st.benchRows[1]; // Gaussian
        const auto& r1 = st.benchRows[2]; // Median
        const char* l0[5] = {"Sequential CPU", "OpenMP Static", "OpenMP Dynamic", "CUDA Total", "CUDA Kernel"};
        float v0[5] = {static_cast<float>(r0.cpuMs), static_cast<float>(r0.ompStaticMs),
                       static_cast<float>(r0.ompDynamicMs), static_cast<float>(r0.cudaTotalMs),
                       static_cast<float>(r0.cudaKernelMs)};
        float v1[5] = {static_cast<float>(r1.cpuMs), static_cast<float>(r1.ompStaticMs),
                       static_cast<float>(r1.ompDynamicMs), static_cast<float>(r1.cudaTotalMs),
                       static_cast<float>(r1.cudaKernelMs)};
        const ImU32 cols[5] = {
            IM_COL32(224, 122, 95, 255), IM_COL32(84, 160, 232, 255), IM_COL32(115, 138, 224, 255),
            IM_COL32(129, 178, 154, 255), IM_COL32(56, 206, 178, 255)
        };
        const float halfW = ImGui::GetContentRegionAvail().x * 0.495f;
        ImGui::BeginChild("BChartL", ImVec2(halfW, 146.0f), false);
        drawBarComparisonChart((r0.operation + " (" + r0.volumeLabel + ")").c_str(), l0, v0, cols, 5, "ms", 120.0f);
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("BChartR", ImVec2(0.0f, 146.0f), false);
        drawBarComparisonChart((r1.operation + " (" + r1.volumeLabel + ")").c_str(), l0, v1, cols, 5, "ms", 120.0f);
        ImGui::EndChild();
    }

    ImGuiTableFlags tf = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable;
    if (ImGui::BeginTable("ProBenchTable", 12, tf, ImGui::GetContentRegionAvail())) {
        ImGui::TableSetupColumn("Operation");
        ImGui::TableSetupColumn("Volume");
        ImGui::TableSetupColumn("Voxels");
        ImGui::TableSetupColumn("CPU ms");
        ImGui::TableSetupColumn("OMP-S ms");
        ImGui::TableSetupColumn("OMP-D ms");
        ImGui::TableSetupColumn("OMP Eff%");
        ImGui::TableSetupColumn("CUDA Kern");
        ImGui::TableSetupColumn("CUDA Tot");
        ImGui::TableSetupColumn("Kern Spd");
        ImGui::TableSetupColumn("Tot Spd");
        ImGui::TableSetupColumn("Parity");
        ImGui::TableHeadersRow();

        for (const auto& r : st.benchRows) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::TextUnformatted(r.operation.c_str());
            ImGui::TableNextColumn(); ImGui::TextUnformatted(r.volumeLabel.c_str());
            ImGui::TableNextColumn(); ImGui::Text("%zu", r.voxelCount);
            ImGui::TableNextColumn(); ImGui::Text("%.3f", r.cpuMs);
            ImGui::TableNextColumn(); ImGui::Text("%.3f", r.ompStaticMs);
            ImGui::TableNextColumn(); ImGui::Text("%.3f", r.ompDynamicMs);
            ImGui::TableNextColumn(); ImGui::Text("%.1f%%", std::max(r.efficiencyOmpStaticPct, r.efficiencyOmpDynamicPct));
            ImGui::TableNextColumn(); ImGui::Text("%.3f", r.cudaKernelMs);
            ImGui::TableNextColumn(); ImGui::Text("%.3f", r.cudaTotalMs);
            ImGui::TableNextColumn(); ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.65f, 1.0f), "%.2fx", r.speedupCudaKernel);
            ImGui::TableNextColumn(); ImGui::Text("%.2fx", r.speedupCudaTotal);
            ImGui::TableNextColumn();
            const bool ok = r.ompStaticMatchesCpu && r.ompDynamicMatchesCpu && (!r.cudaAvailable || r.cudaMatchesCpu);
            ImGui::TextColored(ok ? ImVec4(0.35f, 0.92f, 0.55f, 1.0f) : ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "%s", ok ? "PASS" : "FAIL");
        }
        ImGui::EndTable();
    }
}

void drawExportCenterPage(AppState& st, GLFWwindow* window) {
    ImGui::Text("Export Center & Project Session Persistence");
    ImGui::Separator();

    ImGui::Text("1. 3D Mesh Export (STL & OBJ)");
    ImGui::InputText("STL Path", st.stlPathBuf, sizeof(st.stlPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Export Binary STL")) {
        std::string err;
        if (exportMeshSTL(st.mesh, st.stlPathBuf, err)) {
            st.statusText = std::string("Exported STL: ") + st.stlPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }
    ImGui::InputText("OBJ Path", st.objPathBuf, sizeof(st.objPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Export Wavefront OBJ")) {
        std::string err;
        if (exportMeshOBJ(st.mesh, st.objPathBuf, err)) {
            st.statusText = std::string("Exported OBJ: ") + st.objPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }

    ImGui::Separator();
    ImGui::Text("2. Reports & Visual Capture (PDF, CSV, PNG)");
    ImGui::InputText("PDF Report Path", st.pdfPathBuf, sizeof(st.pdfPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Generate PDF Report")) {
        PdfReportData rd{};
        rd.volume = &st.activeVolume;
        rd.quality = &st.quality;
        rd.stats = &st.stats;
        rd.mesh = &st.mesh;
        rd.gpu = &st.gpuInfo;
        rd.annotations = &st.annotations;
        rd.benchmarks = &st.benchRows;
        rd.threshold = st.segParams.boneThreshold;
        rd.backendSummary = st.lastBackendUsed;
        std::string err;
        if (exportProcessingReportPDF(rd, st.pdfPathBuf, err)) {
            st.statusText = std::string("Generated PDF report: ") + st.pdfPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }

    ImGui::InputText("CSV Benchmark Path", st.csvPathBuf, sizeof(st.csvPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Export Benchmark CSV")) {
        std::string err;
        if (exportBenchmarksCSV(st.benchRows, st.csvPathBuf, err)) {
            st.statusText = std::string("Exported CSV: ") + st.csvPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }

    ImGui::InputText("PNG Screenshot Path", st.pngPathBuf, sizeof(st.pngPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Save PNG Screenshot")) {
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        std::string err;
        if (SkullRenderer::saveFramebufferImage(fbW, fbH, st.pngPathBuf, err)) {
            st.statusText = std::string("Saved PNG: ") + st.pngPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }

    ImGui::Separator();
    ImGui::Text("3. Project Session Save / Load (.svproj)");
    ImGui::InputText("Session Path", st.sessionPathBuf, sizeof(st.sessionPathBuf));
    if (ImGui::Button("Save Project Session")) {
        ProjectSession ps{};
        ps.datasetType = st.rawVolume.sourceType;
        ps.datasetPath = st.rawVolume.sourcePath;
        ps.demoResolution = st.demoResolution;
        ps.downsampleFactor = st.downsampleFactor;
        ps.params = captureSnapshot(st, "Saved session");
        ps.crossX = st.crossX; ps.crossY = st.crossY; ps.crossZ = st.crossZ;
        ps.camYaw = st.camera.yawDeg; ps.camPitch = st.camera.pitchDeg; ps.camDistance = st.camera.distance;
        ps.renderMode = static_cast<int>(st.render.mode);
        ps.surfaceAlpha = st.render.surfaceAlpha;
        ps.vrPreset = static_cast<int>(st.vr.preset);
        ps.vrOpacity = st.vr.opacityScale;
        ps.vrStepSize = st.vr.stepSize;
        ps.annotations = st.annotations;
        std::string err;
        if (saveProjectSession(ps, st.sessionPathBuf, err)) {
            st.statusText = std::string("Saved project session: ") + st.sessionPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }
    ImGui::SameLine();
    if (ImGui::Button("Load Project Session")) {
        ProjectSession ps{};
        std::string err;
        if (loadProjectSession(st.sessionPathBuf, ps, err)) {
            applySnapshotParams(st, ps.params);
            st.crossX = ps.crossX; st.crossY = ps.crossY; st.crossZ = ps.crossZ;
            st.camera.yawDeg = ps.camYaw; st.camera.pitchDeg = ps.camPitch; st.camera.distance = ps.camDistance;
            st.render.mode = static_cast<RenderMode>(std::clamp(ps.renderMode, 0, 3));
            st.render.surfaceAlpha = ps.surfaceAlpha;
            st.vr.preset = static_cast<TransferPreset>(std::clamp(ps.vrPreset, 0, 4));
            st.vr.opacityScale = ps.vrOpacity;
            st.vr.stepSize = ps.vrStepSize;
            st.annotations = ps.annotations;
            st.tfDirty = true;
            runPreprocessingPipeline(st);
            st.statusText = std::string("Loaded project session: ") + st.sessionPathBuf;
            st.log.add(LogLevel::Info, st.statusText);
        } else st.errorText = err;
    }
}

void drawSettingsAboutPage(AppState& st) {
    ImGui::Text("Settings, Processing History, Activity Log & About SkullView 3D Professional Edition");
    ImGui::Separator();

    if (ImGui::BeginTabBar("SettingsTabs")) {
        if (ImGui::BeginTabItem("About & Distribution")) {
            ImGui::TextWrapped(
                "SkullView 3D Professional Edition - GPU-Accelerated 3D Skull Reconstruction & Medical CT Visualization "
                "Using CUDA 12.4, OpenMP, OpenGL 3.3 Core, GLFW, and Dear ImGui.\n"
                "Target Hardware: Windows 11 64-bit | NVIDIA RTX 2050 (4 GB VRAM, CC 8.6) | Intel Core i5 | 8 GB RAM.");
            ImGui::Spacing();
            ImGui::Text("Two-Student RVCE PAGP + CGVR Work Distribution:");
            ImGui::BulletText("Student 1 (PAGP & Imaging Pipeline): DICOM/NIfTI/Image loaders, preprocessing, all 11 CUDA C++ kernels (Median, Gaussian, Histogram, CCL, GPU Marching Cubes + Thrust Prefix-Sum), OpenMP static/dynamic engine, benchmarking & verification.");
            ImGui::BulletText("Student 2 (CGVR & Workstation UI): Indexed reconstruction, Taubin smoothing, mesh simplification, OpenGL 3.3 FBO Blinn-Phong & Transparent shaders, GLSL 3D volume ray-casting, MPR crosshair viewer, measurements, STL/OBJ/PDF exports & 12-section Dear ImGui workstation.");
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.32f, 1.0f), "Medical Safety Disclaimer:");
            ImGui::TextWrapped("Educational academic visualization prototype only. NOT clinically validated and must NOT be used for diagnosis or treatment.");
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Activity Log")) {
            if (ImGui::Button("Clear Log")) st.log.clear();
            auto entries = st.log.snapshot();
            ImGui::BeginChild("LogScroll", ImVec2(0.0f, 0.0f), true);
            for (const auto& e : entries) {
                ImVec4 col = (e.level == LogLevel::Error) ? ImVec4(1.0f, 0.4f, 0.4f, 1.0f)
                           : (e.level == LogLevel::Warning) ? ImVec4(0.95f, 0.78f, 0.35f, 1.0f)
                                                            : ImVec4(0.78f, 0.86f, 0.94f, 1.0f);
                ImGui::TextColored(col, "[%s] %s", e.timestamp.c_str(), e.message.c_str());
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Undo / Redo History")) {
            ImGui::Text("Undo Stack (%zu) | Redo Stack (%zu)", st.undoStack.size(), st.redoStack.size());
            if (ImGui::Button("Undo Last")) triggerUndo(st);
            ImGui::SameLine();
            if (ImGui::Button("Redo Last")) triggerRedo(st);
            for (int i = static_cast<int>(st.undoStack.size()) - 1; i >= 0; --i) {
                ImGui::BulletText("%s (Th=%d, Gauss=%d, Med=%d)",
                                  st.undoStack[static_cast<std::size_t>(i)].description.c_str(),
                                  st.undoStack[static_cast<std::size_t>(i)].boneThreshold,
                                  st.undoStack[static_cast<std::size_t>(i)].enableGaussian ? 1 : 0,
                                  st.undoStack[static_cast<std::size_t>(i)].enableMedian ? 1 : 0);
            }
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

} // namespace

int runSkullViewGUI(const AppLaunchOptions& options) {
    if (!glfwInit()) {
        std::fprintf(stderr, "GLFW initialization failed.\n");
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    if (!options.autoScreenshotDir.empty()) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }

    GLFWwindow* window = glfwCreateWindow(1540, 900,
                                          "SkullView 3D Professional Edition - CUDA / OpenMP / OpenGL Medical CT Workstation",
                                          nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "Failed to create OpenGL 3.3 GLFW window.\n");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    AppState st;
    st.gpuInfo = queryCudaDevice();
    refreshVramStats(st);
    st.ompThreads = getOpenMPMaxThreads();
    st.backend = st.gpuInfo.available ? ComputeBackend::CUDA : ComputeBackend::OpenMP;
    st.useGpuMarchingCubes = st.gpuInfo.available;
    st.segParams.boneThreshold = std::clamp(options.initialThreshold, 0, 255);
    st.log.add(LogLevel::Info, "Started SkullView 3D Professional Edition on " + st.gpuInfo.name);

    std::string initErr;
    if (!st.renderer.init(options.shaderDir, initErr)) {
        std::fprintf(stderr, "Renderer init failed: %s\n", initErr.c_str());
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    applyMedicalDarkTheme();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    if (options.hasInitialVolume && options.initialVolume.valid()) {
        Volume v = options.initialVolume;
        addAndActivateDataset(st, std::move(v));
    } else {
        addAndActivateDataset(st, makeSkullPhantom(SkullPhantomCase::Normal, 112), "Anatomical Skull Phantom (112^3)");
    }

    // Add one educational sample measurement in screenshot mode so measurement UI & overlays are demonstrated cleanly.
    if (!options.autoScreenshotDir.empty()) {
        st.benchRows = runVolumeBenchmarks(st.activeVolume,
                                           static_cast<std::uint8_t>(st.segParams.boneThreshold),
                                           st.ompThreads, 3);
        const float cx = st.activeVolume.width * 0.5f;
        const float cy = st.activeVolume.height * 0.5f;
        const float cz = st.activeVolume.depth * 0.5f;
        st.annotations.distances.push_back({"Biparietal Width", {st.activeVolume.width * 0.20f, cy, cz}, {st.activeVolume.width * 0.80f, cy, cz}});
        st.annotations.markers.push_back({"Cranial Vault", "Synthetic educational landmark", {cx, st.activeVolume.height * 0.18f, cz}, {0.28f, 0.85f, 0.92f}});
    }

    auto renderOneFrame = [&]() {
        glfwPollEvents();
        pollAsyncJobs(st);

        if (st.camera.autoRotate) {
            st.camera.yawDeg += 0.35f;
            if (st.camera.yawDeg > 180.0f) st.camera.yawDeg -= 360.0f;
        }

        if (!io.WantTextInput) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) glfwSetWindowShouldClose(window, 1);
            if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) {
                st.crossZ = std::min(std::max(0, st.activeVolume.depth - 1), st.crossZ + 1);
                st.mprDirty = true;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) {
                st.crossZ = std::max(0, st.crossZ - 1);
                st.mprDirty = true;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_RightBracket)) {
                st.segParams.boneThreshold = std::min(255, st.segParams.boneThreshold + 5);
                runSegmentationAndMesh(st, st.liveRebuild3D, true);
            }
            if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket)) {
                st.segParams.boneThreshold = std::max(0, st.segParams.boneThreshold - 5);
                runSegmentationAndMesh(st, st.liveRebuild3D, true);
            }
            if (ImGui::IsKeyPressed(ImGuiKey_R)) st.camera.reset();
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->Pos);
        ImGui::SetNextWindowSize(vp->Size);
        ImGuiWindowFlags rootFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

        ImGui::Begin("SkullViewProRoot", nullptr, rootFlags);
        drawTopToolbar(st, window);

        if (st.showLeftSidebar) {
            drawLeftSidebar(st);
            ImGui::SameLine();
        }

        const float rightReserve = st.showRightPanel ? 258.0f : 0.0f;
        ImGui::BeginChild("CentralWorkspace", ImVec2(-rightReserve, -34.0f), false);
        switch (st.activeTab) {
            case NavTab::Dashboard:        drawDashboardPage(st); break;
            case NavTab::DatasetManager:   drawDatasetManagerPage(st, window); break;
            case NavTab::SliceViewer:      drawSliceViewerPage(st); break;
            case NavTab::MPR:              drawMprPage(st); break;
            case NavTab::Preprocessing:    drawPreprocessingPage(st); break;
            case NavTab::Segmentation:     drawSegmentationPage(st); break;
            case NavTab::Reconstruction3D: drawReconstructionPage(st); break;
            case NavTab::VolumeRendering:  drawVolumeRenderingPage(st); break;
            case NavTab::Measurements:     drawMeasurementsPage(st); break;
            case NavTab::Benchmark:        drawBenchmarkPage(st); break;
            case NavTab::ExportCenter:     drawExportCenterPage(st, window); break;
            case NavTab::SettingsAbout:    drawSettingsAboutPage(st); break;
        }
        ImGui::EndChild();

        if (st.showRightPanel) {
            ImGui::SameLine();
            drawRightPropertiesPanel(st);
        }

        // Bottom status bar with async progress indicator
        ImGui::Separator();
        if (st.bgBusy.load()) {
            std::string lbl;
            {
                std::lock_guard<std::mutex> lk(st.bgMsgMutex);
                lbl = st.bgLabel;
            }
            ImGui::ProgressBar(st.bgProgress.load(), ImVec2(240.0f, 18.0f), lbl.c_str());
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.95f, 1.0f), "%s", lbl.c_str());
        } else if (!st.errorText.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.38f, 1.0f), "Error: %s", st.errorText.c_str());
        } else {
            ImGui::TextDisabled("%s", st.statusText.c_str());
        }

        ImGui::End();
        ImGui::Render();

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        glViewport(0, 0, fbW, fbH);
        glClearColor(0.055f, 0.072f, 0.102f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    };

    if (!options.autoScreenshotDir.empty()) {
        struct ShotSpec { NavTab tab; const char* fname; bool compare3D; };
        const ShotSpec shots[] = {
            {NavTab::Dashboard,        "01_dashboard.png",               false},
            {NavTab::MPR,              "02_mpr_views.png",               false},
            {NavTab::Reconstruction3D, "03_gpu_marching_cubes_3d.png",   false},
            {NavTab::Reconstruction3D, "03b_before_after_comparison.png", true},
            {NavTab::VolumeRendering,  "04_volume_raycasting.png",       false},
            {NavTab::Measurements,     "05_measurements_annotations.png",false},
            {NavTab::Benchmark,        "06_gpu_benchmarking.png",        false}
        };
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        for (const auto& shot : shots) {
            st.activeTab = shot.tab;
            if (shot.compare3D != st.compareBeforeAfter3D) {
                st.compareBeforeAfter3D = shot.compare3D;
                if (st.compareBeforeAfter3D) rebuildMeshOnly(st);
            }
            renderOneFrame();
            renderOneFrame();
            std::string err;
            const std::string fullPath = (std::filesystem::u8path(options.autoScreenshotDir) / shot.fname).u8string();
            if (!SkullRenderer::saveFramebufferImage(fbW, fbH, fullPath, err)) {
                std::fprintf(stderr, "Screenshot error: %s\n", err.c_str());
            } else {
                std::printf("Captured screenshot: %s (%dx%d)\n", fullPath.c_str(), fbW, fbH);
            }
        }
    } else {
        while (!glfwWindowShouldClose(window)) {
            renderOneFrame();
        }
    }

    if (st.bgBenchFuture.valid()) st.bgBenchFuture.wait();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    st.renderer.shutdown();
    st.cudaSession.release();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

} // namespace skullview
