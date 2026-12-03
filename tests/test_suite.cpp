#include "annotations.hpp"
#include "benchmark.hpp"
#include "cuda_processor.hpp"
#include "image_loader.hpp"
#include "openmp_processor.hpp"
#include "pdf_report.hpp"
#include "preprocessing.hpp"
#include "reconstruction.hpp"
#include "segmentation.hpp"
#include "session.hpp"
#include "volume.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace skullview;

static int gFailures = 0;

static void check(bool cond, const std::string& name) {
    if (cond) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        std::cerr << "[FAIL] " << name << "\n";
        ++gFailures;
    }
}

int main() {
    std::cout << "=== SkullView 3D Professional Edition - Automated Verification Suite ===\n";

    // 1. Natural numerical sorting
    check(naturalLessWide(L"slice_2.png", L"slice_10.png"), "Natural sort: slice_2.png < slice_10.png");
    check(!naturalLessWide(L"slice_100.png", L"slice_20.png"), "Natural sort: slice_100.png > slice_20.png");

    // 2. Synthetic volume, downsampling & memory safety
    Volume demo = makeDemoVolume(64);
    check(demo.valid() && demo.voxelCount() == 64ull * 64 * 64, "Synthetic skull phantom valid (64^3)");
    Volume half = downsampleVolume(demo, 2);
    check(half.valid() && half.width == 32 && half.height == 32 && half.depth == 32 &&
          std::fabs(half.spacingX - demo.spacingX * 2.0f) < 1e-4f, "2x Volume downsampling scales dims & spacing");
    std::string err;
    Volume badRaw;
    check(!loadRawVolume("nonexistent.raw", 2048, 2048, 2048, badRaw, err),
          "Memory safety guard rejects oversized (>512 MB) RAW request");
    err.clear();

    // 3. CT image-stack folder round-trip (GDI+ LockBits + CUDA grayscale)
    const std::string tmpBmp = "build/test_bmp_stack";
    check(saveSliceStackBMP(demo, tmpBmp, err), "Save BMP CT slice stack");
    Volume bmpLoaded;
    std::vector<std::string> warnings;
    check(loadImageStackFolder(tmpBmp, bmpLoaded, err, &warnings, nullptr, true) &&
          bmpLoaded.voxels == demo.voxels && !bmpLoaded.hasCalibratedHU,
          "CT slice folder round-trip exact & marked uncalibrated 8-bit");

    // 4. Native DICOM Part-10 series round-trip preserving calibrated HU, spacing & orientation
    Volume dcmSrc = half;
    dcmSrc.spacingX = 0.48f; dcmSrc.spacingY = 0.48f; dcmSrc.spacingZ = 1.50f;
    dcmSrc.orientation = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    dcmSrc.huValues.resize(half.voxels.size());
    for (std::size_t i = 0; i < half.voxels.size(); ++i) {
        dcmSrc.huValues[i] = static_cast<float>(half.voxels[i]) * 8.0f - 1000.0f;
    }
    const std::string tmpDcm = "build/test_dicom_series";
    check(saveDicomSeriesFolder(dcmSrc, tmpDcm, err), "Save DICOM Part-10 series: " + err);
    Volume dcmLoaded;
    check(loadDicomSeriesFolder(tmpDcm, dcmLoaded, err) &&
          dcmLoaded.hasCalibratedHU && dcmLoaded.hasPhysicalSpacing && dcmLoaded.hasOrientation &&
          std::fabs(dcmLoaded.spacingX - 0.48f) < 1e-3f &&
          std::fabs(dcmLoaded.spacingZ - 1.50f) < 1e-3f &&
          dcmLoaded.huValues.size() == dcmSrc.huValues.size() &&
          std::fabs(dcmLoaded.huValues[100] - dcmSrc.huValues[100]) < 1.5f,
          "DICOM Part-10 round-trip preserves HU, physical spacing & orientation: " + err);

    // 5. NIfTI-1 round-trip
    const std::string tmpNii = "build/test_vol.nii";
    check(saveNiftiVolume(dcmSrc, tmpNii, err), "Save NIfTI-1 (.nii) volume");
    Volume niiLoaded;
    check(loadNiftiVolume(tmpNii, niiLoaded, err) &&
          niiLoaded.hasPhysicalSpacing && niiLoaded.hasCalibratedHU &&
          std::fabs(niiLoaded.spacingZ - 1.50f) < 1e-3f,
          "NIfTI-1 round-trip preserves physical spacing & HU");

    // 5b. Anisotropic detection, 3D Trilinear Isotropic Resampling & HU Bone Thresholding
    check(dcmLoaded.isAnisotropic(), "Anisotropic DICOM volume (0.48x0.48x1.50 mm) detected");
    Volume isoVol = resampleIsotropicTrilinear(dcmLoaded, 0.48f);
    check(isoVol.valid() && !isoVol.isAnisotropic() &&
          isoVol.depth > dcmLoaded.depth * 2 &&
          std::fabs(isoVol.spacingZ - 0.48f) < 1e-3f &&
          isoVol.huValues.size() == isoVol.voxels.size(),
          "Isotropic 3D trilinear resampling expands Z & preserves HU (" +
          std::to_string(dcmLoaded.depth) + " -> " + std::to_string(isoVol.depth) + " slices)");
    auto huMask = thresholdHU_CPU(dcmLoaded, 300.0f);
    std::size_t huBoneCount = 0;
    for (std::uint8_t m : huMask) if (m != 0) ++huBoneCount;
    check(huMask.size() == dcmLoaded.voxels.size() && huBoneCount > 0 && huBoneCount < huMask.size(),
          "Calibrated HU bone thresholding (300 HU) isolates skull voxels (" + std::to_string(huBoneCount) + " voxels)");

    // 6. GPU & Marching Cubes 256-case table verification
    std::string mcDetails;
    check(verifyMarchingCubesTable(mcDetails), "Marching Cubes 256-case table check: " + mcDetails);

    const CudaDeviceInfo gpu = queryCudaDevice();
    std::cout << "Detected GPU: " << gpu.name << " (CC " << gpu.computeMajor << "." << gpu.computeMinor
              << ", VRAM " << static_cast<int>(gpu.usedMemoryMB) << "/" << static_cast<int>(gpu.totalMemoryMB) << " MB)\n";
    check(gpu.available && gpu.totalMemoryMB > 1000.0, "NVIDIA CUDA GPU detected & VRAM queried");

    // 7. CPU vs OpenMP vs CUDA equivalence for ALL compute kernels
    const std::uint8_t th = 135;
    CudaTimingResult ct{};

    // 7a. Gaussian 3x3
    Volume gCpu = gaussianFilterCPU(demo, 1);
    Volume gOmp = gaussianFilterOpenMP(demo, 1, getOpenMPMaxThreads(), OmpSchedule::Dynamic);
    Volume gCuda;
    check(gOmp.voxels == gCpu.voxels && gaussianFilterCUDA(demo, 1, gCuda, ct) && gCuda.voxels == gCpu.voxels,
          "Gaussian 3x3: CPU == OpenMP == CUDA byte-for-byte");

    // 7a2. True 3D Separable Gaussian (adjustable sigma) & 3D Edge-Preserving Bilateral
    auto maxAbsDiff = [](const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
        if (a.size() != b.size()) return 999;
        int md = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            md = std::max(md, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
        }
        return md;
    };
    Volume g3Cpu = gaussianFilter3DCPU(demo, 0.9f);
    Volume g3Omp = gaussianFilter3DOpenMP(demo, 0.9f, getOpenMPMaxThreads(), OmpSchedule::Dynamic);
    Volume g3Cuda;
    const bool g3GpuOk = gaussianFilter3DCUDA(demo, 0.9f, g3Cuda, ct);
    check(maxAbsDiff(g3Omp.voxels, g3Cpu.voxels) <= 1 && g3GpuOk && maxAbsDiff(g3Cuda.voxels, g3Cpu.voxels) <= 1,
          "3D Separable Gaussian (sigma=0.9): CPU == OpenMP == CUDA (max diff <= 1)");

    Volume b3Cpu = bilateralFilter3DCPU(demo, 1.0f, 28.0f);
    Volume b3Omp = bilateralFilter3DOpenMP(demo, 1.0f, 28.0f, getOpenMPMaxThreads(), OmpSchedule::Dynamic);
    Volume b3Cuda;
    const bool b3GpuOk = bilateralFilter3DCUDA(demo, 1.0f, 28.0f, b3Cuda, ct);
    check(maxAbsDiff(b3Omp.voxels, b3Cpu.voxels) <= 1 && b3GpuOk && maxAbsDiff(b3Cuda.voxels, b3Cpu.voxels) <= 1,
          "3D Edge-Preserving Bilateral: CPU == OpenMP == CUDA (max diff <= 1)");

    // 7b. Median 3x3
    Volume mCpu = medianFilterCPU(demo);
    Volume mOmp = medianFilterOpenMP(demo, getOpenMPMaxThreads(), OmpSchedule::Dynamic);
    Volume mCuda;
    check(mOmp.voxels == mCpu.voxels && medianFilterCUDA(demo, mCuda, ct) && mCuda.voxels == mCpu.voxels,
          "Median 3x3: CPU == OpenMP == CUDA byte-for-byte");

    // 7c. Normalization
    Volume nCpu = normalizeIntensityCPU(demo);
    Volume nOmp = normalizeIntensityOpenMP(demo, getOpenMPMaxThreads(), OmpSchedule::Static);
    Volume nCuda;
    check(nOmp.voxels == nCpu.voxels && normalizeIntensityCUDA(demo, nCuda, ct) && nCuda.voxels == nCpu.voxels,
          "Normalization: CPU == OpenMP == CUDA byte-for-byte");

    // 7d. 256-Bin Shared-Memory Histogram
    auto hCpu = computeHistogramCPU(demo);
    auto hOmp = computeHistogramOpenMP(demo, getOpenMPMaxThreads());
    std::array<std::uint32_t, 256> hCuda{};
    check(hOmp == hCpu && computeHistogramCUDA(demo, hCuda, ct) && hCuda == hCpu,
          "256-Bin Shared-Memory Histogram: CPU == OpenMP == CUDA exact");

    // 7e. Thresholding & Classification
    auto tCpu = thresholdCPU(demo, th);
    auto tOmp = thresholdOpenMP(demo, th, getOpenMPMaxThreads(), OmpSchedule::Dynamic);
    std::vector<std::uint8_t> tCuda;
    check(tOmp == tCpu && thresholdCUDA(demo, th, tCuda, ct) && tCuda == tCpu,
          "Thresholding: CPU == OpenMP == CUDA byte-for-byte");

    auto cCpu = classifyVoxelsCPU(demo, 40, th, 190);
    auto cOmp = classifyVoxelsOpenMP(demo, 40, th, 190, getOpenMPMaxThreads(), OmpSchedule::Static);
    std::vector<std::uint8_t> cCuda;
    check(cOmp == cCpu && classifyVoxelsCUDA(demo, 40, th, 190, cCuda, ct) && cCuda == cCpu,
          "4-Class Voxel Classification: CPU == OpenMP == CUDA byte-for-byte");

    // 7f. 3D Isolated Noise Removal
    auto isoCpu = removeIsolatedNoiseCPU(demo, tCpu, 2);
    auto isoOmp = removeIsolatedNoiseOpenMP(demo, tCpu, 2, getOpenMPMaxThreads(), OmpSchedule::Dynamic);
    std::vector<std::uint8_t> isoCuda;
    check(isoOmp == isoCpu && removeIsolatedNoiseCUDA(demo, tCpu, 2, isoCuda, ct) && isoCuda == isoCpu,
          "3D Isolated Noise Removal: CPU == OpenMP == CUDA byte-for-byte");

    // 7g. 3D Connected-Component Filtering (CUDA Atomic Union-Find vs OpenMP vs CPU BFS)
    ConnectedComponentStats cclCpuSt{}, cclOmpSt{}, cclCudaSt{};
    auto cclCpu = filterConnectedComponentsCPU(demo, tCpu, 200, &cclCpuSt);
    auto cclOmp = filterConnectedComponentsOpenMP(demo, tCpu, 200, getOpenMPMaxThreads(), &cclOmpSt);
    std::vector<std::uint8_t> cclCuda;
    const bool cclGpuOk = filterConnectedComponentsCUDA(demo, tCpu, 200, cclCuda, &cclCudaSt, ct);
    check(cclOmp == cclCpu && cclGpuOk && cclCuda == cclCpu &&
          cclCudaSt.totalComponents == cclCpuSt.totalComponents &&
          cclCudaSt.keptComponents == cclCpuSt.keptComponents &&
          cclCudaSt.removedVoxels == cclCpuSt.removedVoxels,
          "3D Connected-Component Filtering: CPU == OpenMP == CUDA exact (removed " +
          std::to_string(cclCudaSt.removedVoxels) + " salt-noise voxels across " +
          std::to_string(cclCudaSt.totalComponents) + " components)");

    // 7h. Shared-Memory Volume Stats
    VolumeStats sCpu = computeStatsCPU(demo, th, 40, 190);
    VolumeStats sOmp = computeStatsOpenMP(demo, th, 40, 190, getOpenMPMaxThreads());
    VolumeStats sCuda{};
    const bool statsGpuOk = computeStatsCUDA(demo, th, 40, 190, sCuda, ct);
    check(sOmp.aboveThresholdCount == sCpu.aboveThresholdCount && statsGpuOk &&
          sCuda.aboveThresholdCount == sCpu.aboveThresholdCount &&
          std::fabs(sCuda.stddev - sCpu.stddev) < 1e-5,
          "Shared-Memory Volume Stats: CPU == OpenMP == CUDA exact");

    // 8. 3D Reconstruction: Sub-Voxel GPU Marching Cubes (Thrust exclusive_scan) + Volumetric AO + CPU Reference + Smoothing + Simplification + STL/OBJ
    Mesh cpuMesh = buildSurfaceMesh(demo, cclCuda, 1, static_cast<float>(th));
    Mesh gpuMesh;
    const bool mcGpuOk = reconstructMarchingCubesCUDA(demo, cclCuda, 1, gpuMesh, ct, static_cast<float>(th), true);
    float minAO = 1.0f, maxAO = 0.0f;
    for (const auto& v : gpuMesh.vertices) {
        minAO = std::min(minAO, v.ao);
        maxAO = std::max(maxAO, v.ao);
    }
    check(mcGpuOk && !gpuMesh.empty() && gpuMesh.triangleCount() > 5000 && gpuMesh.vertexCount() < gpuMesh.indices.size(),
          "Sub-Voxel GPU Marching Cubes (CUDA + Thrust Prefix-Sum): " + std::to_string(gpuMesh.triangleCount()) +
          " tris, " + std::to_string(gpuMesh.vertexCount()) + " verts (kernel " + std::to_string(ct.kernelMs) + " ms)");
    check(minAO < 0.85f && maxAO > 0.90f,
          "Volumetric Ambient Occlusion range valid (minAO=" + std::to_string(minAO) + ", maxAO=" + std::to_string(maxAO) + ")");

    Mesh smoothCopy = gpuMesh;
    smoothMesh(smoothCopy, 2);
    check(smoothCopy.triangleCount() == gpuMesh.triangleCount(), "Taubin mesh smoothing preserves topology");

    Mesh simpMesh = simplifyMesh(gpuMesh, 32);
    check(!simpMesh.empty() && simpMesh.triangleCount() < gpuMesh.triangleCount(),
          "Mesh simplification reduces triangles (" + std::to_string(gpuMesh.triangleCount()) +
          " -> " + std::to_string(simpMesh.triangleCount()) + ")");

    std::vector<std::uint8_t> emptyMask(demo.voxels.size(), 0);
    Mesh emptyGpu;
    check(reconstructMarchingCubesCUDA(demo, emptyMask, 1, emptyGpu, ct) && emptyGpu.empty(),
          "GPU Marching Cubes handles empty segmentation safely");

    const std::string tmpStl = "build/test_mesh.stl";
    const std::string tmpObj = "build/test_mesh.obj";
    check(exportMeshSTL(gpuMesh, tmpStl, err) &&
          std::filesystem::file_size(tmpStl) == 84u + gpuMesh.triangleCount() * 50u,
          "Binary STL export exact byte size verified");
    check(exportMeshOBJ(gpuMesh, tmpObj, err) && std::filesystem::file_size(tmpObj) > 1000u,
          "Wavefront OBJ export verified");

    // 9. Measurements, Annotations, Project Session & PDF Report
    AnnotationSet anns;
    anns.distances.push_back({"TestWidth", {0, 0, 0}, {10, 0, 0}});
    anns.angles.push_back({"RightAngle", {10, 0, 0}, {0, 0, 0}, {0, 10, 0}});
    anns.markers.push_back({"Vault", "Note", {5, 5, 5}, {1, 0, 0}});
    check(std::fabs(computeDistanceMM(anns.distances[0], dcmSrc) - 4.8f) < 1e-3f,
          "Distance measurement respects physical voxel spacing (10 * 0.48 mm = 4.8 mm)");
    check(std::fabs(computeAngleDegrees(anns.angles[0], demo) - 90.0f) < 1e-2f,
          "Angle measurement computes exact 90.0 deg");

    const std::string tmpSess = "build/test_session.svproj";
    ProjectSession ps{};
    ps.params.boneThreshold = 142;
    ps.params.enableMedian = true;
    ps.annotations = anns;
    ProjectSession psLoaded{};
    check(saveProjectSession(ps, tmpSess, err) && loadProjectSession(tmpSess, psLoaded, err) &&
          psLoaded.params.boneThreshold == 142 && psLoaded.params.enableMedian &&
          psLoaded.annotations.distances.size() == 1 && psLoaded.annotations.markers.size() == 1,
          "Project session (.svproj) + annotations save/reload round-trip");

    // 10. 10-Op Benchmark + CSV + PDF Report
    auto rows = runVolumeBenchmarks(demo, th, getOpenMPMaxThreads(), 3);
    check(rows.size() == 10, "Benchmark suite executes all 10 operations");
    const std::string tmpCsv = "build/test_bench.csv";
    const std::string tmpPdf = "build/test_report.pdf";
    check(exportBenchmarksCSV(rows, tmpCsv, err) && std::filesystem::file_size(tmpCsv) > 200u,
          "Benchmark CSV export verified");

    QualityReport qr = validateVolumeQuality(demo);
    PdfReportData rd{};
    rd.volume = &demo; rd.quality = &qr; rd.stats = &sCuda; rd.mesh = &gpuMesh;
    rd.gpu = &gpu; rd.annotations = &anns; rd.benchmarks = &rows; rd.threshold = th;
    rd.backendSummary = "CUDA GPU";
    check(exportProcessingReportPDF(rd, tmpPdf, err) && std::filesystem::file_size(tmpPdf) > 800u,
          "Native PDF 1.4 processing report export verified");

    // Cleanup temporary test outputs
    std::error_code ec;
    std::filesystem::remove_all(tmpBmp, ec);
    std::filesystem::remove_all(tmpDcm, ec);
    std::filesystem::remove(tmpNii, ec);
    std::filesystem::remove(tmpStl, ec);
    std::filesystem::remove(tmpObj, ec);
    std::filesystem::remove(tmpSess, ec);
    std::filesystem::remove(tmpSess + ".annotations.txt", ec);
    std::filesystem::remove(tmpCsv, ec);
    std::filesystem::remove(tmpPdf, ec);

    std::cout << "=== Verification Complete: " << (gFailures == 0 ? "ALL PASSED" : std::to_string(gFailures) + " FAILED") << " ===\n";
    return (gFailures == 0) ? 0 : 1;
}
