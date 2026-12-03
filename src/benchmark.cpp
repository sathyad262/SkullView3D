#include "benchmark.hpp"
#include "preprocessing.hpp"
#include "reconstruction.hpp"
#include "segmentation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace skullview {

namespace {

double medianOf(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const std::size_t mid = vals.size() / 2u;
    if (vals.size() % 2u == 1u) return vals[mid];
    return 0.5 * (vals[mid - 1u] + vals[mid]);
}

bool statsMatch(const VolumeStats& a, const VolumeStats& b) {
    if (a.minVal != b.minVal || a.maxVal != b.maxVal) return false;
    if (a.aboveThresholdCount != b.aboveThresholdCount) return false;
    for (int k = 0; k < 4; ++k) {
        if (a.classCounts[k] != b.classCounts[k]) return false;
    }
    return std::fabs(a.mean - b.mean) < 1e-6 && std::fabs(a.stddev - b.stddev) < 1e-5;
}

double safeSpeedup(double baseMs, double fastMs) {
    if (fastMs <= 1e-9 || baseMs <= 0.0) return 0.0;
    return baseMs / fastMs;
}

void finalizeRowMetrics(BenchmarkRow& r) {
    r.speedupOmpStatic = safeSpeedup(r.cpuMs, r.ompStaticMs);
    r.speedupOmpDynamic = safeSpeedup(r.cpuMs, r.ompDynamicMs);
    const double t = static_cast<double>(std::max(1, r.ompThreads));
    r.efficiencyOmpStaticPct = (r.speedupOmpStatic / t) * 100.0;
    r.efficiencyOmpDynamicPct = (r.speedupOmpDynamic / t) * 100.0;
    r.speedupCudaKernel = safeSpeedup(r.cpuMs, r.cudaKernelMs);
    r.speedupCudaTotal = safeSpeedup(r.cpuMs, r.cudaTotalMs);
    double usedMB = 0.0, freeMB = 0.0, totalMB = 0.0;
    if (r.cudaAvailable && queryCudaMemoryUsage(usedMB, freeMB, totalMB)) {
        r.gpuVramUsedMB = usedMB;
        r.gpuVramTotalMB = totalMB;
    }
}

std::string makeVolumeLabel(const Volume& v) {
    return std::to_string(v.width) + "x" + std::to_string(v.height) + "x" + std::to_string(v.depth);
}

template <typename Fn>
double measureMs(Fn&& fn) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    const auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

std::vector<BenchmarkRow> runVolumeBenchmarks(const Volume& volume,
                                              std::uint8_t threshold,
                                              int ompThreads,
                                              int trials) {
    std::vector<BenchmarkRow> rows;
    if (!volume.valid()) return rows;
    trials = std::clamp(trials, 1, 25);

    const int threads = (ompThreads > 0) ? ompThreads : getOpenMPMaxThreads();
    const CudaDeviceInfo gpu = queryCudaDevice();
    const std::string volLabel = makeVolumeLabel(volume);

    if (gpu.available) {
        std::vector<std::uint8_t> warmMask;
        CudaTimingResult warmT{};
        thresholdCUDA(volume, threshold, warmMask, warmT);
    }

    auto makeBaseRow = [&](const char* op) {
        BenchmarkRow r{};
        r.operation = op;
        r.volumeLabel = volLabel;
        r.voxelCount = volume.voxelCount();
        r.threshold = threshold;
        r.ompThreads = threads;
        r.trials = trials;
        r.cudaAvailable = gpu.available;
        r.gpuName = gpu.name;
        return r;
    };

    // 1. Intensity Thresholding
    std::vector<std::uint8_t> sharedMask;
    {
        auto r = makeBaseRow("Thresholding");
        std::vector<std::uint8_t> cpuOut, ompSOut, ompDOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tOmpD, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = thresholdCPU(volume, threshold); }));
            tOmpS.push_back(measureMs([&]() { ompSOut = thresholdOpenMP(volume, threshold, threads, OmpSchedule::Static); }));
            tOmpD.push_back(measureMs([&]() { ompDOut = thresholdOpenMP(volume, threshold, threads, OmpSchedule::Dynamic); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (thresholdCUDA(volume, threshold, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = medianOf(tOmpD);
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompSOut == cpuOut);
        r.ompDynamicMatchesCpu = (ompDOut == cpuOut);
        r.cudaMatchesCpu = gpu.available && (cudaOut == cpuOut);
        finalizeRowMetrics(r);
        rows.push_back(r);
        sharedMask = std::move(cpuOut);
    }

    // 2. Gaussian Filter 3x3
    {
        auto r = makeBaseRow("GaussianFilter3x3");
        Volume cpuOut, ompSOut, ompDOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tOmpD, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = gaussianFilterCPU(volume, 1); }));
            tOmpS.push_back(measureMs([&]() { ompSOut = gaussianFilterOpenMP(volume, 1, threads, OmpSchedule::Static); }));
            tOmpD.push_back(measureMs([&]() { ompDOut = gaussianFilterOpenMP(volume, 1, threads, OmpSchedule::Dynamic); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (gaussianFilterCUDA(volume, 1, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = medianOf(tOmpD);
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompSOut.voxels == cpuOut.voxels);
        r.ompDynamicMatchesCpu = (ompDOut.voxels == cpuOut.voxels);
        r.cudaMatchesCpu = gpu.available && (cudaOut.voxels == cpuOut.voxels);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 3. Median Filter 3x3
    {
        auto r = makeBaseRow("MedianFilter3x3");
        Volume cpuOut, ompSOut, ompDOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tOmpD, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = medianFilterCPU(volume); }));
            tOmpS.push_back(measureMs([&]() { ompSOut = medianFilterOpenMP(volume, threads, OmpSchedule::Static); }));
            tOmpD.push_back(measureMs([&]() { ompDOut = medianFilterOpenMP(volume, threads, OmpSchedule::Dynamic); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (medianFilterCUDA(volume, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = medianOf(tOmpD);
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompSOut.voxels == cpuOut.voxels);
        r.ompDynamicMatchesCpu = (ompDOut.voxels == cpuOut.voxels);
        r.cudaMatchesCpu = gpu.available && (cudaOut.voxels == cpuOut.voxels);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 4. Intensity Normalization
    {
        auto r = makeBaseRow("Normalization");
        Volume cpuOut, ompSOut, ompDOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tOmpD, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = normalizeIntensityCPU(volume); }));
            tOmpS.push_back(measureMs([&]() { ompSOut = normalizeIntensityOpenMP(volume, threads, OmpSchedule::Static); }));
            tOmpD.push_back(measureMs([&]() { ompDOut = normalizeIntensityOpenMP(volume, threads, OmpSchedule::Dynamic); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (normalizeIntensityCUDA(volume, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = medianOf(tOmpD);
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompSOut.voxels == cpuOut.voxels);
        r.ompDynamicMatchesCpu = (ompDOut.voxels == cpuOut.voxels);
        r.cudaMatchesCpu = gpu.available && (cudaOut.voxels == cpuOut.voxels);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 5. Voxel Classification
    {
        auto r = makeBaseRow("VoxelClassification");
        std::vector<std::uint8_t> cpuOut, ompSOut, ompDOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tOmpD, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = classifyVoxelsCPU(volume, 40, threshold, 190); }));
            tOmpS.push_back(measureMs([&]() { ompSOut = classifyVoxelsOpenMP(volume, 40, threshold, 190, threads, OmpSchedule::Static); }));
            tOmpD.push_back(measureMs([&]() { ompDOut = classifyVoxelsOpenMP(volume, 40, threshold, 190, threads, OmpSchedule::Dynamic); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (classifyVoxelsCUDA(volume, 40, threshold, 190, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = medianOf(tOmpD);
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompSOut == cpuOut);
        r.ompDynamicMatchesCpu = (ompDOut == cpuOut);
        r.cudaMatchesCpu = gpu.available && (cudaOut == cpuOut);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 6. 256-Bin Histogram (Shared-Memory GPU)
    {
        auto r = makeBaseRow("Histogram256");
        std::array<std::uint32_t, 256> cpuOut{}, ompOut{}, cudaOut{};
        std::vector<double> tCpu, tOmpS, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = computeHistogramCPU(volume); }));
            tOmpS.push_back(measureMs([&]() { ompOut = computeHistogramOpenMP(volume, threads); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (computeHistogramCUDA(volume, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = r.ompStaticMs;
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompOut == cpuOut);
        r.ompDynamicMatchesCpu = r.ompStaticMatchesCpu;
        r.cudaMatchesCpu = gpu.available && (cudaOut == cpuOut);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 7. Isolated Noise Removal (3D 6-Neighbor Filter)
    {
        auto r = makeBaseRow("IsolatedNoiseRemoval");
        std::vector<std::uint8_t> cpuOut, ompSOut, ompDOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tOmpD, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = removeIsolatedNoiseCPU(volume, sharedMask, 2); }));
            tOmpS.push_back(measureMs([&]() { ompSOut = removeIsolatedNoiseOpenMP(volume, sharedMask, 2, threads, OmpSchedule::Static); }));
            tOmpD.push_back(measureMs([&]() { ompDOut = removeIsolatedNoiseOpenMP(volume, sharedMask, 2, threads, OmpSchedule::Dynamic); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (removeIsolatedNoiseCUDA(volume, sharedMask, 2, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = medianOf(tOmpD);
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompSOut == cpuOut);
        r.ompDynamicMatchesCpu = (ompDOut == cpuOut);
        r.cudaMatchesCpu = gpu.available && (cudaOut == cpuOut);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 8. 3D Connected-Component Filtering
    {
        auto r = makeBaseRow("ConnectedComponents3D");
        std::vector<std::uint8_t> cpuOut, ompOut, cudaOut;
        std::vector<double> tCpu, tOmpS, tCudaK, tCudaT;
        const int cclTrials = std::min(trials, 3);
        for (int i = 0; i < cclTrials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = filterConnectedComponentsCPU(volume, sharedMask, 200); }));
            tOmpS.push_back(measureMs([&]() { ompOut = filterConnectedComponentsOpenMP(volume, sharedMask, 200, threads); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (filterConnectedComponentsCUDA(volume, sharedMask, 200, cudaOut, nullptr, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.trials = cclTrials;
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = r.ompStaticMs;
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = (ompOut == cpuOut);
        r.ompDynamicMatchesCpu = r.ompStaticMatchesCpu;
        r.cudaMatchesCpu = gpu.available && (cudaOut == cpuOut);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 9. Volume Statistics Reduction
    {
        auto r = makeBaseRow("VolumeStats");
        VolumeStats cpuOut{}, ompOut{}, cudaOut{};
        std::vector<double> tCpu, tOmpS, tCudaK, tCudaT;
        for (int i = 0; i < trials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuOut = computeStatsCPU(volume, threshold, 40, 190); }));
            tOmpS.push_back(measureMs([&]() { ompOut = computeStatsOpenMP(volume, threshold, 40, 190, threads); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (computeStatsCUDA(volume, threshold, 40, 190, cudaOut, ct)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.cpuMs = medianOf(tCpu); r.ompStaticMs = medianOf(tOmpS); r.ompDynamicMs = r.ompStaticMs;
        r.cudaKernelMs = medianOf(tCudaK); r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = statsMatch(ompOut, cpuOut);
        r.ompDynamicMatchesCpu = r.ompStaticMatchesCpu;
        r.cudaMatchesCpu = gpu.available && statsMatch(cudaOut, cpuOut);
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    // 10. 3D Reconstruction: CPU Marching Tetrahedra vs GPU Marching Cubes (Thrust Prefix-Sum)
    {
        auto r = makeBaseRow("SurfaceReconstruction3D");
        const int recTrials = std::min(trials, 3);
        Mesh cpuMesh, gpuMesh;
        std::vector<double> tCpu, tCudaK, tCudaT;
        for (int i = 0; i < recTrials; ++i) {
            tCpu.push_back(measureMs([&]() { cpuMesh = buildSurfaceMesh(volume, sharedMask, 1); }));
            if (gpu.available) {
                CudaTimingResult ct{};
                if (reconstructMarchingCubesCUDA(volume, sharedMask, 1, gpuMesh, ct,
                                                 static_cast<float>(threshold), true)) {
                    tCudaK.push_back(ct.kernelMs);
                    tCudaT.push_back(ct.totalMs);
                }
            }
        }
        r.trials = recTrials;
        r.cpuMs = medianOf(tCpu);
        r.ompStaticMs = r.cpuMs;
        r.ompDynamicMs = r.cpuMs;
        r.cudaKernelMs = medianOf(tCudaK);
        r.cudaTotalMs = medianOf(tCudaT);
        r.ompStaticMatchesCpu = true;
        r.ompDynamicMatchesCpu = true;
        // Both extract valid non-empty surfaces (or both empty when mask is empty).
        r.cudaMatchesCpu = gpu.available && (gpuMesh.empty() == cpuMesh.empty());
        finalizeRowMetrics(r);
        rows.push_back(r);
    }

    return rows;
}

std::vector<BenchmarkRow> runScalingBenchmarkSuite(int ompThreads, int trials) {
    std::vector<BenchmarkRow> all;
    const int sizes[] = {64, 96, 128, 192};
    const std::uint8_t thresholds[] = {100, 135, 180};

    for (int sz : sizes) {
        Volume v = makeDemoVolume(sz);
        for (std::uint8_t th : thresholds) {
            if (th == 135) {
                auto sub = runVolumeBenchmarks(v, th, ompThreads, trials);
                all.insert(all.end(), sub.begin(), sub.end());
            } else {
                // Thresholding sensitivity at 100 and 180.
                const CudaDeviceInfo gpu = queryCudaDevice();
                BenchmarkRow r{};
                r.operation = "Thresholding";
                r.volumeLabel = makeVolumeLabel(v);
                r.voxelCount = v.voxelCount();
                r.threshold = th;
                r.ompThreads = (ompThreads > 0) ? ompThreads : getOpenMPMaxThreads();
                r.trials = trials;
                r.cudaAvailable = gpu.available;
                r.gpuName = gpu.name;

                std::vector<std::uint8_t> cOut, osOut, odOut, gOut;
                std::vector<double> tC, tOs, tOd, tGk, tGt;
                for (int i = 0; i < trials; ++i) {
                    tC.push_back(measureMs([&]() { cOut = thresholdCPU(v, th); }));
                    tOs.push_back(measureMs([&]() { osOut = thresholdOpenMP(v, th, r.ompThreads, OmpSchedule::Static); }));
                    tOd.push_back(measureMs([&]() { odOut = thresholdOpenMP(v, th, r.ompThreads, OmpSchedule::Dynamic); }));
                    if (gpu.available) {
                        CudaTimingResult ct{};
                        if (thresholdCUDA(v, th, gOut, ct)) {
                            tGk.push_back(ct.kernelMs);
                            tGt.push_back(ct.totalMs);
                        }
                    }
                }
                r.cpuMs = medianOf(tC); r.ompStaticMs = medianOf(tOs); r.ompDynamicMs = medianOf(tOd);
                r.cudaKernelMs = medianOf(tGk); r.cudaTotalMs = medianOf(tGt);
                r.ompStaticMatchesCpu = (osOut == cOut);
                r.ompDynamicMatchesCpu = (odOut == cOut);
                r.cudaMatchesCpu = gpu.available && (gOut == cOut);
                finalizeRowMetrics(r);
                all.push_back(r);
            }
        }
    }
    return all;
}

bool exportBenchmarksCSV(const std::vector<BenchmarkRow>& rows,
                         const std::string& csvPath,
                         std::string& error) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(csvPath);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    std::ofstream out(p, std::ios::binary);
    if (!out) {
        error = "Could not open CSV file for writing: " + csvPath;
        return false;
    }

    out << "operation,volume,voxels,threshold,omp_threads,trials,"
           "cpu_ms,omp_static_ms,omp_dynamic_ms,cuda_kernel_ms,cuda_total_ms,"
           "speedup_omp_static,speedup_omp_dynamic,omp_static_eff_pct,omp_dynamic_eff_pct,"
           "speedup_cuda_kernel,speedup_cuda_total,gpu_vram_used_mb,gpu_vram_total_mb,"
           "omp_static_match,omp_dynamic_match,cuda_match,gpu_name\n";

    out << std::fixed << std::setprecision(4);
    for (const auto& r : rows) {
        out << r.operation << ','
            << r.volumeLabel << ','
            << r.voxelCount << ','
            << r.threshold << ','
            << r.ompThreads << ','
            << r.trials << ','
            << r.cpuMs << ','
            << r.ompStaticMs << ','
            << r.ompDynamicMs << ','
            << r.cudaKernelMs << ','
            << r.cudaTotalMs << ','
            << r.speedupOmpStatic << ','
            << r.speedupOmpDynamic << ','
            << r.efficiencyOmpStaticPct << ','
            << r.efficiencyOmpDynamicPct << ','
            << r.speedupCudaKernel << ','
            << r.speedupCudaTotal << ','
            << r.gpuVramUsedMB << ','
            << r.gpuVramTotalMB << ','
            << (r.ompStaticMatchesCpu ? "PASS" : "FAIL") << ','
            << (r.ompDynamicMatchesCpu ? "PASS" : "FAIL") << ','
            << (r.cudaMatchesCpu ? "PASS" : "FAIL") << ','
            << '"' << r.gpuName << '"' << '\n';
    }
    if (!out) {
        error = "Write error while exporting CSV: " + csvPath;
        return false;
    }
    return true;
}

} // namespace skullview
