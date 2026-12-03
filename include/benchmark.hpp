#pragma once

#include "cuda_processor.hpp"
#include "openmp_processor.hpp"
#include "volume.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace skullview {

struct BenchmarkRow {
    std::string operation;
    std::string volumeLabel;
    std::size_t voxelCount = 0;
    int threshold = 135;
    int ompThreads = 1;
    int trials = 3;

    double cpuMs = 0.0;
    double ompStaticMs = 0.0;
    double ompDynamicMs = 0.0;
    double cudaKernelMs = 0.0;
    double cudaTotalMs = 0.0;

    double speedupOmpStatic = 0.0;
    double speedupOmpDynamic = 0.0;
    double efficiencyOmpStaticPct = 0.0;
    double efficiencyOmpDynamicPct = 0.0;
    double speedupCudaKernel = 0.0;
    double speedupCudaTotal = 0.0;

    double gpuVramUsedMB = 0.0;
    double gpuVramTotalMB = 0.0;

    bool ompStaticMatchesCpu = false;
    bool ompDynamicMatchesCpu = false;
    bool cudaMatchesCpu = false;
    bool cudaAvailable = false;
    std::string gpuName = "Unavailable";
};

// Benchmarks all 10 operations (Thresholding, Gaussian 3x3, Median 3x3, Normalization,
// Voxel Classification, 256-Bin Histogram, Isolated Noise Removal, Connected-Component Filtering,
// Volume Stats, and 3D Surface Reconstruction CPU vs GPU Marching Cubes).
std::vector<BenchmarkRow> runVolumeBenchmarks(const Volume& volume,
                                              std::uint8_t threshold,
                                              int ompThreads,
                                              int trials = 5);

// Multi-size and multi-threshold scaling benchmark suite for CSV reporting.
std::vector<BenchmarkRow> runScalingBenchmarkSuite(int ompThreads, int trials = 5);

// Exports benchmark rows to CSV.
bool exportBenchmarksCSV(const std::vector<BenchmarkRow>& rows,
                         const std::string& csvPath,
                         std::string& error);

} // namespace skullview
