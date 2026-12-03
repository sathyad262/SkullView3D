#pragma once

#include "volume.hpp"

#include <cstdint>
#include <vector>

namespace skullview {

enum class VoxelClass : std::uint8_t {
    AirBackground  = 0,
    SoftTissue     = 1,
    LowDensityBone = 2,
    DenseBone      = 3
};

struct SegmentationParams {
    int boneThreshold = 135;       // 8-bit working intensity threshold (0..255)
    float boneThresholdHU = 300.0f;// Calibrated HU threshold when volume.hasCalibratedHU == true
    int softTissueMin = 40;
    int denseBoneMin  = 190;
    bool removeIsolatedNoise = false;
    int minNeighbors = 2;
    bool enableConnectedComponents = true;
    int minComponentVoxels = 250;
};

// Sequential CPU reference HU bone threshold (uses volume.huValues when available).
std::vector<std::uint8_t> thresholdHU_CPU(const Volume& v, float huThreshold);

struct ConnectedComponentStats {
    int totalComponents = 0;
    int keptComponents = 0;
    std::size_t removedVoxels = 0;
};

// Sequential CPU reference bone threshold: output[i] = (voxel >= threshold) ? 255 : 0.
std::vector<std::uint8_t> thresholdCPU(const Volume& v, std::uint8_t threshold);

// Sequential CPU reference 4-class intensity classification.
std::vector<std::uint8_t> classifyVoxelsCPU(const Volume& v,
                                            std::uint8_t softMin,
                                            std::uint8_t boneThreshold,
                                            std::uint8_t denseBoneMin);

// Sequential CPU reference volume statistics (min, max, mean, stddev, counts).
VolumeStats computeStatsCPU(const Volume& v,
                            std::uint8_t threshold,
                            std::uint8_t softMin = 40,
                            std::uint8_t denseBoneMin = 190);

// Sequential CPU 3D 6-connected isolated noise removal (removes foreground voxels with < minNeighbors neighbors).
std::vector<std::uint8_t> removeIsolatedNoiseCPU(const Volume& v,
                                                 const std::vector<std::uint8_t>& mask,
                                                 int minNeighbors = 2);

// Sequential CPU 3D 6-connected component labeling & filtering (retains components with >= minComponentVoxels).
std::vector<std::uint8_t> filterConnectedComponentsCPU(const Volume& v,
                                                       const std::vector<std::uint8_t>& mask,
                                                       int minComponentVoxels,
                                                       ConnectedComponentStats* outStats = nullptr);

} // namespace skullview
