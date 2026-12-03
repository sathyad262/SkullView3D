#pragma once

#include "segmentation.hpp"
#include "volume.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace skullview {

enum class OmpSchedule {
    Static = 0,
    Dynamic = 1,
    Guided = 2
};

bool isOpenMPEnabled();
int getOpenMPMaxThreads();

std::vector<std::uint8_t> thresholdOpenMP(const Volume& v,
                                          std::uint8_t threshold,
                                          int numThreads = 0,
                                          OmpSchedule schedule = OmpSchedule::Static);

Volume gaussianFilterOpenMP(const Volume& input,
                            int passes = 1,
                            int numThreads = 0,
                            OmpSchedule schedule = OmpSchedule::Static);

Volume gaussianFilter3DOpenMP(const Volume& input,
                              float sigma,
                              int numThreads = 0,
                              OmpSchedule schedule = OmpSchedule::Static);

Volume bilateralFilter3DOpenMP(const Volume& input,
                               float spatialSigma = 1.0f,
                               float rangeSigma = 28.0f,
                               int numThreads = 0,
                               OmpSchedule schedule = OmpSchedule::Static);

Volume medianFilterOpenMP(const Volume& input,
                          int numThreads = 0,
                          OmpSchedule schedule = OmpSchedule::Static);

Volume normalizeIntensityOpenMP(const Volume& input,
                                int numThreads = 0,
                                OmpSchedule schedule = OmpSchedule::Static);

std::array<std::uint32_t, 256> computeHistogramOpenMP(const Volume& input,
                                                      int numThreads = 0);

std::vector<std::uint8_t> classifyVoxelsOpenMP(const Volume& v,
                                               std::uint8_t softMin,
                                               std::uint8_t boneThreshold,
                                               std::uint8_t denseBoneMin,
                                               int numThreads = 0,
                                               OmpSchedule schedule = OmpSchedule::Static);

std::vector<std::uint8_t> removeIsolatedNoiseOpenMP(const Volume& v,
                                                    const std::vector<std::uint8_t>& mask,
                                                    int minNeighbors = 2,
                                                    int numThreads = 0,
                                                    OmpSchedule schedule = OmpSchedule::Static);

// OpenMP parallel 3D connected-component filtering (parallel slice union-find + merge).
std::vector<std::uint8_t> filterConnectedComponentsOpenMP(const Volume& v,
                                                          const std::vector<std::uint8_t>& mask,
                                                          int minComponentVoxels,
                                                          int numThreads = 0,
                                                          ConnectedComponentStats* outStats = nullptr);

VolumeStats computeStatsOpenMP(const Volume& v,
                               std::uint8_t threshold,
                               std::uint8_t softMin = 40,
                               std::uint8_t denseBoneMin = 190,
                               int numThreads = 0);

} // namespace skullview
