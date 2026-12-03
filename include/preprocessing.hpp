#pragma once

#include "volume.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace skullview {

struct QualityReport {
    bool valid = false;
    int blankSliceCount = 0;
    std::uint8_t minIntensity = 0;
    std::uint8_t maxIntensity = 0;
    int dynamicRange = 0;
    double meanIntensity = 0.0;
    double stdIntensity = 0.0;
    double estimatedSNR = 0.0;
    std::vector<std::string> warnings;
    std::string summary;
};

struct PreprocessConfig {
    bool enableGaussian = true;
    int gaussianPasses = 1;
    float gaussianSigma = 0.85f;      // 0.4 .. 2.5 (true 3D separable Gaussian)
    bool enableBilateral = false;     // Edge-preserving 3D bilateral filter
    float bilateralRangeSigma = 28.0f;// Intensity edge preservation threshold
    bool enableMedian = false;
    bool enableNormalize = false;
};

// CPU reference BGRA (4 bytes/pixel, Windows GDI+ PixelFormat32bppARGB) -> 8-bit grayscale.
std::vector<std::uint8_t> bgraToGrayscaleCPU(const std::vector<std::uint8_t>& bgra,
                                             std::size_t pixelCount);

// CPU reference 3x3 Gaussian blur applied per axial slice (matches CUDA gaussianFilterKernel).
Volume gaussianFilterCPU(const Volume& input, int passes = 1);

// CPU reference true 3D separable Gaussian filter with adjustable sigma (preserves fine anatomy at low sigma).
Volume gaussianFilter3DCPU(const Volume& input, float sigma);

// CPU reference 3D edge-preserving bilateral filter (3x3x3 spatial + intensity range Gaussian).
Volume bilateralFilter3DCPU(const Volume& input, float spatialSigma = 1.0f, float rangeSigma = 28.0f);

// CPU reference 3x3 Median filter applied per axial slice (matches CUDA medianFilterKernel).
Volume medianFilterCPU(const Volume& input);

// CPU reference min-max intensity normalization to [0, 255] (matches CUDA normalizeKernel).
Volume normalizeIntensityCPU(const Volume& input);

// CPU reference 256-bin volume intensity histogram (matches CUDA histogramKernel).
std::array<std::uint32_t, 256> computeHistogramCPU(const Volume& input);

// Basic image quality validation (dimensions, dynamic range, blank slices, SNR estimate).
QualityReport validateVolumeQuality(const Volume& v);

} // namespace skullview
