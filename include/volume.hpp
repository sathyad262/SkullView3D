#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace skullview {

struct Volume {
    int width = 0;
    int height = 0;
    int depth = 0;

    // Physical voxel spacing in millimeters (meaningful when hasPhysicalSpacing == true).
    float spacingX = 1.0f;
    float spacingY = 1.0f;
    float spacingZ = 1.0f;

    // 8-bit grayscale working volume in Z-major order: (z * height + y) * width + x.
    std::vector<std::uint8_t> voxels;

    // Optional calibrated Hounsfield Unit values (populated for DICOM/NIfTI or HU phantoms).
    std::vector<float> huValues;

    bool hasPhysicalSpacing = false;
    bool hasCalibratedHU = false;
    bool hasOrientation = false;
    float huMin = 0.0f;
    float huMax = 0.0f;
    float defaultWindowCenter = 400.0f;
    float defaultWindowWidth = 1800.0f;
    std::array<float, 6> orientation = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};

    std::string modality = "CT";
    std::string seriesDescription;
    std::string sourcePath;
    std::string sourceType = "None";
    std::string calibrationNote;

    bool valid() const {
        return width > 1 && height > 1 && depth > 1 &&
               voxels.size() == static_cast<std::size_t>(width) *
                                static_cast<std::size_t>(height) *
                                static_cast<std::size_t>(depth);
    }

    std::size_t voxelCount() const {
        return static_cast<std::size_t>(width) *
               static_cast<std::size_t>(height) *
               static_cast<std::size_t>(depth);
    }

    std::size_t slicePixelCount() const {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }

    double memoryMB() const {
        const std::size_t bytes = voxels.size() + huValues.size() * sizeof(float);
        return static_cast<double>(bytes) / (1024.0 * 1024.0);
    }

    bool isAnisotropic() const {
        if (!hasPhysicalSpacing) return false;
        const float mn = std::min(spacingX, std::min(spacingY, spacingZ));
        const float mx = std::max(spacingX, std::max(spacingY, spacingZ));
        return (mn > 1e-5f) && ((mx / mn) > 1.12f);
    }
};

struct VolumeStats {
    std::uint8_t minVal = 0;
    std::uint8_t maxVal = 0;
    double mean = 0.0;
    double stddev = 0.0;
    std::uint64_t aboveThresholdCount = 0;
    double aboveThresholdPercent = 0.0;
    std::uint64_t classCounts[4] = {0, 0, 0, 0};
};

enum class SkullPhantomCase {
    Normal = 0,
    FrontalDepressedFracture = 1,
    TemporalLinearFracture = 2,
    CraniotomyDefect = 3,
    CranioplastyImplant = 4
};

// Generates a smooth, anatomically detailed signed-distance synthetic CT skull phantom
// with anti-aliased bone transitions for sub-voxel Marching Cubes (non-medical demo data).
Volume makeSkullPhantom(SkullPhantomCase caseType, int n = 112);

// Generates the default intact synthetic skull phantom (non-medical demo data).
Volume makeDemoVolume(int n = 112);

// Downsamples a volume by an integer factor (2 or 4) using block averaging while scaling spacing.
Volume downsampleVolume(const Volume& input, int factor);

// Resamples an anisotropic volume into isotropic physical voxel spacing using 3D trilinear interpolation.
// If targetSpacingMM <= 0, picks the finest spacing (clamped to keep output within 8 GB RAM safety bounds).
Volume resampleIsotropicTrilinear(const Volume& input, float targetSpacingMM = 0.0f);

// Updates 8-bit working voxels using Window/Level (uses calibrated HU when available).
void applyWindowLevel(const Volume& source,
                      std::vector<std::uint8_t>& outVoxels,
                      float windowCenter,
                      float windowWidth);

// Loads an 8-bit unsigned RAW voxel volume of dimensions w x h x d.
bool loadRawVolume(const std::string& path, int w, int h, int d, Volume& out, std::string& error);

// Writes a Volume out as a zero-padded folder of 8-bit grayscale BMP slices.
bool saveSliceStackBMP(const Volume& vol, const std::string& folder, std::string& error);

} // namespace skullview
