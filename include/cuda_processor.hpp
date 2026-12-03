#pragma once

#include "reconstruction.hpp"
#include "segmentation.hpp"
#include "volume.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace skullview {

struct CudaDeviceInfo {
    bool available = false;
    int deviceId = -1;
    std::string name = "Unavailable";
    int computeMajor = 0;
    int computeMinor = 0;
    double totalMemoryMB = 0.0;
    double freeMemoryMB = 0.0;
    double usedMemoryMB = 0.0;
    int multiProcessorCount = 0;
    int driverVersion = 0;
    int runtimeVersion = 0;
    std::string error;
};

struct CudaTimingResult {
    float kernelMs = 0.0f; // GPU kernel execution only (CUDA events)
    float totalMs = 0.0f;  // End-to-end including H2D + kernel + D2H transfers
    std::string error;
};

// Queries active NVIDIA CUDA GPU metadata + live VRAM free/used/total via cudaMemGetInfo.
CudaDeviceInfo queryCudaDevice();
bool queryCudaMemoryUsage(double& usedMB, double& freeMB, double& totalMB);

// 1. CUDA BGRA (4 bytes/pixel) -> 8-bit grayscale conversion kernel.
bool convertBgraToGrayscaleCUDA(const std::vector<std::uint8_t>& bgra,
                                std::size_t pixelCount,
                                std::vector<std::uint8_t>& grayOut,
                                CudaTimingResult& timing);

// 2. CUDA 3x3 per-slice Gaussian noise reduction kernel.
bool gaussianFilterCUDA(const Volume& input,
                        int passes,
                        Volume& output,
                        CudaTimingResult& timing);

// 2b. CUDA true 3D separable Gaussian filter with adjustable sigma (X/Y/Z passes).
bool gaussianFilter3DCUDA(const Volume& input,
                          float sigma,
                          Volume& output,
                          CudaTimingResult& timing);

// 2c. CUDA 3D edge-preserving bilateral filter (spatial + intensity range Gaussian).
bool bilateralFilter3DCUDA(const Volume& input,
                           float spatialSigma,
                           float rangeSigma,
                           Volume& output,
                           CudaTimingResult& timing);

// 3. CUDA 3x3 per-slice Median filter kernel.
bool medianFilterCUDA(const Volume& input,
                      Volume& output,
                      CudaTimingResult& timing);

// 4. CUDA min-max intensity normalization kernel.
bool normalizeIntensityCUDA(const Volume& input,
                            Volume& output,
                            CudaTimingResult& timing);

// 5. CUDA shared-memory privatized 256-bin intensity histogram kernel.
bool computeHistogramCUDA(const Volume& input,
                          std::array<std::uint32_t, 256>& histOut,
                          CudaTimingResult& timing);

// 6. CUDA intensity thresholding kernel (binary bone mask: 0 or 255), with chunked support for large volumes.
bool thresholdCUDA(const Volume& input,
                   std::uint8_t threshold,
                   std::vector<std::uint8_t>& maskOut,
                   CudaTimingResult& timing);

// 7. CUDA 4-class voxel classification kernel.
bool classifyVoxelsCUDA(const Volume& input,
                        std::uint8_t softMin,
                        std::uint8_t boneThreshold,
                        std::uint8_t denseBoneMin,
                        std::vector<std::uint8_t>& classesOut,
                        CudaTimingResult& timing);

// 8. CUDA parallel volume statistics kernel (shared-memory block reduction + atomics).
bool computeStatsCUDA(const Volume& input,
                      std::uint8_t threshold,
                      std::uint8_t softMin,
                      std::uint8_t denseBoneMin,
                      VolumeStats& statsOut,
                      CudaTimingResult& timing);

// 9. CUDA 3D 6-connected isolated noise removal kernel.
bool removeIsolatedNoiseCUDA(const Volume& volume,
                             const std::vector<std::uint8_t>& maskIn,
                             int minNeighbors,
                             std::vector<std::uint8_t>& maskOut,
                             CudaTimingResult& timing);

// 10. CUDA 3D 6-connected component labeling & size-based filtering kernels.
bool filterConnectedComponentsCUDA(const Volume& volume,
                                   const std::vector<std::uint8_t>& maskIn,
                                   int minComponentVoxels,
                                   std::vector<std::uint8_t>& maskOut,
                                   ConnectedComponentStats* outStats,
                                   CudaTimingResult& timing);

// 11. CUDA 2-pass GPU Marching Cubes using __constant__ Montani-Scateni-Scopigno 256-case table,
//     Thrust parallel exclusive_scan prefix-sum, and sub-voxel linear scalar edge interpolation
//     (pass subVoxelInterp=false for raw midpoint "Before" comparison).
bool reconstructMarchingCubesCUDA(const Volume& volume,
                                  const std::vector<std::uint8_t>& mask,
                                  int step,
                                  Mesh& meshOut,
                                  CudaTimingResult& timing,
                                  float isoValue = 135.0f,
                                  bool subVoxelInterp = true);

// Verifies all 256 generated Marching Cubes lookup table entries (used by automated test suite).
bool verifyMarchingCubesTable(std::string& details);

// Persistent GPU workspace that keeps the active volume resident in VRAM to avoid redundant
// host-to-device uploads during interactive preprocessing and segmentation.
class CudaVolumeSession {
public:
    CudaVolumeSession() = default;
    ~CudaVolumeSession();

    CudaVolumeSession(const CudaVolumeSession&) = delete;
    CudaVolumeSession& operator=(const CudaVolumeSession&) = delete;

    bool uploadVolume(const Volume& rawVolume, std::string& error);

    bool runPreprocess(bool enableGaussian,
                       float gaussianSigma,
                       bool enableBilateral,
                       float bilateralRangeSigma,
                       bool enableMedian,
                       bool enableNormalize,
                       Volume& processedOut,
                       CudaTimingResult& timing);

    bool runSegmentAndStats(std::uint8_t threshold,
                            std::uint8_t softMin,
                            std::uint8_t denseBoneMin,
                            bool removeIsolatedNoise,
                            int minNeighbors,
                            bool enableConnectedComponents,
                            int minComponentVoxels,
                            std::vector<std::uint8_t>& maskOut,
                            VolumeStats& statsOut,
                            std::array<std::uint32_t, 256>& histOut,
                            ConnectedComponentStats* cclStats,
                            CudaTimingResult& timing);

    bool hasUploadedVolume() const { return capacityBytes_ > 0 && count_ > 0; }
    std::size_t allocatedVramBytes() const { return capacityBytes_ * 4u; }
    void release();

private:
    int width_ = 0;
    int height_ = 0;
    int depth_ = 0;
    std::size_t count_ = 0;
    std::size_t capacityBytes_ = 0;

    unsigned char* dRaw_ = nullptr;
    unsigned char* dWork_ = nullptr;
    unsigned char* dScratch_ = nullptr;
    unsigned char* dMask_ = nullptr;
    unsigned int* dHist_ = nullptr;
    void* dStats_ = nullptr;
};

} // namespace skullview
