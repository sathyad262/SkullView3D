#include "cuda_processor.hpp"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace skullview {

namespace {

// Max chunk size for chunk-safe linear kernels on 4 GB VRAM systems (64 MB per chunk).
constexpr std::size_t kMaxChunkBytes = 64ull * 1024ull * 1024ull;

struct DeviceStatsAccum {
    unsigned int minVal;
    unsigned int maxVal;
    unsigned long long sum;
    unsigned long long sumSq;
    unsigned long long aboveCount;
    unsigned long long classCounts[4];
};

struct GpuTriVert {
    float px, py, pz;
    std::uint64_t edgeKeyA;
    std::uint64_t edgeKeyB;
};

struct GpuTriangle {
    GpuTriVert v[3];
};

inline bool checkCuda(cudaError_t err, const char* step, std::string& outErr) {
    if (err == cudaSuccess) return true;
    outErr = std::string(step) + ": " + cudaGetErrorString(err);
    return false;
}

// ---------------- CUDA Constant Memory: Crack-Free 256-Case Marching Cubes Table ----------------

__constant__ std::int8_t dMcTriTable[256][16];
__constant__ std::uint8_t dMcTriCount[256];

// Standard 12 cube edges: pairs of corners (0..7)
__constant__ std::uint8_t dMcEdgeCorners[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}
};

__constant__ std::uint8_t dMcCornerOffsets[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
};

__constant__ float dGauss3DWeights[7];
__constant__ float dBilateralSpatial[27];

struct HostMcTables {
    std::int8_t triTable[256][16];
    std::uint8_t triCount[256];
    bool initialized = false;
    bool uploadedToGpu = false;
};

// Generates the 100% crack-free Montani-Scateni-Scopigno (1994) 256-case Marching Cubes
// lookup table directly from the 6 cube faces with consistent outward winding.
const HostMcTables& getHostMcTables() {
    static HostMcTables tbl{};
    if (tbl.initialized) return tbl;

    // Cube corners: 0=(0,0,0), 1=(1,0,0), 2=(1,1,0), 3=(0,1,0), 4=(0,0,1), 5=(1,0,1), 6=(1,1,1), 7=(0,1,1)
    // 6 cube faces ordered CCW when viewed from OUTSIDE the cube, with their 4 corners & 4 bounding edges:
    // edge k connects corner[k] -> corner[(k+1)%4].
    struct FaceDef {
        int c[4];
        int e[4];
    };
    static constexpr FaceDef kFaces[6] = {
        {{0, 3, 2, 1}, {3, 2, 1, 0}},   // -Z face (z=0), normal (0, 0, -1)
        {{4, 5, 6, 7}, {4, 5, 6, 7}},   // +Z face (z=1), normal (0, 0, +1)
        {{0, 1, 5, 4}, {0, 9, 4, 8}},   // -Y face (y=0), normal (0, -1, 0)
        {{3, 7, 6, 2}, {11, 6, 10, 2}}, // +Y face (y=1), normal (0, +1, 0)
        {{0, 4, 7, 3}, {8, 7, 11, 3}},  // -X face (x=0), normal (-1, 0, 0)
        {{1, 2, 6, 5}, {1, 10, 5, 9}}   // +X face (x=1), normal (+1, 0, 0)
    };

    for (int mask = 0; mask < 256; ++mask) {
        for (int k = 0; k < 16; ++k) tbl.triTable[mask][k] = -1;
        tbl.triCount[mask] = 0;
        if (mask == 0 || mask == 255) continue;

        // Directed adjacency on the 12 cube edges (each active edge has in-degree 1, out-degree 1).
        int nextEdge[12];
        for (int e = 0; e < 12; ++e) nextEdge[e] = -1;

        for (int f = 0; f < 6; ++f) {
            bool in[4];
            for (int i = 0; i < 4; ++i) in[i] = ((mask >> kFaces[f].c[i]) & 1) != 0;

            // Find directed segments on this face:
            // An edge e[i] connecting c[i] -> c[i+1] is an ENTRY edge if c[i] is outside and c[i+1] is inside,
            // and an EXIT edge if c[i] is inside and c[i+1] is outside.
            // Wait: to keep inside on the LEFT when walking around the surface viewed from OUTSIDE,
            // moving from an edge where inside is on the right to an edge where inside is on the left:
            // Let's orient consistently: from edge(in->out) to edge(out->in) separates inside corners cleanly!
            int exitEdges[2], entryEdges[2];
            int nExit = 0, nEntry = 0;
            for (int i = 0; i < 4; ++i) {
                const bool a = in[i];
                const bool b = in[(i + 1) & 3];
                if (a && !b) exitEdges[nExit++] = i;
                else if (!a && b) entryEdges[nEntry++] = i;
            }
            if (nExit == 1 && nEntry == 1) {
                nextEdge[kFaces[f].e[exitEdges[0]]] = kFaces[f].e[entryEdges[0]];
            } else if (nExit == 2 && nEntry == 2) {
                // Ambiguous saddle face (checkerboard): Montani-Scateni-Scopigno rule
                // always separates inside corners (connecting each inside corner's adjacent edges).
                // For corner i inside: edge (i+3)%4 goes out->in (entry), edge i goes in->out (exit).
                // Connect exit edge i -> entry edge (i+3)%4 around that inside corner!
                for (int i = 0; i < 4; ++i) {
                    if (in[i]) {
                        const int eExit = kFaces[f].e[i];
                        const int eEntry = kFaces[f].e[(i + 3) & 3];
                        nextEdge[eExit] = eEntry;
                    }
                }
            }
        }

        // Trace disjoint directed cycles and fan-triangulate each cycle.
        bool visited[12] = {};
        int outPos = 0;
        for (int start = 0; start < 12; ++start) {
            if (nextEdge[start] < 0 || visited[start]) continue;
            int loop[12];
            int len = 0;
            int cur = start;
            while (cur >= 0 && !visited[cur] && len < 12) {
                visited[cur] = true;
                loop[len++] = cur;
                cur = nextEdge[cur];
            }
            if (len >= 3) {
                for (int t = 1; t + 1 < len && outPos + 3 <= 15; ++t) {
                    tbl.triTable[mask][outPos++] = static_cast<std::int8_t>(loop[0]);
                    tbl.triTable[mask][outPos++] = static_cast<std::int8_t>(loop[t]);
                    tbl.triTable[mask][outPos++] = static_cast<std::int8_t>(loop[t + 1]);
                }
            }
        }
        tbl.triCount[mask] = static_cast<std::uint8_t>(outPos / 3);
    }

    tbl.initialized = true;
    return tbl;
}

bool ensureGpuMcTablesUploaded(std::string& error) {
    static bool uploaded = false;
    if (uploaded) return true;
    const auto& tbl = getHostMcTables();
    if (!checkCuda(cudaMemcpyToSymbol(dMcTriTable, tbl.triTable, sizeof(tbl.triTable)), "cudaMemcpyToSymbol(triTable)", error) ||
        !checkCuda(cudaMemcpyToSymbol(dMcTriCount, tbl.triCount, sizeof(tbl.triCount)), "cudaMemcpyToSymbol(triCount)", error)) {
        return false;
    }
    uploaded = true;
    return true;
}

// ---------------- CUDA Kernels ----------------

// Kernel 1: BGRA -> 8-bit grayscale.
__global__ void bgraToGrayscaleKernel(const unsigned char* __restrict__ bgra,
                                      unsigned char* __restrict__ gray,
                                      std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const std::size_t base = i * 4u;
        const unsigned int b = bgra[base + 0u];
        const unsigned int g = bgra[base + 1u];
        const unsigned int r = bgra[base + 2u];
        gray[i] = static_cast<unsigned char>((299u * r + 587u * g + 114u * b) / 1000u);
    }
}

// Kernel 2: 3x3 per-slice Gaussian filter [[1,2,1],[2,4,2],[1,2,1]] / 16.
__global__ void gaussianFilterKernel(const unsigned char* __restrict__ input,
                                     unsigned char* __restrict__ output,
                                     int width, int height, int depth) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;

    const std::size_t sliceOffset = static_cast<std::size_t>(z) * width * height;
    const unsigned char* slice = input + sliceOffset;

    const int xm = (x > 0) ? (x - 1) : 0;
    const int xp = (x + 1 < width) ? (x + 1) : (width - 1);
    const int ym = (y > 0) ? (y - 1) : 0;
    const int yp = (y + 1 < height) ? (y + 1) : (height - 1);

    const unsigned int sum =
        1u * slice[ym * width + xm] + 2u * slice[ym * width + x] + 1u * slice[ym * width + xp] +
        2u * slice[y  * width + xm] + 4u * slice[y  * width + x] + 2u * slice[y  * width + xp] +
        1u * slice[yp * width + xm] + 2u * slice[yp * width + x] + 1u * slice[yp * width + xp];

    output[sliceOffset + static_cast<std::size_t>(y) * width + x] =
        static_cast<unsigned char>((sum + 8u) >> 4);
}

// Kernel 2b: Separable 3D Gaussian (X, Y, Z passes) with adjustable sigma in __constant__ memory.
__global__ void gauss3dXKernel(const unsigned char* __restrict__ input,
                               float* __restrict__ output,
                               int width, int height, int depth, int radius) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;
    const std::size_t row = (static_cast<std::size_t>(z) * height + y) * width;
    float acc = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int xx = x + k;
        if (xx < 0) xx = 0;
        else if (xx >= width) xx = width - 1;
        acc += static_cast<float>(input[row + xx]) * dGauss3DWeights[k + radius];
    }
    output[row + x] = acc;
}

__global__ void gauss3dYKernel(const float* __restrict__ input,
                               float* __restrict__ output,
                               int width, int height, int depth, int radius) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;
    const std::size_t zOff = static_cast<std::size_t>(z) * width * height;
    float acc = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int yy = y + k;
        if (yy < 0) yy = 0;
        else if (yy >= height) yy = height - 1;
        acc += input[zOff + static_cast<std::size_t>(yy) * width + x] * dGauss3DWeights[k + radius];
    }
    output[zOff + static_cast<std::size_t>(y) * width + x] = acc;
}

__global__ void gauss3dZKernel(const float* __restrict__ input,
                               unsigned char* __restrict__ output,
                               int width, int height, int depth, int radius) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;
    const std::size_t sliceStride = static_cast<std::size_t>(width) * height;
    float acc = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int zz = z + k;
        if (zz < 0) zz = 0;
        else if (zz >= depth) zz = depth - 1;
        acc += input[static_cast<std::size_t>(zz) * sliceStride + static_cast<std::size_t>(y) * width + x] * dGauss3DWeights[k + radius];
    }
    int v = __float2int_rn(acc);
    if (v < 0) v = 0;
    else if (v > 255) v = 255;
    output[static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * width + x] = static_cast<unsigned char>(v);
}

// Kernel 2c: 3D Edge-Preserving Bilateral Filter (3x3x3 spatial + intensity range Gaussian).
__global__ void bilateral3DKernel(const unsigned char* __restrict__ input,
                                  unsigned char* __restrict__ output,
                                  int width, int height, int depth,
                                  float inv2Range) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;

    const std::size_t sliceStride = static_cast<std::size_t>(width) * height;
    const std::size_t cIdx = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * width + x;
    const float center = static_cast<float>(input[cIdx]);

    float sum = 0.0f;
    float wSum = 0.0f;
    int k = 0;
    for (int dz = -1; dz <= 1; ++dz) {
        int zz = z + dz;
        if (zz < 0) zz = 0; else if (zz >= depth) zz = depth - 1;
        for (int dy = -1; dy <= 1; ++dy) {
            int yy = y + dy;
            if (yy < 0) yy = 0; else if (yy >= height) yy = height - 1;
            for (int dx = -1; dx <= 1; ++dx) {
                int xx = x + dx;
                if (xx < 0) xx = 0; else if (xx >= width) xx = width - 1;
                const float nb = static_cast<float>(
                    input[static_cast<std::size_t>(zz) * sliceStride + static_cast<std::size_t>(yy) * width + xx]);
                const float diff = nb - center;
                const float wt = dBilateralSpatial[k++] * __expf(diff * diff * inv2Range);
                sum += nb * wt;
                wSum += wt;
            }
        }
    }
    int v = __float2int_rn(sum / fmaxf(1e-6f, wSum));
    if (v < 0) v = 0; else if (v > 255) v = 255;
    output[cIdx] = static_cast<unsigned char>(v);
}

// Kernel 3: 3x3 per-slice Median filter using register insertion sort.
__global__ void medianFilterKernel(const unsigned char* __restrict__ input,
                                   unsigned char* __restrict__ output,
                                   int width, int height, int depth) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;

    const std::size_t sliceOffset = static_cast<std::size_t>(z) * width * height;
    const unsigned char* slice = input + sliceOffset;

    const int xm = (x > 0) ? (x - 1) : 0;
    const int xp = (x + 1 < width) ? (x + 1) : (width - 1);
    const int ym = (y > 0) ? (y - 1) : 0;
    const int yp = (y + 1 < height) ? (y + 1) : (height - 1);

    unsigned char win[9] = {
        slice[ym * width + xm], slice[ym * width + x], slice[ym * width + xp],
        slice[y  * width + xm], slice[y  * width + x], slice[y  * width + xp],
        slice[yp * width + xm], slice[yp * width + x], slice[yp * width + xp]
    };

    #pragma unroll
    for (int i = 1; i < 9; ++i) {
        const unsigned char key = win[i];
        int j = i - 1;
        while (j >= 0 && win[j] > key) {
            win[j + 1] = win[j];
            --j;
        }
        win[j + 1] = key;
    }

    output[sliceOffset + static_cast<std::size_t>(y) * width + x] = win[4];
}

// Kernel 4: Linear min-max normalization.
__global__ void normalizeKernel(const unsigned char* __restrict__ input,
                                unsigned char* __restrict__ output,
                                std::size_t count,
                                unsigned char minVal,
                                unsigned char maxVal) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        if (maxVal <= minVal) {
            output[i] = input[i];
        } else {
            const unsigned int span = static_cast<unsigned int>(maxVal - minVal);
            const unsigned int v = static_cast<unsigned int>(input[i] - minVal);
            output[i] = static_cast<unsigned char>((v * 255u + span / 2u) / span);
        }
    }
}

// Kernel 5: Shared-memory privatized 256-bin intensity histogram.
__global__ void histogram256Kernel(const unsigned char* __restrict__ input,
                                   std::size_t count,
                                   unsigned int* __restrict__ globalHist) {
    __shared__ unsigned int sHist[256];
    const unsigned int tid = threadIdx.x;
    if (tid < 256u) sHist[tid] = 0u;
    __syncthreads();

    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (; idx < count; idx += stride) {
        atomicAdd(&sHist[input[idx]], 1u);
    }
    __syncthreads();

    if (tid < 256u && sHist[tid] > 0u) {
        atomicAdd(&globalHist[tid], sHist[tid]);
    }
}

// Kernel 6: Binary intensity thresholding.
__global__ void thresholdKernel(const unsigned char* __restrict__ input,
                                unsigned char* __restrict__ output,
                                std::size_t count,
                                unsigned char threshold) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = (input[i] >= threshold) ? 255u : 0u;
    }
}

// Kernel 7: 4-class voxel classification.
__global__ void classifyVoxelsKernel(const unsigned char* __restrict__ input,
                                     unsigned char* __restrict__ output,
                                     std::size_t count,
                                     unsigned char softMin,
                                     unsigned char boneThreshold,
                                     unsigned char denseBoneMin) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const unsigned char v = input[i];
        unsigned char cls = 0;
        if (v >= denseBoneMin) cls = 3;
        else if (v >= boneThreshold) cls = 2;
        else if (v >= softMin) cls = 1;
        output[i] = cls;
    }
}

// Kernel 8: Shared-memory parallel block reduction for volume stats + classes.
__global__ void volumeStatsKernel(const unsigned char* __restrict__ input,
                                  std::size_t count,
                                  unsigned char threshold,
                                  unsigned char softMin,
                                  unsigned char denseBoneMin,
                                  DeviceStatsAccum* __restrict__ globalStats) {
    constexpr int kBlockSize = 256;
    __shared__ unsigned int sMin[kBlockSize];
    __shared__ unsigned int sMax[kBlockSize];
    __shared__ unsigned long long sSum[kBlockSize];
    __shared__ unsigned long long sSumSq[kBlockSize];
    __shared__ unsigned long long sAbove[kBlockSize];
    __shared__ unsigned long long sCls0[kBlockSize];
    __shared__ unsigned long long sCls1[kBlockSize];
    __shared__ unsigned long long sCls2[kBlockSize];
    __shared__ unsigned long long sCls3[kBlockSize];

    const unsigned int tid = threadIdx.x;
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    unsigned int lMin = 255u;
    unsigned int lMax = 0u;
    unsigned long long lSum = 0ull, lSumSq = 0ull, lAbove = 0ull;
    unsigned long long lC0 = 0ull, lC1 = 0ull, lC2 = 0ull, lC3 = 0ull;

    for (; idx < count; idx += stride) {
        const unsigned int v = input[idx];
        if (v < lMin) lMin = v;
        if (v > lMax) lMax = v;
        lSum += v;
        lSumSq += static_cast<unsigned long long>(v) * v;
        if (v >= threshold) ++lAbove;
        if (v >= denseBoneMin) ++lC3;
        else if (v >= threshold) ++lC2;
        else if (v >= softMin) ++lC1;
        else ++lC0;
    }

    sMin[tid] = lMin; sMax[tid] = lMax;
    sSum[tid] = lSum; sSumSq[tid] = lSumSq; sAbove[tid] = lAbove;
    sCls0[tid] = lC0; sCls1[tid] = lC1; sCls2[tid] = lC2; sCls3[tid] = lC3;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            if (sMin[tid + offset] < sMin[tid]) sMin[tid] = sMin[tid + offset];
            if (sMax[tid + offset] > sMax[tid]) sMax[tid] = sMax[tid + offset];
            sSum[tid] += sSum[tid + offset];
            sSumSq[tid] += sSumSq[tid + offset];
            sAbove[tid] += sAbove[tid + offset];
            sCls0[tid] += sCls0[tid + offset];
            sCls1[tid] += sCls1[tid + offset];
            sCls2[tid] += sCls2[tid + offset];
            sCls3[tid] += sCls3[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMin(&globalStats->minVal, sMin[0]);
        atomicMax(&globalStats->maxVal, sMax[0]);
        atomicAdd(&globalStats->sum, sSum[0]);
        atomicAdd(&globalStats->sumSq, sSumSq[0]);
        atomicAdd(&globalStats->aboveCount, sAbove[0]);
        atomicAdd(&globalStats->classCounts[0], sCls0[0]);
        atomicAdd(&globalStats->classCounts[1], sCls1[0]);
        atomicAdd(&globalStats->classCounts[2], sCls2[0]);
        atomicAdd(&globalStats->classCounts[3], sCls3[0]);
    }
}

// Kernel 9: 3D 6-connected isolated noise removal.
__global__ void removeIsolatedNoiseKernel(const unsigned char* __restrict__ maskIn,
                                          unsigned char* __restrict__ maskOut,
                                          int width, int height, int depth,
                                          int minNeighbors) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;

    const std::size_t sliceStride = static_cast<std::size_t>(width) * height;
    const std::size_t idx = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * width + x;
    if (maskIn[idx] == 0) {
        maskOut[idx] = 0;
        return;
    }

    int cnt = 0;
    if (x > 0          && maskIn[idx - 1]) ++cnt;
    if (x + 1 < width  && maskIn[idx + 1]) ++cnt;
    if (y > 0          && maskIn[idx - width]) ++cnt;
    if (y + 1 < height && maskIn[idx + width]) ++cnt;
    if (z > 0          && maskIn[idx - sliceStride]) ++cnt;
    if (z + 1 < depth  && maskIn[idx + sliceStride]) ++cnt;
    maskOut[idx] = (cnt >= minNeighbors) ? 255u : 0u;
}

// Kernel 10a-d: CUDA 3D 6-connected component labeling (atomic Union-Find / label equivalence + filtering).
__device__ inline unsigned int gpuFindRoot(unsigned int* labels, unsigned int x) {
    while (true) {
        unsigned int p = labels[x - 1];
        if (p == x) return x;
        unsigned int gp = labels[p - 1];
        if (gp != p) {
            atomicMin(&labels[x - 1], gp);
        }
        x = gp;
    }
}

__device__ inline void gpuUnion(unsigned int* labels, unsigned int a, unsigned int b) {
    while (true) {
        a = gpuFindRoot(labels, a);
        b = gpuFindRoot(labels, b);
        if (a == b) return;
        if (a > b) {
            unsigned int tmp = a;
            a = b;
            b = tmp;
        }
        unsigned int old = atomicMin(&labels[b - 1], a);
        if (old == b) return;
        b = old;
    }
}

__global__ void ccInitLabelsKernel(const unsigned char* __restrict__ mask,
                                   unsigned int* __restrict__ labels,
                                   std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        labels[i] = mask[i] ? static_cast<unsigned int>(i + 1) : 0u;
    }
}

__global__ void ccMergeNeighborsKernel(const unsigned char* __restrict__ mask,
                                       unsigned int* __restrict__ labels,
                                       int width, int height, int depth) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = static_cast<int>(blockIdx.z);
    if (x >= width || y >= height || z >= depth) return;

    const std::size_t sliceStride = static_cast<std::size_t>(width) * height;
    const std::size_t idx = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * width + x;
    if (!mask[idx]) return;

    const unsigned int cur = static_cast<unsigned int>(idx + 1);
    if (x + 1 < width  && mask[idx + 1]) gpuUnion(labels, cur, cur + 1);
    if (y + 1 < height && mask[idx + width]) gpuUnion(labels, cur, cur + static_cast<unsigned int>(width));
    if (z + 1 < depth  && mask[idx + sliceStride]) gpuUnion(labels, cur, cur + static_cast<unsigned int>(sliceStride));
}

__global__ void ccFlattenAndCountKernel(unsigned int* __restrict__ labels,
                                        unsigned int* __restrict__ counts,
                                        std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned int l = labels[i];
        if (l != 0) {
            while (labels[l - 1] != l) l = labels[l - 1];
            labels[i] = l;
            atomicAdd(&counts[l - 1], 1u);
        }
    }
}

__global__ void ccFilterMaskKernel(const unsigned int* __restrict__ labels,
                                   const unsigned int* __restrict__ counts,
                                   unsigned char* __restrict__ maskOut,
                                   std::size_t count,
                                   unsigned int minComponentVoxels,
                                   unsigned long long* __restrict__ removedCount) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const unsigned int root = labels[i];
        if (root != 0) {
            if (counts[root - 1] >= minComponentVoxels) {
                maskOut[i] = 255u;
            } else {
                maskOut[i] = 0u;
                atomicAdd(removedCount, 1ull);
            }
        } else {
            maskOut[i] = 0u;
        }
    }
}

__global__ void ccSummarizeComponentsKernel(const unsigned int* __restrict__ counts,
                                            std::size_t count,
                                            unsigned int minComponentVoxels,
                                            unsigned int* __restrict__ totalComps,
                                            unsigned int* __restrict__ keptComps) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const unsigned int c = counts[i];
        if (c > 0u) {
            atomicAdd(totalComps, 1u);
            if (c >= minComponentVoxels) atomicAdd(keptComps, 1u);
        }
    }
}

// Kernel 11a-b: 2-Pass GPU Marching Cubes with Thrust exclusive_scan parallel prefix-sum.
__global__ void mcCountTrianglesKernel(const unsigned char* __restrict__ mask,
                                       int w, int h, int d,
                                       int nx, int ny, int nz,
                                       int step,
                                       unsigned int* __restrict__ triCounts) {
    const int cx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int cy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int cz = static_cast<int>(blockIdx.z);
    if (cx >= nx || cy >= ny || cz >= nz) return;

    const int x = cx * step;
    const int y = cy * step;
    const int z = cz * step;
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;

    int cubeMask = 0;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int xx = x + dMcCornerOffsets[c][0] * step;
        const int yy = y + dMcCornerOffsets[c][1] * step;
        const int zz = z + dMcCornerOffsets[c][2] * step;
        const std::size_t idx = static_cast<std::size_t>(zz) * sliceStride + static_cast<std::size_t>(yy) * w + xx;
        if (mask[idx] != 0) cubeMask |= (1 << c);
    }

    const std::size_t cellIdx = (static_cast<std::size_t>(cz) * ny + cy) * nx + cx;
    triCounts[cellIdx] = dMcTriCount[cubeMask];
}

__global__ void mcEmitTrianglesKernel(const unsigned char* __restrict__ mask,
                                      const unsigned char* __restrict__ scalarVol,
                                      int w, int h, int d,
                                      int nx, int ny, int nz,
                                      int step,
                                      float sxScale, float syScale, float szScale,
                                      float halfX, float halfY, float halfZ,
                                      float isoValue,
                                      int useSubVoxelInterp,
                                      const unsigned int* __restrict__ triOffsets,
                                      GpuTriangle* __restrict__ outTris) {
    const int cx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int cy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int cz = static_cast<int>(blockIdx.z);
    if (cx >= nx || cy >= ny || cz >= nz) return;

    const int x = cx * step;
    const int y = cy * step;
    const int z = cz * step;
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;

    int cubeMask = 0;
    std::uint64_t gIdx[8];
    float px[8], py[8], pz[8], sval[8];

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int xx = x + dMcCornerOffsets[c][0] * step;
        const int yy = y + dMcCornerOffsets[c][1] * step;
        const int zz = z + dMcCornerOffsets[c][2] * step;
        const std::size_t idx = static_cast<std::size_t>(zz) * sliceStride + static_cast<std::size_t>(yy) * w + xx;
        gIdx[c] = idx;
        if (mask[idx] != 0) cubeMask |= (1 << c);
        px[c] = static_cast<float>(xx) * sxScale - halfX;
        py[c] = halfY - static_cast<float>(yy) * syScale;
        pz[c] = static_cast<float>(zz) * szScale - halfZ;
        sval[c] = scalarVol ? static_cast<float>(scalarVol[idx]) : (mask[idx] ? 255.0f : 0.0f);
    }

    const unsigned int nTris = dMcTriCount[cubeMask];
    if (nTris == 0u) return;

    const std::size_t cellIdx = (static_cast<std::size_t>(cz) * ny + cy) * nx + cx;
    const unsigned int baseOut = triOffsets[cellIdx];

    for (unsigned int t = 0; t < nTris; ++t) {
        GpuTriangle tri{};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int e = dMcTriTable[cubeMask][t * 3 + k];
            const int c0 = dMcEdgeCorners[e][0];
            const int c1 = dMcEdgeCorners[e][1];
            float alpha = 0.5f;
            if (useSubVoxelInterp != 0) {
                const float denom = sval[c1] - sval[c0];
                if (fabsf(denom) > 1e-4f) {
                    alpha = (isoValue - sval[c0]) / denom;
                    if (alpha < 0.02f) alpha = 0.02f;
                    else if (alpha > 0.98f) alpha = 0.98f;
                }
            }
            tri.v[k].px = px[c0] + alpha * (px[c1] - px[c0]);
            tri.v[k].py = py[c0] + alpha * (py[c1] - py[c0]);
            tri.v[k].pz = pz[c0] + alpha * (pz[c1] - pz[c0]);
            const std::uint64_t a = gIdx[c0];
            const std::uint64_t b = gIdx[c1];
            tri.v[k].edgeKeyA = (a < b) ? a : b;
            tri.v[k].edgeKeyB = (a < b) ? b : a;
        }
        outTris[baseOut + t] = tri;
    }
}

VolumeStats finalizeStats(const DeviceStatsAccum& h, std::size_t count) {
    VolumeStats out{};
    if (count == 0) return out;
    const double n = static_cast<double>(count);
    out.minVal = static_cast<std::uint8_t>(h.minVal);
    out.maxVal = static_cast<std::uint8_t>(h.maxVal);
    out.mean = static_cast<double>(h.sum) / n;
    const double var = std::max(0.0, static_cast<double>(h.sumSq) / n - out.mean * out.mean);
    out.stddev = std::sqrt(var);
    out.aboveThresholdCount = h.aboveCount;
    out.aboveThresholdPercent = (100.0 * static_cast<double>(h.aboveCount)) / n;
    for (int k = 0; k < 4; ++k) out.classCounts[k] = h.classCounts[k];
    return out;
}

struct EdgeKeyGpu {
    std::uint64_t a, b;
    bool operator==(const EdgeKeyGpu& o) const { return a == o.a && b == o.b; }
};

struct EdgeKeyGpuHash {
    std::size_t operator()(const EdgeKeyGpu& k) const noexcept {
        std::uint64_t h = k.a * 0x9e3779b97f4a7c15ull ^ (k.b + 0xbf58476d1ce4e5b9ull);
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27);
        return static_cast<std::size_t>(h);
    }
};

} // namespace

bool verifyMarchingCubesTable(std::string& details) {
    const auto& tbl = getHostMcTables();
    static constexpr int kEdgeCorners[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };
    int totalTris = 0;
    for (int mask = 0; mask < 256; ++mask) {
        const int n = tbl.triCount[mask];
        if (mask == 0 || mask == 255) {
            if (n != 0) { details = "Case 0/255 emitted triangles"; return false; }
            continue;
        }
        if (n < 1 || n > 5) {
            details = "Invalid triangle count at case " + std::to_string(mask);
            return false;
        }
        totalTris += n;
        for (int t = 0; t < n; ++t) {
            const int e0 = tbl.triTable[mask][t * 3 + 0];
            const int e1 = tbl.triTable[mask][t * 3 + 1];
            const int e2 = tbl.triTable[mask][t * 3 + 2];
            if (e0 < 0 || e0 >= 12 || e1 < 0 || e1 >= 12 || e2 < 0 || e2 >= 12 ||
                e0 == e1 || e1 == e2 || e0 == e2) {
                details = "Invalid or duplicate edge index at case " + std::to_string(mask);
                return false;
            }
            for (int e : {e0, e1, e2}) {
                const bool in0 = ((mask >> kEdgeCorners[e][0]) & 1) != 0;
                const bool in1 = ((mask >> kEdgeCorners[e][1]) & 1) != 0;
                if (in0 == in1) {
                    details = "Non-crossing edge " + std::to_string(e) + " in case " + std::to_string(mask);
                    return false;
                }
            }
        }
    }
    details = "All 256 Marching Cubes cases valid (" + std::to_string(totalTris) + " total table triangles)";
    return true;
}

bool queryCudaMemoryUsage(double& usedMB, double& freeMB, double& totalMB) {
    std::size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
        usedMB = freeMB = totalMB = 0.0;
        return false;
    }
    totalMB = static_cast<double>(totalBytes) / (1024.0 * 1024.0);
    freeMB = static_cast<double>(freeBytes) / (1024.0 * 1024.0);
    usedMB = std::max(0.0, totalMB - freeMB);
    return true;
}

CudaDeviceInfo queryCudaDevice() {
    CudaDeviceInfo info{};
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        info.available = false;
        info.error = (err != cudaSuccess) ? cudaGetErrorString(err) : "No CUDA-capable GPU detected.";
        return info;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
        info.available = false;
        info.error = cudaGetErrorString(err);
        return info;
    }

    info.available = true;
    info.deviceId = dev;
    info.name = prop.name;
    info.computeMajor = prop.major;
    info.computeMinor = prop.minor;
    info.totalMemoryMB = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
    info.multiProcessorCount = prop.multiProcessorCount;
    cudaDriverGetVersion(&info.driverVersion);
    cudaRuntimeGetVersion(&info.runtimeVersion);
    queryCudaMemoryUsage(info.usedMemoryMB, info.freeMemoryMB, info.totalMemoryMB);
    return info;
}

bool convertBgraToGrayscaleCUDA(const std::vector<std::uint8_t>& bgra,
                                std::size_t pixelCount,
                                std::vector<std::uint8_t>& grayOut,
                                CudaTimingResult& timing) {
    timing = {};
    if (pixelCount == 0 || bgra.size() < pixelCount * 4u) {
        timing.error = "Invalid BGRA buffer.";
        return false;
    }

    const auto wallStart = std::chrono::high_resolution_clock::now();
    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dIn, pixelCount * 4u), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, pixelCount), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, bgra.data(), pixelCount * 4u, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const int threads = 256;
    const int blocks = static_cast<int>((pixelCount + threads - 1) / threads);
    cudaEventRecord(evStart);
    bgraToGrayscaleKernel<<<blocks, threads>>>(dIn, dOut, pixelCount);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "bgraToGrayscaleKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    grayOut.resize(pixelCount);
    if (!checkCuda(cudaMemcpy(grayOut.data(), dOut, pixelCount, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool gaussianFilterCUDA(const Volume& input, int passes, Volume& output, CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }
    output = input;
    if (passes <= 0) return true;

    const std::size_t bytes = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();
    unsigned char* dA = nullptr;
    unsigned char* dB = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dA, bytes), "cudaMalloc(dA)", timing.error) ||
        !checkCuda(cudaMalloc(&dB, bytes), "cudaMalloc(dB)", timing.error) ||
        !checkCuda(cudaMemcpy(dA, input.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const dim3 block(16, 16, 1);
    const dim3 grid((input.width + 15) / 16, (input.height + 15) / 16, input.depth);

    cudaEventRecord(evStart);
    unsigned char* src = dA;
    unsigned char* dst = dB;
    for (int p = 0; p < passes; ++p) {
        gaussianFilterKernel<<<grid, block>>>(src, dst, input.width, input.height, input.depth);
        std::swap(src, dst);
    }
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "gaussianFilterKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    if (!checkCuda(cudaMemcpy(output.voxels.data(), src, bytes, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool gaussianFilter3DCUDA(const Volume& input, float sigma, Volume& output, CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }
    output = input;
    if (sigma <= 0.05f) return true;
    sigma = std::clamp(sigma, 0.25f, 3.0f);
    const int radius = std::clamp(static_cast<int>(std::ceil(sigma * 2.2f)), 1, 3);
    float weights[7] = {};
    float wSum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        const float w = std::exp(-0.5f * static_cast<float>(k * k) / (sigma * sigma));
        weights[k + radius] = w;
        wSum += w;
    }
    for (int k = 0; k <= 2 * radius; ++k) weights[k] /= wSum;

    const std::size_t n = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();
    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    float* dTmpA = nullptr;
    float* dTmpB = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (dTmpA) cudaFree(dTmpA);
        if (dTmpB) cudaFree(dTmpB);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMemcpyToSymbol(dGauss3DWeights, weights, sizeof(weights)), "const weights", timing.error) ||
        !checkCuda(cudaMalloc(&dIn, n), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, n), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMalloc(&dTmpA, n * sizeof(float)), "cudaMalloc(dTmpA)", timing.error) ||
        !checkCuda(cudaMalloc(&dTmpB, n * sizeof(float)), "cudaMalloc(dTmpB)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), n, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const dim3 block(16, 16, 1);
    const dim3 grid((input.width + 15) / 16, (input.height + 15) / 16, input.depth);

    cudaEventRecord(evStart);
    gauss3dXKernel<<<grid, block>>>(dIn, dTmpA, input.width, input.height, input.depth, radius);
    gauss3dYKernel<<<grid, block>>>(dTmpA, dTmpB, input.width, input.height, input.depth, radius);
    gauss3dZKernel<<<grid, block>>>(dTmpB, dOut, input.width, input.height, input.depth, radius);
    cudaEventRecord(evStop);

    if (!checkCuda(cudaGetLastError(), "gaussian3D kernels", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    if (!checkCuda(cudaMemcpy(output.voxels.data(), dOut, n, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool bilateralFilter3DCUDA(const Volume& input, float spatialSigma, float rangeSigma,
                           Volume& output, CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }
    output = input;
    spatialSigma = std::max(0.25f, spatialSigma);
    rangeSigma = std::max(2.0f, rangeSigma);
    const float inv2Spatial = -0.5f / (spatialSigma * spatialSigma);
    const float inv2Range = -0.5f / (rangeSigma * rangeSigma);

    float spW[27];
    int idx = 0;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                spW[idx++] = std::exp(static_cast<float>(dx * dx + dy * dy + dz * dz) * inv2Spatial);

    const std::size_t n = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();
    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMemcpyToSymbol(dBilateralSpatial, spW, sizeof(spW)), "const bilateral", timing.error) ||
        !checkCuda(cudaMalloc(&dIn, n), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, n), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), n, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const dim3 block(16, 16, 1);
    const dim3 grid((input.width + 15) / 16, (input.height + 15) / 16, input.depth);

    cudaEventRecord(evStart);
    bilateral3DKernel<<<grid, block>>>(dIn, dOut, input.width, input.height, input.depth, inv2Range);
    cudaEventRecord(evStop);

    if (!checkCuda(cudaGetLastError(), "bilateral3DKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    if (!checkCuda(cudaMemcpy(output.voxels.data(), dOut, n, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool medianFilterCUDA(const Volume& input, Volume& output, CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }
    output = input;
    const std::size_t bytes = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dIn, bytes), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, bytes), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const dim3 block(16, 16, 1);
    const dim3 grid((input.width + 15) / 16, (input.height + 15) / 16, input.depth);

    cudaEventRecord(evStart);
    medianFilterKernel<<<grid, block>>>(dIn, dOut, input.width, input.height, input.depth);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "medianFilterKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    if (!checkCuda(cudaMemcpy(output.voxels.data(), dOut, bytes, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool normalizeIntensityCUDA(const Volume& input, Volume& output, CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }
    output = input;
    const std::size_t bytes = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    DeviceStatsAccum* dStats = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (dStats) cudaFree(dStats);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    DeviceStatsAccum initStats{};
    initStats.minVal = 255u;
    initStats.maxVal = 0u;
    if (!checkCuda(cudaMalloc(&dIn, bytes), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, bytes), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMalloc(&dStats, sizeof(DeviceStatsAccum)), "cudaMalloc(dStats)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error) ||
        !checkCuda(cudaMemcpy(dStats, &initStats, sizeof(initStats), cudaMemcpyHostToDevice), "H2D stats", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const int threads = 256;
    const int statBlocks = std::min(1024, static_cast<int>((bytes + threads - 1) / threads));
    const int normBlocks = static_cast<int>((bytes + threads - 1) / threads);

    cudaEventRecord(evStart);
    volumeStatsKernel<<<statBlocks, threads>>>(dIn, bytes, 128, 40, 190, dStats);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "volumeStatsKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    float ms1 = 0.0f;
    cudaEventElapsedTime(&ms1, evStart, evStop);

    DeviceStatsAccum hostStats{};
    if (!checkCuda(cudaMemcpy(&hostStats, dStats, sizeof(hostStats), cudaMemcpyDeviceToHost), "D2H stats", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventRecord(evStart);
    normalizeKernel<<<normBlocks, threads>>>(dIn, dOut, bytes,
                                             static_cast<unsigned char>(hostStats.minVal),
                                             static_cast<unsigned char>(hostStats.maxVal));
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "normalizeKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    float ms2 = 0.0f;
    cudaEventElapsedTime(&ms2, evStart, evStop);
    timing.kernelMs = ms1 + ms2;

    if (!checkCuda(cudaMemcpy(output.voxels.data(), dOut, bytes, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool computeHistogramCUDA(const Volume& input,
                          std::array<std::uint32_t, 256>& histOut,
                          CudaTimingResult& timing) {
    timing = {};
    histOut.fill(0);
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }

    const std::size_t bytes = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    unsigned int* dHist = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dHist) cudaFree(dHist);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dIn, bytes), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dHist, 256u * sizeof(unsigned int)), "cudaMalloc(dHist)", timing.error) ||
        !checkCuda(cudaMemset(dHist, 0, 256u * sizeof(unsigned int)), "cudaMemset(dHist)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const int threads = 256;
    const int blocks = std::min(1024, static_cast<int>((bytes + threads - 1) / threads));

    cudaEventRecord(evStart);
    histogram256Kernel<<<blocks, threads>>>(dIn, bytes, dHist);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "histogram256Kernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    if (!checkCuda(cudaMemcpy(histOut.data(), dHist, 256u * sizeof(unsigned int), cudaMemcpyDeviceToHost), "D2H hist", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool thresholdCUDA(const Volume& input,
                   std::uint8_t threshold,
                   std::vector<std::uint8_t>& maskOut,
                   CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }

    const std::size_t totalBytes = input.voxels.size();
    const std::size_t chunkCap = std::min(totalBytes, kMaxChunkBytes);
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dIn, chunkCap), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, chunkCap), "cudaMalloc(dOut)", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    maskOut.resize(totalBytes);

    float accumKernelMs = 0.0f;
    const int threads = 256;
    for (std::size_t offset = 0; offset < totalBytes; offset += chunkCap) {
        const std::size_t chunk = std::min(chunkCap, totalBytes - offset);
        if (!checkCuda(cudaMemcpy(dIn, input.voxels.data() + offset, chunk, cudaMemcpyHostToDevice), "H2D", timing.error)) {
            cleanup();
            return false;
        }
        const int blocks = static_cast<int>((chunk + threads - 1) / threads);
        cudaEventRecord(evStart);
        thresholdKernel<<<blocks, threads>>>(dIn, dOut, chunk, threshold);
        cudaEventRecord(evStop);
        if (!checkCuda(cudaGetLastError(), "thresholdKernel", timing.error) ||
            !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
            cleanup();
            return false;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evStop);
        accumKernelMs += ms;
        if (!checkCuda(cudaMemcpy(maskOut.data() + offset, dOut, chunk, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
            cleanup();
            return false;
        }
    }

    timing.kernelMs = accumKernelMs;
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool classifyVoxelsCUDA(const Volume& input,
                        std::uint8_t softMin,
                        std::uint8_t boneThreshold,
                        std::uint8_t denseBoneMin,
                        std::vector<std::uint8_t>& classesOut,
                        CudaTimingResult& timing) {
    timing = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }

    const std::uint8_t denseMin = std::max(boneThreshold, denseBoneMin);
    const std::size_t bytes = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dIn, bytes), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, bytes), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const int threads = 256;
    const int blocks = static_cast<int>((bytes + threads - 1) / threads);
    cudaEventRecord(evStart);
    classifyVoxelsKernel<<<blocks, threads>>>(dIn, dOut, bytes, softMin, boneThreshold, denseMin);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "classifyVoxelsKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    classesOut.resize(bytes);
    if (!checkCuda(cudaMemcpy(classesOut.data(), dOut, bytes, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool computeStatsCUDA(const Volume& input,
                      std::uint8_t threshold,
                      std::uint8_t softMin,
                      std::uint8_t denseBoneMin,
                      VolumeStats& statsOut,
                      CudaTimingResult& timing) {
    timing = {};
    statsOut = {};
    if (!input.valid()) { timing.error = "Invalid volume."; return false; }

    const std::uint8_t denseMin = std::max(threshold, denseBoneMin);
    const std::size_t bytes = input.voxels.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    DeviceStatsAccum* dStats = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dStats) cudaFree(dStats);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    DeviceStatsAccum initStats{};
    initStats.minVal = 255u;
    initStats.maxVal = 0u;
    if (!checkCuda(cudaMalloc(&dIn, bytes), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dStats, sizeof(DeviceStatsAccum)), "cudaMalloc(dStats)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, input.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error) ||
        !checkCuda(cudaMemcpy(dStats, &initStats, sizeof(initStats), cudaMemcpyHostToDevice), "H2D stats", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const int threads = 256;
    const int blocks = std::min(1024, static_cast<int>((bytes + threads - 1) / threads));
    cudaEventRecord(evStart);
    volumeStatsKernel<<<blocks, threads>>>(dIn, bytes, threshold, softMin, denseMin, dStats);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "volumeStatsKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    DeviceStatsAccum hostStats{};
    if (!checkCuda(cudaMemcpy(&hostStats, dStats, sizeof(hostStats), cudaMemcpyDeviceToHost), "D2H stats", timing.error)) {
        cleanup();
        return false;
    }
    statsOut = finalizeStats(hostStats, bytes);

    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool removeIsolatedNoiseCUDA(const Volume& volume,
                             const std::vector<std::uint8_t>& maskIn,
                             int minNeighbors,
                             std::vector<std::uint8_t>& maskOut,
                             CudaTimingResult& timing) {
    timing = {};
    if (!volume.valid() || maskIn.size() != volume.voxels.size()) {
        timing.error = "Invalid volume/mask for isolated noise removal.";
        return false;
    }
    minNeighbors = std::clamp(minNeighbors, 0, 6);
    const std::size_t bytes = maskIn.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dIn = nullptr;
    unsigned char* dOut = nullptr;
    cudaEvent_t evStart{}, evStop{};
    auto cleanup = [&]() {
        if (dIn) cudaFree(dIn);
        if (dOut) cudaFree(dOut);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dIn, bytes), "cudaMalloc(dIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dOut, bytes), "cudaMalloc(dOut)", timing.error) ||
        !checkCuda(cudaMemcpy(dIn, maskIn.data(), bytes, cudaMemcpyHostToDevice), "H2D", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    const dim3 block(16, 16, 1);
    const dim3 grid((volume.width + 15) / 16, (volume.height + 15) / 16, volume.depth);
    cudaEventRecord(evStart);
    removeIsolatedNoiseKernel<<<grid, block>>>(dIn, dOut, volume.width, volume.height, volume.depth, minNeighbors);
    cudaEventRecord(evStop);
    if (!checkCuda(cudaGetLastError(), "removeIsolatedNoiseKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    maskOut.resize(bytes);
    if (!checkCuda(cudaMemcpy(maskOut.data(), dOut, bytes, cudaMemcpyDeviceToHost), "D2H", timing.error)) {
        cleanup();
        return false;
    }
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool filterConnectedComponentsCUDA(const Volume& volume,
                                   const std::vector<std::uint8_t>& maskIn,
                                   int minComponentVoxels,
                                   std::vector<std::uint8_t>& maskOut,
                                   ConnectedComponentStats* outStats,
                                   CudaTimingResult& timing) {
    timing = {};
    if (outStats) *outStats = {};
    if (!volume.valid() || maskIn.size() != volume.voxels.size()) {
        timing.error = "Invalid volume/mask for CUDA CCL.";
        return false;
    }
    if (minComponentVoxels <= 1) {
        maskOut = maskIn;
        return true;
    }

    const std::size_t n = maskIn.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dMaskIn = nullptr;
    unsigned char* dMaskOut = nullptr;
    unsigned int* dLabels = nullptr;
    unsigned int* dCounts = nullptr;
    unsigned long long* dRemoved = nullptr;
    unsigned int* dTotalC = nullptr;
    unsigned int* dKeptC = nullptr;
    cudaEvent_t evStart{}, evStop{};

    auto cleanup = [&]() {
        if (dMaskIn) cudaFree(dMaskIn);
        if (dMaskOut) cudaFree(dMaskOut);
        if (dLabels) cudaFree(dLabels);
        if (dCounts) cudaFree(dCounts);
        if (dRemoved) cudaFree(dRemoved);
        if (dTotalC) cudaFree(dTotalC);
        if (dKeptC) cudaFree(dKeptC);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dMaskIn, n), "cudaMalloc(dMaskIn)", timing.error) ||
        !checkCuda(cudaMalloc(&dMaskOut, n), "cudaMalloc(dMaskOut)", timing.error) ||
        !checkCuda(cudaMalloc(&dLabels, n * sizeof(unsigned int)), "cudaMalloc(dLabels)", timing.error) ||
        !checkCuda(cudaMalloc(&dCounts, n * sizeof(unsigned int)), "cudaMalloc(dCounts)", timing.error) ||
        !checkCuda(cudaMalloc(&dRemoved, sizeof(unsigned long long)), "cudaMalloc(dRemoved)", timing.error) ||
        !checkCuda(cudaMalloc(&dTotalC, sizeof(unsigned int)), "cudaMalloc(dTotalC)", timing.error) ||
        !checkCuda(cudaMalloc(&dKeptC, sizeof(unsigned int)), "cudaMalloc(dKeptC)", timing.error) ||
        !checkCuda(cudaMemcpy(dMaskIn, maskIn.data(), n, cudaMemcpyHostToDevice), "H2D", timing.error) ||
        !checkCuda(cudaMemset(dCounts, 0, n * sizeof(unsigned int)), "memset counts", timing.error) ||
        !checkCuda(cudaMemset(dRemoved, 0, sizeof(unsigned long long)), "memset removed", timing.error) ||
        !checkCuda(cudaMemset(dTotalC, 0, sizeof(unsigned int)), "memset total", timing.error) ||
        !checkCuda(cudaMemset(dKeptC, 0, sizeof(unsigned int)), "memset kept", timing.error)) {
        cleanup();
        return false;
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    const int threads = 256;
    const int blocks1D = static_cast<int>((n + threads - 1) / threads);
    const dim3 block3D(16, 16, 1);
    const dim3 grid3D((volume.width + 15) / 16, (volume.height + 15) / 16, volume.depth);

    cudaEventRecord(evStart);
    ccInitLabelsKernel<<<blocks1D, threads>>>(dMaskIn, dLabels, n);
    ccMergeNeighborsKernel<<<grid3D, block3D>>>(dMaskIn, dLabels, volume.width, volume.height, volume.depth);
    ccFlattenAndCountKernel<<<blocks1D, threads>>>(dLabels, dCounts, n);
    ccFilterMaskKernel<<<blocks1D, threads>>>(dLabels, dCounts, dMaskOut, n,
                                              static_cast<unsigned int>(minComponentVoxels), dRemoved);
    if (outStats) {
        ccSummarizeComponentsKernel<<<blocks1D, threads>>>(dCounts, n,
                                                           static_cast<unsigned int>(minComponentVoxels),
                                                           dTotalC, dKeptC);
    }
    cudaEventRecord(evStop);

    if (!checkCuda(cudaGetLastError(), "CUDA CCL kernels", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "CUDA CCL sync", timing.error)) {
        cleanup();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    maskOut.resize(n);
    if (!checkCuda(cudaMemcpy(maskOut.data(), dMaskOut, n, cudaMemcpyDeviceToHost), "D2H maskOut", timing.error)) {
        cleanup();
        return false;
    }

    if (outStats) {
        unsigned long long hRem = 0;
        unsigned int hTot = 0, hKept = 0;
        cudaMemcpy(&hRem, dRemoved, sizeof(hRem), cudaMemcpyDeviceToHost);
        cudaMemcpy(&hTot, dTotalC, sizeof(hTot), cudaMemcpyDeviceToHost);
        cudaMemcpy(&hKept, dKeptC, sizeof(hKept), cudaMemcpyDeviceToHost);
        outStats->totalComponents = static_cast<int>(hTot);
        outStats->keptComponents = static_cast<int>(hKept);
        outStats->removedVoxels = static_cast<std::size_t>(hRem);
    }

    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanup();
    return true;
}

bool reconstructMarchingCubesCUDA(const Volume& volume,
                                  const std::vector<std::uint8_t>& mask,
                                  int step,
                                  Mesh& meshOut,
                                  CudaTimingResult& timing,
                                  float isoValue,
                                  bool subVoxelInterp) {
    timing = {};
    meshOut = {};
    step = std::max(1, step);
    meshOut.voxelStep = step;
    meshOut.methodName = subVoxelInterp
        ? "GPU Marching Cubes (Sub-Voxel + Thrust Prefix-Sum)"
        : "GPU Marching Cubes (Raw Midpoint)";

    if (!volume.valid() || mask.size() != volume.voxels.size()) {
        timing.error = "Invalid volume/mask for GPU Marching Cubes.";
        return false;
    }
    if (!ensureGpuMcTablesUploaded(timing.error)) {
        return false;
    }

    const int w = volume.width;
    const int h = volume.height;
    const int d = volume.depth;
    const int nx = (w - 1) / step;
    const int ny = (h - 1) / step;
    const int nz = (d - 1) / step;
    if (nx <= 0 || ny <= 0 || nz <= 0) return true;

    const std::size_t numCells = static_cast<std::size_t>(nx) * ny * nz;
    const std::size_t maskBytes = mask.size();
    const auto wallStart = std::chrono::high_resolution_clock::now();

    unsigned char* dMask = nullptr;
    unsigned char* dScalar = nullptr;
    unsigned int* dCounts = nullptr;
    unsigned int* dOffsets = nullptr;
    GpuTriangle* dTris = nullptr;
    cudaEvent_t evStart{}, evStop{};

    auto cleanup = [&]() {
        if (dMask) cudaFree(dMask);
        if (dScalar) cudaFree(dScalar);
        if (dCounts) cudaFree(dCounts);
        if (dOffsets) cudaFree(dOffsets);
        if (dTris) cudaFree(dTris);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMalloc(&dMask, maskBytes), "cudaMalloc(dMask)", timing.error) ||
        !checkCuda(cudaMalloc(&dCounts, numCells * sizeof(unsigned int)), "cudaMalloc(dCounts)", timing.error) ||
        !checkCuda(cudaMalloc(&dOffsets, numCells * sizeof(unsigned int)), "cudaMalloc(dOffsets)", timing.error) ||
        !checkCuda(cudaMemcpy(dMask, mask.data(), maskBytes, cudaMemcpyHostToDevice), "H2D mask", timing.error)) {
        cleanup();
        return false;
    }
    if (subVoxelInterp) {
        if (!checkCuda(cudaMalloc(&dScalar, maskBytes), "cudaMalloc(dScalar)", timing.error) ||
            !checkCuda(cudaMemcpy(dScalar, volume.voxels.data(), maskBytes, cudaMemcpyHostToDevice), "H2D scalar", timing.error)) {
            cleanup();
            return false;
        }
    }

    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    const dim3 block(8, 8, 1);
    const dim3 grid((nx + 7) / 8, (ny + 7) / 8, nz);

    // Pass 1: Count triangles per cube + Thrust parallel exclusive_scan prefix-sum.
    cudaEventRecord(evStart);
    mcCountTrianglesKernel<<<grid, block>>>(dMask, w, h, d, nx, ny, nz, step, dCounts);
    thrust::exclusive_scan(thrust::device,
                           thrust::device_pointer_cast(dCounts),
                           thrust::device_pointer_cast(dCounts) + numCells,
                           thrust::device_pointer_cast(dOffsets));
    cudaEventRecord(evStop);

    if (!checkCuda(cudaGetLastError(), "MC pass 1 + Thrust exclusive_scan", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "MC pass 1 sync", timing.error)) {
        cleanup();
        return false;
    }
    float msPass1 = 0.0f;
    cudaEventElapsedTime(&msPass1, evStart, evStop);

    unsigned int lastOffset = 0, lastCount = 0;
    cudaMemcpy(&lastOffset, dOffsets + (numCells - 1), sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastCount, dCounts + (numCells - 1), sizeof(unsigned int), cudaMemcpyDeviceToHost);
    const std::size_t totalTris = static_cast<std::size_t>(lastOffset) + lastCount;

    if (totalTris == 0) {
        timing.kernelMs = msPass1;
        const auto wallEnd = std::chrono::high_resolution_clock::now();
        timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
        meshOut.buildTimeMs = timing.totalMs;
        cleanup();
        return true;
    }

    const std::size_t triBytes = totalTris * sizeof(GpuTriangle);
    if (triBytes > 512ull * 1024ull * 1024ull) {
        timing.error = "GPU Marching Cubes mesh exceeds 512 MB VRAM buffer safety limit; increase Voxel Step.";
        cleanup();
        return false;
    }
    if (!checkCuda(cudaMalloc(&dTris, triBytes), "cudaMalloc(dTris)", timing.error)) {
        cleanup();
        return false;
    }

    const float sxPhys = (volume.spacingX > 0.0f) ? volume.spacingX : 1.0f;
    const float syPhys = (volume.spacingY > 0.0f) ? volume.spacingY : 1.0f;
    const float szPhys = (volume.spacingZ > 0.0f) ? volume.spacingZ : 1.0f;
    const float extX = static_cast<float>(w - 1) * sxPhys;
    const float extY = static_cast<float>(h - 1) * syPhys;
    const float extZ = static_cast<float>(d - 1) * szPhys;
    const float maxExt = std::max({extX, extY, extZ, 1e-5f});
    const float normScale = 2.0f / maxExt;
    const float sxScale = sxPhys * normScale;
    const float syScale = syPhys * normScale;
    const float szScale = szPhys * normScale;
    const float halfX = 0.5f * extX * normScale;
    const float halfY = 0.5f * extY * normScale;
    const float halfZ = 0.5f * extZ * normScale;

    // Pass 2: Coalesced sub-voxel interpolated triangle emission using prefix-sum offsets.
    cudaEventRecord(evStart);
    mcEmitTrianglesKernel<<<grid, block>>>(dMask, dScalar, w, h, d, nx, ny, nz, step,
                                           sxScale, syScale, szScale, halfX, halfY, halfZ,
                                           isoValue, subVoxelInterp ? 1 : 0,
                                           dOffsets, dTris);
    cudaEventRecord(evStop);

    if (!checkCuda(cudaGetLastError(), "mcEmitTrianglesKernel", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "MC pass 2 sync", timing.error)) {
        cleanup();
        return false;
    }
    float msPass2 = 0.0f;
    cudaEventElapsedTime(&msPass2, evStart, evStop);
    timing.kernelMs = msPass1 + msPass2;

    std::vector<GpuTriangle> hostTris(totalTris);
    if (!checkCuda(cudaMemcpy(hostTris.data(), dTris, triBytes, cudaMemcpyDeviceToHost), "D2H tris", timing.error)) {
        cleanup();
        return false;
    }
    cleanup();

    std::unordered_map<EdgeKeyGpu, std::uint32_t, EdgeKeyGpuHash> vertMap;
    vertMap.reserve(totalTris);
    meshOut.vertices.reserve(totalTris);
    meshOut.indices.reserve(totalTris * 3u);

    auto getVert = [&](const GpuTriVert& gv) -> std::uint32_t {
        EdgeKeyGpu k{gv.edgeKeyA, gv.edgeKeyB};
        auto it = vertMap.find(k);
        if (it != vertMap.end()) return it->second;
        const std::uint32_t id = static_cast<std::uint32_t>(meshOut.vertices.size());
        Vertex v{};
        v.position = {gv.px, gv.py, gv.pz};
        v.normal = {0.0f, 0.0f, 0.0f};
        v.ao = 1.0f;
        meshOut.vertices.push_back(v);
        vertMap.emplace(k, id);
        return id;
    };

    for (const auto& t : hostTris) {
        const std::uint32_t i0 = getVert(t.v[0]);
        const std::uint32_t i1 = getVert(t.v[1]);
        const std::uint32_t i2 = getVert(t.v[2]);
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;
        meshOut.indices.push_back(i0);
        meshOut.indices.push_back(i1);
        meshOut.indices.push_back(i2);
    }

    recomputeSmoothNormals(meshOut);
    computeVolumetricAO(meshOut, volume, mask);

    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    meshOut.buildTimeMs = timing.totalMs;
    return true;
}

// ---------------- CudaVolumeSession ----------------

CudaVolumeSession::~CudaVolumeSession() {
    release();
}

void CudaVolumeSession::release() {
    if (dRaw_) cudaFree(dRaw_);
    if (dWork_) cudaFree(dWork_);
    if (dScratch_) cudaFree(dScratch_);
    if (dMask_) cudaFree(dMask_);
    if (dHist_) cudaFree(dHist_);
    if (dStats_) cudaFree(dStats_);
    dRaw_ = dWork_ = dScratch_ = dMask_ = nullptr;
    dHist_ = nullptr;
    dStats_ = nullptr;
    width_ = height_ = depth_ = 0;
    count_ = capacityBytes_ = 0;
}

bool CudaVolumeSession::uploadVolume(const Volume& rawVolume, std::string& error) {
    if (!rawVolume.valid()) {
        error = "Invalid volume for GPU upload.";
        return false;
    }
    const std::size_t bytes = rawVolume.voxels.size();
    // VRAM budget check for 4 GB RTX 2050: 4 resident buffers should stay <= 1.2 GB.
    if (bytes * 4u > 1200ull * 1024ull * 1024ull) {
        error = "Volume exceeds 4 GB VRAM resident workspace budget; apply 2x downsampling first.";
        return false;
    }

    if (bytes > capacityBytes_) {
        release();
        if (!checkCuda(cudaMalloc(&dRaw_, bytes), "cudaMalloc(dRaw)", error) ||
            !checkCuda(cudaMalloc(&dWork_, bytes), "cudaMalloc(dWork)", error) ||
            !checkCuda(cudaMalloc(&dScratch_, bytes), "cudaMalloc(dScratch)", error) ||
            !checkCuda(cudaMalloc(&dMask_, bytes), "cudaMalloc(dMask)", error) ||
            !checkCuda(cudaMalloc(&dHist_, 256u * sizeof(unsigned int)), "cudaMalloc(dHist)", error) ||
            !checkCuda(cudaMalloc(&dStats_, sizeof(DeviceStatsAccum)), "cudaMalloc(dStats)", error)) {
            release();
            return false;
        }
        capacityBytes_ = bytes;
    }

    width_ = rawVolume.width;
    height_ = rawVolume.height;
    depth_ = rawVolume.depth;
    count_ = bytes;

    if (!checkCuda(cudaMemcpy(dRaw_, rawVolume.voxels.data(), bytes, cudaMemcpyHostToDevice), "H2D(raw)", error) ||
        !checkCuda(cudaMemcpy(dWork_, dRaw_, bytes, cudaMemcpyDeviceToDevice), "D2D(work)", error)) {
        return false;
    }
    return true;
}

bool CudaVolumeSession::runPreprocess(bool enableGaussian,
                                      float gaussianSigma,
                                      bool enableBilateral,
                                      float bilateralRangeSigma,
                                      bool enableMedian,
                                      bool enableNormalize,
                                      Volume& processedOut,
                                      CudaTimingResult& timing) {
    timing = {};
    if (!hasUploadedVolume()) {
        timing.error = "No volume resident on GPU.";
        return false;
    }

    const auto wallStart = std::chrono::high_resolution_clock::now();
    cudaEvent_t evStart{}, evStop{};
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    auto cleanupEvents = [&]() {
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    if (!checkCuda(cudaMemcpy(dWork_, dRaw_, count_, cudaMemcpyDeviceToDevice), "D2D reset", timing.error)) {
        cleanupEvents();
        return false;
    }

    float totalKernelMs = 0.0f;
    const dim3 block(16, 16, 1);
    const dim3 grid((width_ + 15) / 16, (height_ + 15) / 16, depth_);

    if (enableMedian) {
        cudaEventRecord(evStart);
        medianFilterKernel<<<grid, block>>>(dWork_, dScratch_, width_, height_, depth_);
        cudaEventRecord(evStop);
        if (!checkCuda(cudaGetLastError(), "session medianFilterKernel", timing.error) ||
            !checkCuda(cudaEventSynchronize(evStop), "session median sync", timing.error)) {
            cleanupEvents();
            return false;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evStop);
        totalKernelMs += ms;
        std::swap(dWork_, dScratch_);
    }

    if (enableBilateral) {
        const float spatialSigma = 1.0f;
        const float inv2Spatial = -0.5f / (spatialSigma * spatialSigma);
        const float rangeSig = std::max(2.0f, bilateralRangeSigma);
        const float inv2Range = -0.5f / (rangeSig * rangeSig);
        float spW[27];
        int idx = 0;
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    spW[idx++] = std::exp(static_cast<float>(dx * dx + dy * dy + dz * dz) * inv2Spatial);
        cudaMemcpyToSymbol(dBilateralSpatial, spW, sizeof(spW));

        cudaEventRecord(evStart);
        bilateral3DKernel<<<grid, block>>>(dWork_, dScratch_, width_, height_, depth_, inv2Range);
        cudaEventRecord(evStop);
        if (!checkCuda(cudaGetLastError(), "session bilateral3DKernel", timing.error) ||
            !checkCuda(cudaEventSynchronize(evStop), "session bilateral sync", timing.error)) {
            cleanupEvents();
            return false;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evStop);
        totalKernelMs += ms;
        std::swap(dWork_, dScratch_);
    }

    if (enableGaussian && gaussianSigma > 0.05f) {
        const float sigma = std::clamp(gaussianSigma, 0.25f, 3.0f);
        const int radius = std::clamp(static_cast<int>(std::ceil(sigma * 2.2f)), 1, 3);
        float weights[7] = {};
        float wSum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            const float w = std::exp(-0.5f * static_cast<float>(k * k) / (sigma * sigma));
            weights[k + radius] = w;
            wSum += w;
        }
        for (int k = 0; k <= 2 * radius; ++k) weights[k] /= wSum;
        cudaMemcpyToSymbol(dGauss3DWeights, weights, sizeof(weights));

        float* dTmpA = nullptr;
        float* dTmpB = nullptr;
        if (!checkCuda(cudaMalloc(&dTmpA, count_ * sizeof(float)), "session gauss dTmpA", timing.error) ||
            !checkCuda(cudaMalloc(&dTmpB, count_ * sizeof(float)), "session gauss dTmpB", timing.error)) {
            if (dTmpA) cudaFree(dTmpA);
            if (dTmpB) cudaFree(dTmpB);
            cleanupEvents();
            return false;
        }
        cudaEventRecord(evStart);
        gauss3dXKernel<<<grid, block>>>(dWork_, dTmpA, width_, height_, depth_, radius);
        gauss3dYKernel<<<grid, block>>>(dTmpA, dTmpB, width_, height_, depth_, radius);
        gauss3dZKernel<<<grid, block>>>(dTmpB, dScratch_, width_, height_, depth_, radius);
        cudaEventRecord(evStop);
        const bool ok = checkCuda(cudaGetLastError(), "session gauss3d", timing.error) &&
                        checkCuda(cudaEventSynchronize(evStop), "session gauss3d sync", timing.error);
        cudaFree(dTmpA);
        cudaFree(dTmpB);
        if (!ok) { cleanupEvents(); return false; }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evStart, evStop);
        totalKernelMs += ms;
        std::swap(dWork_, dScratch_);
    }

    if (enableNormalize) {
        DeviceStatsAccum initStats{};
        initStats.minVal = 255u;
        initStats.maxVal = 0u;
        auto* dStats = static_cast<DeviceStatsAccum*>(dStats_);
        if (!checkCuda(cudaMemcpy(dStats, &initStats, sizeof(initStats), cudaMemcpyHostToDevice), "H2D stats", timing.error)) {
            cleanupEvents();
            return false;
        }
        const int threads = 256;
        const int statBlocks = std::min(1024, static_cast<int>((count_ + threads - 1) / threads));
        const int normBlocks = static_cast<int>((count_ + threads - 1) / threads);

        cudaEventRecord(evStart);
        volumeStatsKernel<<<statBlocks, threads>>>(dWork_, count_, 128, 40, 190, dStats);
        cudaEventRecord(evStop);
        if (!checkCuda(cudaGetLastError(), "session norm stats", timing.error) ||
            !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
            cleanupEvents();
            return false;
        }
        float ms1 = 0.0f;
        cudaEventElapsedTime(&ms1, evStart, evStop);
        totalKernelMs += ms1;

        DeviceStatsAccum hStats{};
        cudaMemcpy(&hStats, dStats, sizeof(hStats), cudaMemcpyDeviceToHost);

        cudaEventRecord(evStart);
        normalizeKernel<<<normBlocks, threads>>>(dWork_, dScratch_, count_,
                                                 static_cast<unsigned char>(hStats.minVal),
                                                 static_cast<unsigned char>(hStats.maxVal));
        cudaEventRecord(evStop);
        if (!checkCuda(cudaGetLastError(), "session normalizeKernel", timing.error) ||
            !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
            cleanupEvents();
            return false;
        }
        float ms2 = 0.0f;
        cudaEventElapsedTime(&ms2, evStart, evStop);
        totalKernelMs += ms2;
        std::swap(dWork_, dScratch_);
    }

    processedOut.voxels.resize(count_);
    if (!checkCuda(cudaMemcpy(processedOut.voxels.data(), dWork_, count_, cudaMemcpyDeviceToHost), "D2H processed", timing.error)) {
        cleanupEvents();
        return false;
    }

    timing.kernelMs = totalKernelMs;
    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanupEvents();
    return true;
}

bool CudaVolumeSession::runSegmentAndStats(std::uint8_t threshold,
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
                                           CudaTimingResult& timing) {
    timing = {};
    statsOut = {};
    histOut.fill(0);
    if (cclStats) *cclStats = {};
    if (!hasUploadedVolume()) {
        timing.error = "No volume resident on GPU.";
        return false;
    }

    const std::uint8_t denseMin = std::max(threshold, denseBoneMin);
    const auto wallStart = std::chrono::high_resolution_clock::now();
    cudaEvent_t evStart{}, evStop{};
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);
    auto cleanupEvents = [&]() {
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    };

    DeviceStatsAccum initStats{};
    initStats.minVal = 255u;
    initStats.maxVal = 0u;
    auto* dStats = static_cast<DeviceStatsAccum*>(dStats_);
    if (!checkCuda(cudaMemcpy(dStats, &initStats, sizeof(initStats), cudaMemcpyHostToDevice), "H2D stats", timing.error) ||
        !checkCuda(cudaMemset(dHist_, 0, 256u * sizeof(unsigned int)), "memset hist", timing.error)) {
        cleanupEvents();
        return false;
    }

    const int threads = 256;
    const int blocks = static_cast<int>((count_ + threads - 1) / threads);
    const int statBlocks = std::min(1024, blocks);

    cudaEventRecord(evStart);
    thresholdKernel<<<blocks, threads>>>(dWork_, dMask_, count_, threshold);
    volumeStatsKernel<<<statBlocks, threads>>>(dWork_, count_, threshold, softMin, denseMin, dStats);
    histogram256Kernel<<<statBlocks, threads>>>(dWork_, count_, dHist_);
    if (removeIsolatedNoise) {
        const dim3 b3(16, 16, 1);
        const dim3 g3((width_ + 15) / 16, (height_ + 15) / 16, depth_);
        removeIsolatedNoiseKernel<<<g3, b3>>>(dMask_, dScratch_, width_, height_, depth_, std::clamp(minNeighbors, 0, 6));
        std::swap(dMask_, dScratch_);
    }
    cudaEventRecord(evStop);

    if (!checkCuda(cudaGetLastError(), "session segment+stats+hist", timing.error) ||
        !checkCuda(cudaEventSynchronize(evStop), "sync", timing.error)) {
        cleanupEvents();
        return false;
    }
    cudaEventElapsedTime(&timing.kernelMs, evStart, evStop);

    maskOut.resize(count_);
    DeviceStatsAccum hStats{};
    if (!checkCuda(cudaMemcpy(maskOut.data(), dMask_, count_, cudaMemcpyDeviceToHost), "D2H mask", timing.error) ||
        !checkCuda(cudaMemcpy(&hStats, dStats, sizeof(hStats), cudaMemcpyDeviceToHost), "D2H stats", timing.error) ||
        !checkCuda(cudaMemcpy(histOut.data(), dHist_, 256u * sizeof(unsigned int), cudaMemcpyDeviceToHost), "D2H hist", timing.error)) {
        cleanupEvents();
        return false;
    }
    statsOut = finalizeStats(hStats, count_);

    if (enableConnectedComponents && minComponentVoxels > 1) {
        Volume dummyMeta;
        dummyMeta.width = width_;
        dummyMeta.height = height_;
        dummyMeta.depth = depth_;
        dummyMeta.voxels.resize(count_);
        std::vector<std::uint8_t> cclMask;
        CudaTimingResult cclT{};
        if (filterConnectedComponentsCUDA(dummyMeta, maskOut, minComponentVoxels, cclMask, cclStats, cclT)) {
            maskOut = std::move(cclMask);
            timing.kernelMs += cclT.kernelMs;
        }
    }

    const auto wallEnd = std::chrono::high_resolution_clock::now();
    timing.totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(wallEnd - wallStart).count());
    cleanupEvents();
    return true;
}

} // namespace skullview
