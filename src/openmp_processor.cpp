#include "openmp_processor.hpp"

#include <algorithm>
#include <cmath>

#ifdef SKULLVIEW_HAS_OPENMP
#include <omp.h>
#endif

namespace skullview {

bool isOpenMPEnabled() {
#ifdef SKULLVIEW_HAS_OPENMP
    return true;
#else
    return false;
#endif
}

int getOpenMPMaxThreads() {
#ifdef SKULLVIEW_HAS_OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

static int resolveThreads(int requested) {
    const int maxT = getOpenMPMaxThreads();
    if (requested <= 0) return maxT;
    return std::clamp(requested, 1, maxT);
}

static inline std::uint8_t median9Omp(std::uint8_t a[9]) {
    for (int i = 1; i < 9; ++i) {
        const std::uint8_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }
    return a[4];
}

std::vector<std::uint8_t> thresholdOpenMP(const Volume& v,
                                          std::uint8_t threshold,
                                          int numThreads,
                                          OmpSchedule schedule) {
    std::vector<std::uint8_t> out(v.voxels.size(), 0);
    const long long n = static_cast<long long>(v.voxels.size());
    const int threads = resolveThreads(numThreads);
    (void)threads;

#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (long long i = 0; i < n; ++i) {
            out[static_cast<std::size_t>(i)] =
                (v.voxels[static_cast<std::size_t>(i)] >= threshold) ? 255u : 0u;
        }
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 4096)
        for (long long i = 0; i < n; ++i) {
            out[static_cast<std::size_t>(i)] =
                (v.voxels[static_cast<std::size_t>(i)] >= threshold) ? 255u : 0u;
        }
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (long long i = 0; i < n; ++i) {
            out[static_cast<std::size_t>(i)] =
                (v.voxels[static_cast<std::size_t>(i)] >= threshold) ? 255u : 0u;
        }
    }
#else
    (void)schedule;
    for (long long i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] =
            (v.voxels[static_cast<std::size_t>(i)] >= threshold) ? 255u : 0u;
    }
#endif
    return out;
}

Volume gaussianFilterOpenMP(const Volume& input,
                            int passes,
                            int numThreads,
                            OmpSchedule schedule) {
    if (!input.valid() || passes <= 0) return input;
    Volume cur = input;
    Volume next = input;
    const int w = input.width;
    const int h = input.height;
    const int d = input.depth;
    const std::size_t sliceSize = static_cast<std::size_t>(w) * h;
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    auto processSlice = [&](int z) {
        const std::uint8_t* src = cur.voxels.data() + static_cast<std::size_t>(z) * sliceSize;
        std::uint8_t* dst = next.voxels.data() + static_cast<std::size_t>(z) * sliceSize;
        for (int y = 0; y < h; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(h - 1, y + 1);
            for (int x = 0; x < w; ++x) {
                const int xm = std::max(0, x - 1);
                const int xp = std::min(w - 1, x + 1);
                const unsigned int sum =
                    1u * src[ym * w + xm] + 2u * src[ym * w + x] + 1u * src[ym * w + xp] +
                    2u * src[y  * w + xm] + 4u * src[y  * w + x] + 2u * src[y  * w + xp] +
                    1u * src[yp * w + xm] + 2u * src[yp * w + x] + 1u * src[yp * w + xp];
                dst[y * w + x] = static_cast<std::uint8_t>((sum + 8u) >> 4);
            }
        }
    };

    for (int pass = 0; pass < passes; ++pass) {
#ifdef SKULLVIEW_HAS_OPENMP
        if (schedule == OmpSchedule::Static) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int z = 0; z < d; ++z) processSlice(z);
        } else if (schedule == OmpSchedule::Dynamic) {
            #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
            for (int z = 0; z < d; ++z) processSlice(z);
        } else {
            #pragma omp parallel for num_threads(threads) schedule(guided)
            for (int z = 0; z < d; ++z) processSlice(z);
        }
#else
        for (int z = 0; z < d; ++z) processSlice(z);
#endif
        std::swap(cur.voxels, next.voxels);
    }
    return cur;
}

Volume gaussianFilter3DOpenMP(const Volume& input,
                              float sigma,
                              int numThreads,
                              OmpSchedule schedule) {
    if (!input.valid() || sigma <= 0.05f) return input;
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

    const int w = input.width, h = input.height, d = input.depth;
    const std::size_t n = input.voxels.size();
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    std::vector<float> bufA(n), bufB(n);
    for (std::size_t i = 0; i < n; ++i) bufA[i] = static_cast<float>(input.voxels[i]);

    // X pass
#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int z = 0; z < d; ++z) {
        for (int y = 0; y < h; ++y) {
            const std::size_t row = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    acc += bufA[row + std::clamp(x + k, 0, w - 1)] * weights[k + radius];
                }
                bufB[row + x] = acc;
            }
        }
    }

    // Y pass
#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int z = 0; z < d; ++z) {
        const std::size_t zOff = static_cast<std::size_t>(z) * sliceStride;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    acc += bufB[zOff + static_cast<std::size_t>(std::clamp(y + k, 0, h - 1)) * w + x] * weights[k + radius];
                }
                bufA[zOff + static_cast<std::size_t>(y) * w + x] = acc;
            }
        }
    }

    // Z pass
    Volume out = input;
    auto zPassSlice = [&](int z) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    acc += bufA[static_cast<std::size_t>(std::clamp(z + k, 0, d - 1)) * sliceStride + static_cast<std::size_t>(y) * w + x] * weights[k + radius];
                }
                out.voxels[static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * w + x] =
                    static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(acc)), 0, 255));
            }
        }
    };
#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int z = 0; z < d; ++z) zPassSlice(z);
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int z = 0; z < d; ++z) zPassSlice(z);
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (int z = 0; z < d; ++z) zPassSlice(z);
    }
#else
    for (int z = 0; z < d; ++z) zPassSlice(z);
#endif
    return out;
}

Volume bilateralFilter3DOpenMP(const Volume& input,
                               float spatialSigma,
                               float rangeSigma,
                               int numThreads,
                               OmpSchedule schedule) {
    if (!input.valid()) return input;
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

    Volume out = input;
    const int w = input.width, h = input.height, d = input.depth;
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    auto processSlice = [&](int z) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const std::size_t cIdx = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * w + x;
                const float center = static_cast<float>(input.voxels[cIdx]);
                float sum = 0.0f, wSum = 0.0f;
                int k = 0;
                for (int dz = -1; dz <= 1; ++dz) {
                    const int zz = std::clamp(z + dz, 0, d - 1);
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int yy = std::clamp(y + dy, 0, h - 1);
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = std::clamp(x + dx, 0, w - 1);
                            const float nb = static_cast<float>(
                                input.voxels[static_cast<std::size_t>(zz) * sliceStride + static_cast<std::size_t>(yy) * w + xx]);
                            const float diff = nb - center;
                            const float wt = spW[k++] * std::exp(diff * diff * inv2Range);
                            sum += nb * wt;
                            wSum += wt;
                        }
                    }
                }
                out.voxels[cIdx] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(sum / std::max(1e-6f, wSum))), 0, 255));
            }
        }
    };

#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int z = 0; z < d; ++z) processSlice(z);
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int z = 0; z < d; ++z) processSlice(z);
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (int z = 0; z < d; ++z) processSlice(z);
    }
#else
    for (int z = 0; z < d; ++z) processSlice(z);
#endif
    return out;
}

Volume medianFilterOpenMP(const Volume& input, int numThreads, OmpSchedule schedule) {
    if (!input.valid()) return input;
    Volume out = input;
    const int w = input.width;
    const int h = input.height;
    const int d = input.depth;
    const std::size_t sliceSize = static_cast<std::size_t>(w) * h;
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    auto processSlice = [&](int z) {
        const std::uint8_t* src = input.voxels.data() + static_cast<std::size_t>(z) * sliceSize;
        std::uint8_t* dst = out.voxels.data() + static_cast<std::size_t>(z) * sliceSize;
        for (int y = 0; y < h; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(h - 1, y + 1);
            for (int x = 0; x < w; ++x) {
                const int xm = std::max(0, x - 1);
                const int xp = std::min(w - 1, x + 1);
                std::uint8_t win[9] = {
                    src[ym * w + xm], src[ym * w + x], src[ym * w + xp],
                    src[y  * w + xm], src[y  * w + x], src[y  * w + xp],
                    src[yp * w + xm], src[yp * w + x], src[yp * w + xp]
                };
                dst[y * w + x] = median9Omp(win);
            }
        }
    };

#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int z = 0; z < d; ++z) processSlice(z);
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int z = 0; z < d; ++z) processSlice(z);
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (int z = 0; z < d; ++z) processSlice(z);
    }
#else
    for (int z = 0; z < d; ++z) processSlice(z);
#endif
    return out;
}

Volume normalizeIntensityOpenMP(const Volume& input, int numThreads, OmpSchedule schedule) {
    if (!input.valid()) return input;
    Volume out = input;
    const long long n = static_cast<long long>(input.voxels.size());
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    std::uint8_t globalMin = 255;
    std::uint8_t globalMax = 0;

#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel num_threads(threads)
    {
        std::uint8_t lMin = 255;
        std::uint8_t lMax = 0;
        #pragma omp for schedule(static)
        for (long long i = 0; i < n; ++i) {
            const std::uint8_t val = input.voxels[static_cast<std::size_t>(i)];
            if (val < lMin) lMin = val;
            if (val > lMax) lMax = val;
        }
        #pragma omp critical
        {
            if (lMin < globalMin) globalMin = lMin;
            if (lMax > globalMax) globalMax = lMax;
        }
    }
#else
    for (long long i = 0; i < n; ++i) {
        const std::uint8_t val = input.voxels[static_cast<std::size_t>(i)];
        if (val < globalMin) globalMin = val;
        if (val > globalMax) globalMax = val;
    }
#endif

    if (globalMax <= globalMin) return out;
    const unsigned int span = static_cast<unsigned int>(globalMax - globalMin);

#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (long long i = 0; i < n; ++i) {
            const unsigned int v = static_cast<unsigned int>(input.voxels[static_cast<std::size_t>(i)] - globalMin);
            out.voxels[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((v * 255u + span / 2u) / span);
        }
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 4096)
        for (long long i = 0; i < n; ++i) {
            const unsigned int v = static_cast<unsigned int>(input.voxels[static_cast<std::size_t>(i)] - globalMin);
            out.voxels[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((v * 255u + span / 2u) / span);
        }
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (long long i = 0; i < n; ++i) {
            const unsigned int v = static_cast<unsigned int>(input.voxels[static_cast<std::size_t>(i)] - globalMin);
            out.voxels[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((v * 255u + span / 2u) / span);
        }
    }
#else
    for (long long i = 0; i < n; ++i) {
        const unsigned int v = static_cast<unsigned int>(input.voxels[static_cast<std::size_t>(i)] - globalMin);
        out.voxels[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((v * 255u + span / 2u) / span);
    }
#endif
    return out;
}

std::array<std::uint32_t, 256> computeHistogramOpenMP(const Volume& input, int numThreads) {
    std::array<std::uint32_t, 256> hist{};
    const long long n = static_cast<long long>(input.voxels.size());
    const int threads = resolveThreads(numThreads);
    (void)threads;

#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel num_threads(threads)
    {
        std::uint32_t localHist[256] = {};
        #pragma omp for schedule(static)
        for (long long i = 0; i < n; ++i) {
            ++localHist[input.voxels[static_cast<std::size_t>(i)]];
        }
        #pragma omp critical
        {
            for (int b = 0; b < 256; ++b) hist[b] += localHist[b];
        }
    }
#else
    for (long long i = 0; i < n; ++i) ++hist[input.voxels[static_cast<std::size_t>(i)]];
#endif
    return hist;
}

std::vector<std::uint8_t> classifyVoxelsOpenMP(const Volume& v,
                                               std::uint8_t softMin,
                                               std::uint8_t boneThreshold,
                                               std::uint8_t denseBoneMin,
                                               int numThreads,
                                               OmpSchedule schedule) {
    const std::uint8_t denseMin = std::max(boneThreshold, denseBoneMin);
    std::vector<std::uint8_t> out(v.voxels.size(), 0);
    const long long n = static_cast<long long>(v.voxels.size());
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    auto classifyOne = [&](std::uint8_t val) -> std::uint8_t {
        if (val >= denseMin) return 3;
        if (val >= boneThreshold) return 2;
        if (val >= softMin) return 1;
        return 0;
    };

#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (long long i = 0; i < n; ++i) {
            out[static_cast<std::size_t>(i)] = classifyOne(v.voxels[static_cast<std::size_t>(i)]);
        }
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 4096)
        for (long long i = 0; i < n; ++i) {
            out[static_cast<std::size_t>(i)] = classifyOne(v.voxels[static_cast<std::size_t>(i)]);
        }
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (long long i = 0; i < n; ++i) {
            out[static_cast<std::size_t>(i)] = classifyOne(v.voxels[static_cast<std::size_t>(i)]);
        }
    }
#else
    for (long long i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] = classifyOne(v.voxels[static_cast<std::size_t>(i)]);
    }
#endif
    return out;
}

std::vector<std::uint8_t> removeIsolatedNoiseOpenMP(const Volume& v,
                                                    const std::vector<std::uint8_t>& mask,
                                                    int minNeighbors,
                                                    int numThreads,
                                                    OmpSchedule schedule) {
    if (!v.valid() || mask.size() != v.voxels.size()) return mask;
    minNeighbors = std::clamp(minNeighbors, 0, 6);
    std::vector<std::uint8_t> out(mask.size(), 0);
    const int w = v.width;
    const int h = v.height;
    const int d = v.depth;
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;
    const int threads = resolveThreads(numThreads);
    (void)threads;
    (void)schedule;

    auto processSlice = [&](int z) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const std::size_t idx = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * w + x;
                if (mask[idx] == 0) continue;
                int cnt = 0;
                if (x > 0     && mask[idx - 1]) ++cnt;
                if (x + 1 < w && mask[idx + 1]) ++cnt;
                if (y > 0     && mask[idx - w]) ++cnt;
                if (y + 1 < h && mask[idx + w]) ++cnt;
                if (z > 0     && mask[idx - sliceStride]) ++cnt;
                if (z + 1 < d && mask[idx + sliceStride]) ++cnt;
                out[idx] = (cnt >= minNeighbors) ? 255u : 0u;
            }
        }
    };

#ifdef SKULLVIEW_HAS_OPENMP
    if (schedule == OmpSchedule::Static) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int z = 0; z < d; ++z) processSlice(z);
    } else if (schedule == OmpSchedule::Dynamic) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int z = 0; z < d; ++z) processSlice(z);
    } else {
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for (int z = 0; z < d; ++z) processSlice(z);
    }
#else
    for (int z = 0; z < d; ++z) processSlice(z);
#endif
    return out;
}

// Parallel 2D slice union-find followed by Z-boundary union merge and parallel mask filtering.
std::vector<std::uint8_t> filterConnectedComponentsOpenMP(const Volume& v,
                                                          const std::vector<std::uint8_t>& mask,
                                                          int minComponentVoxels,
                                                          int numThreads,
                                                          ConnectedComponentStats* outStats) {
    if (outStats) *outStats = {};
    if (!v.valid() || mask.size() != v.voxels.size() || minComponentVoxels <= 1) return mask;

    const int w = v.width;
    const int h = v.height;
    const int d = v.depth;
    const std::size_t n = mask.size();
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;
    const int threads = resolveThreads(numThreads);
    (void)threads;

    std::vector<std::uint32_t> parent(n, 0);
    const long long ln = static_cast<long long>(n);

    // Step 1: Parallel initialization.
#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (long long i = 0; i < ln; ++i) {
        parent[static_cast<std::size_t>(i)] = mask[static_cast<std::size_t>(i)] ? static_cast<std::uint32_t>(i + 1) : 0u;
    }

    auto findRoot = [&](std::uint32_t x) -> std::uint32_t {
        while (parent[x - 1] != x) {
            parent[x - 1] = parent[parent[x - 1] - 1];
            x = parent[x - 1];
        }
        return x;
    };

    auto unite = [&](std::uint32_t a, std::uint32_t b) {
        std::uint32_t ra = findRoot(a);
        std::uint32_t rb = findRoot(b);
        if (ra != rb) {
            if (ra < rb) parent[rb - 1] = ra;
            else parent[ra - 1] = rb;
        }
    };

    // Step 2: Independent per-slice 2D union-find in parallel (no cross-slice races!).
#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
#endif
    for (int z = 0; z < d; ++z) {
        const std::size_t base = static_cast<std::size_t>(z) * sliceStride;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const std::size_t idx = base + static_cast<std::size_t>(y) * w + x;
                if (!mask[idx]) continue;
                const std::uint32_t cur = static_cast<std::uint32_t>(idx + 1);
                if (x > 0 && mask[idx - 1]) unite(cur, cur - 1);
                if (y > 0 && mask[idx - w]) unite(cur, cur - static_cast<std::uint32_t>(w));
            }
        }
    }

    // Step 3: Stitch consecutive slices along Z.
    for (int z = 1; z < d; ++z) {
        const std::size_t base = static_cast<std::size_t>(z) * sliceStride;
        for (std::size_t p = 0; p < sliceStride; ++p) {
            const std::size_t idx = base + p;
            if (mask[idx] && mask[idx - sliceStride]) {
                unite(static_cast<std::uint32_t>(idx + 1),
                      static_cast<std::uint32_t>(idx - sliceStride + 1));
            }
        }
    }

    // Step 4: Flatten roots & count component sizes.
    std::vector<std::uint32_t> counts(n + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        if (parent[i] != 0) {
            const std::uint32_t r = findRoot(parent[i]);
            parent[i] = r;
            ++counts[r];
        }
    }

    // Step 5: Parallel output filtering.
    std::vector<std::uint8_t> out(n, 0);
    long long removed = 0;
#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:removed)
#endif
    for (long long i = 0; i < ln; ++i) {
        const std::uint32_t r = parent[static_cast<std::size_t>(i)];
        if (r != 0) {
            if (static_cast<int>(counts[r]) >= minComponentVoxels) {
                out[static_cast<std::size_t>(i)] = 255u;
            } else {
                ++removed;
            }
        }
    }

    if (outStats) {
        int total = 0, kept = 0;
        for (std::size_t i = 1; i <= n; ++i) {
            if (counts[i] > 0) {
                ++total;
                if (static_cast<int>(counts[i]) >= minComponentVoxels) ++kept;
            }
        }
        outStats->totalComponents = total;
        outStats->keptComponents = kept;
        outStats->removedVoxels = static_cast<std::size_t>(removed);
    }
    return out;
}

VolumeStats computeStatsOpenMP(const Volume& v,
                               std::uint8_t threshold,
                               std::uint8_t softMin,
                               std::uint8_t denseBoneMin,
                               int numThreads) {
    VolumeStats s{};
    if (!v.valid()) return s;

    const std::uint8_t denseMin = std::max(threshold, denseBoneMin);
    const long long n = static_cast<long long>(v.voxels.size());
    const int threads = resolveThreads(numThreads);
    (void)threads;

    std::uint8_t gMin = 255;
    std::uint8_t gMax = 0;
    std::uint64_t gSum = 0;
    std::uint64_t gSumSq = 0;
    std::uint64_t gAbove = 0;
    std::uint64_t gCounts[4] = {0, 0, 0, 0};

#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel num_threads(threads)
    {
        std::uint8_t lMin = 255;
        std::uint8_t lMax = 0;
        std::uint64_t lSum = 0;
        std::uint64_t lSumSq = 0;
        std::uint64_t lAbove = 0;
        std::uint64_t lCounts[4] = {0, 0, 0, 0};

        #pragma omp for schedule(static)
        for (long long i = 0; i < n; ++i) {
            const std::uint8_t val = v.voxels[static_cast<std::size_t>(i)];
            if (val < lMin) lMin = val;
            if (val > lMax) lMax = val;
            lSum += val;
            lSumSq += static_cast<std::uint64_t>(val) * val;
            if (val >= threshold) ++lAbove;
            if (val >= denseMin) ++lCounts[3];
            else if (val >= threshold) ++lCounts[2];
            else if (val >= softMin) ++lCounts[1];
            else ++lCounts[0];
        }

        #pragma omp critical
        {
            if (lMin < gMin) gMin = lMin;
            if (lMax > gMax) gMax = lMax;
            gSum += lSum;
            gSumSq += lSumSq;
            gAbove += lAbove;
            for (int k = 0; k < 4; ++k) gCounts[k] += lCounts[k];
        }
    }
#else
    for (long long i = 0; i < n; ++i) {
        const std::uint8_t val = v.voxels[static_cast<std::size_t>(i)];
        if (val < gMin) gMin = val;
        if (val > gMax) gMax = val;
        gSum += val;
        gSumSq += static_cast<std::uint64_t>(val) * val;
        if (val >= threshold) ++gAbove;
        if (val >= denseMin) ++gCounts[3];
        else if (val >= threshold) ++gCounts[2];
        else if (val >= softMin) ++gCounts[1];
        else ++gCounts[0];
    }
#endif

    const double dn = static_cast<double>(n);
    s.minVal = gMin;
    s.maxVal = gMax;
    s.mean = static_cast<double>(gSum) / dn;
    const double var = std::max(0.0, static_cast<double>(gSumSq) / dn - s.mean * s.mean);
    s.stddev = std::sqrt(var);
    s.aboveThresholdCount = gAbove;
    s.aboveThresholdPercent = (100.0 * static_cast<double>(gAbove)) / dn;
    for (int k = 0; k < 4; ++k) s.classCounts[k] = gCounts[k];
    return s;
}

} // namespace skullview
