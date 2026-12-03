#include "preprocessing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace skullview {

std::vector<std::uint8_t> bgraToGrayscaleCPU(const std::vector<std::uint8_t>& bgra,
                                             std::size_t pixelCount) {
    std::vector<std::uint8_t> out(pixelCount, 0);
    if (bgra.size() < pixelCount * 4u) return out;
    for (std::size_t i = 0; i < pixelCount; ++i) {
        const unsigned int b = bgra[i * 4u + 0u];
        const unsigned int g = bgra[i * 4u + 1u];
        const unsigned int r = bgra[i * 4u + 2u];
        out[i] = static_cast<std::uint8_t>((299u * r + 587u * g + 114u * b) / 1000u);
    }
    return out;
}

Volume gaussianFilterCPU(const Volume& input, int passes) {
    if (!input.valid() || passes <= 0) return input;
    Volume cur = input;
    Volume next = input;
    const int w = input.width;
    const int h = input.height;
    const int d = input.depth;
    const std::size_t sliceSize = static_cast<std::size_t>(w) * h;

    for (int pass = 0; pass < passes; ++pass) {
        for (int z = 0; z < d; ++z) {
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
        }
        std::swap(cur.voxels, next.voxels);
    }
    return cur;
}

Volume gaussianFilter3DCPU(const Volume& input, float sigma) {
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

    std::vector<float> bufA(n), bufB(n);
    for (std::size_t i = 0; i < n; ++i) bufA[i] = static_cast<float>(input.voxels[i]);

    // Pass 1: X
    for (int z = 0; z < d; ++z) {
        for (int y = 0; y < h; ++y) {
            const std::size_t row = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    const int xx = std::clamp(x + k, 0, w - 1);
                    acc += bufA[row + xx] * weights[k + radius];
                }
                bufB[row + x] = acc;
            }
        }
    }
    // Pass 2: Y
    for (int z = 0; z < d; ++z) {
        const std::size_t zOff = static_cast<std::size_t>(z) * sliceStride;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    const int yy = std::clamp(y + k, 0, h - 1);
                    acc += bufB[zOff + static_cast<std::size_t>(yy) * w + x] * weights[k + radius];
                }
                bufA[zOff + static_cast<std::size_t>(y) * w + x] = acc;
            }
        }
    }
    // Pass 3: Z
    Volume out = input;
    for (int z = 0; z < d; ++z) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    const int zz = std::clamp(z + k, 0, d - 1);
                    acc += bufA[static_cast<std::size_t>(zz) * sliceStride + static_cast<std::size_t>(y) * w + x] * weights[k + radius];
                }
                out.voxels[static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(y) * w + x] =
                    static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(acc)), 0, 255));
            }
        }
    }
    return out;
}

Volume bilateralFilter3DCPU(const Volume& input, float spatialSigma, float rangeSigma) {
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

    for (int z = 0; z < d; ++z) {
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
    }
    return out;
}

static inline std::uint8_t median9(std::uint8_t a[9]) {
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

Volume medianFilterCPU(const Volume& input) {
    if (!input.valid()) return input;
    Volume out = input;
    const int w = input.width;
    const int h = input.height;
    const int d = input.depth;
    const std::size_t sliceSize = static_cast<std::size_t>(w) * h;

    for (int z = 0; z < d; ++z) {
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
                dst[y * w + x] = median9(win);
            }
        }
    }
    return out;
}

Volume normalizeIntensityCPU(const Volume& input) {
    if (!input.valid()) return input;
    Volume out = input;
    std::uint8_t mn = 255;
    std::uint8_t mx = 0;
    for (std::uint8_t v : input.voxels) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mx <= mn) return out;
    const unsigned int span = static_cast<unsigned int>(mx - mn);
    for (std::size_t i = 0; i < input.voxels.size(); ++i) {
        const unsigned int scaled = (static_cast<unsigned int>(input.voxels[i] - mn) * 255u + span / 2u) / span;
        out.voxels[i] = static_cast<std::uint8_t>(scaled);
    }
    return out;
}

std::array<std::uint32_t, 256> computeHistogramCPU(const Volume& input) {
    std::array<std::uint32_t, 256> hist{};
    for (std::uint8_t v : input.voxels) {
        ++hist[v];
    }
    return hist;
}

QualityReport validateVolumeQuality(const Volume& v) {
    QualityReport r;
    if (!v.valid()) {
        r.valid = false;
        r.summary = "Invalid or empty volume.";
        r.warnings.push_back("Volume has invalid dimensions or empty voxel buffer.");
        return r;
    }

    r.valid = true;
    std::uint8_t mn = 255;
    std::uint8_t mx = 0;
    double sum = 0.0;
    double sumSq = 0.0;

    const std::size_t slicePixels = v.slicePixelCount();
    for (int z = 0; z < v.depth; ++z) {
        const std::uint8_t* s = v.voxels.data() + static_cast<std::size_t>(z) * slicePixels;
        std::uint8_t sMin = 255;
        std::uint8_t sMax = 0;
        for (std::size_t i = 0; i < slicePixels; ++i) {
            const std::uint8_t val = s[i];
            if (val < sMin) sMin = val;
            if (val > sMax) sMax = val;
            sum += static_cast<double>(val);
            sumSq += static_cast<double>(val) * static_cast<double>(val);
        }
        if (sMin < mn) mn = sMin;
        if (sMax > mx) mx = sMax;
        if (sMin == sMax) ++r.blankSliceCount;
    }

    const double n = static_cast<double>(v.voxels.size());
    r.minIntensity = mn;
    r.maxIntensity = mx;
    r.dynamicRange = static_cast<int>(mx) - static_cast<int>(mn);
    r.meanIntensity = sum / n;
    const double var = std::max(0.0, (sumSq / n) - (r.meanIntensity * r.meanIntensity));
    r.stdIntensity = std::sqrt(var);
    r.estimatedSNR = (r.stdIntensity > 1e-6) ? (r.meanIntensity / r.stdIntensity) : 0.0;

    if (r.dynamicRange < 20) {
        r.warnings.push_back("Very low intensity contrast (dynamic range < 20). Consider enabling normalization.");
    }
    if (r.blankSliceCount > 0) {
        r.warnings.push_back(std::to_string(r.blankSliceCount) + " blank/constant slice(s) detected.");
    }
    if (v.depth < 8) {
        r.warnings.push_back("Few CT slices (< 8); 3D reconstruction vertical resolution will be coarse.");
    }
    if (!v.hasCalibratedHU) {
        r.warnings.push_back("8-bit display grayscale input: calibrated DICOM Hounsfield Units are not preserved.");
    }

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "OK (%dx%dx%d) | Range [%u, %u] | Mean %.1f | Std %.1f | Blank slices: %d",
                  v.width, v.height, v.depth,
                  static_cast<unsigned>(r.minIntensity), static_cast<unsigned>(r.maxIntensity),
                  r.meanIntensity, r.stdIntensity, r.blankSliceCount);
    r.summary = buf;
    return r;
}

} // namespace skullview
