#include "segmentation.hpp"

#include <algorithm>
#include <cmath>
#include <queue>

namespace skullview {

std::vector<std::uint8_t> thresholdCPU(const Volume& v, std::uint8_t threshold) {
    std::vector<std::uint8_t> out(v.voxels.size(), 0);
    for (std::size_t i = 0; i < v.voxels.size(); ++i) {
        out[i] = (v.voxels[i] >= threshold) ? 255u : 0u;
    }
    return out;
}

std::vector<std::uint8_t> thresholdHU_CPU(const Volume& v, float huThreshold) {
    if (!v.hasCalibratedHU || v.huValues.size() != v.voxels.size()) {
        return thresholdCPU(v, static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(huThreshold)), 0, 255)));
    }
    std::vector<std::uint8_t> out(v.huValues.size(), 0);
    for (std::size_t i = 0; i < v.huValues.size(); ++i) {
        out[i] = (v.huValues[i] >= huThreshold) ? 255u : 0u;
    }
    return out;
}

std::vector<std::uint8_t> classifyVoxelsCPU(const Volume& v,
                                            std::uint8_t softMin,
                                            std::uint8_t boneThreshold,
                                            std::uint8_t denseBoneMin) {
    const std::uint8_t denseMin = std::max(boneThreshold, denseBoneMin);
    std::vector<std::uint8_t> out(v.voxels.size(), 0);
    for (std::size_t i = 0; i < v.voxels.size(); ++i) {
        const std::uint8_t val = v.voxels[i];
        std::uint8_t cls = 0;
        if (val >= denseMin) {
            cls = 3;
        } else if (val >= boneThreshold) {
            cls = 2;
        } else if (val >= softMin) {
            cls = 1;
        }
        out[i] = cls;
    }
    return out;
}

VolumeStats computeStatsCPU(const Volume& v,
                            std::uint8_t threshold,
                            std::uint8_t softMin,
                            std::uint8_t denseBoneMin) {
    VolumeStats s{};
    if (!v.valid()) return s;

    const std::uint8_t denseMin = std::max(threshold, denseBoneMin);
    std::uint8_t mn = 255;
    std::uint8_t mx = 0;
    std::uint64_t sum = 0;
    std::uint64_t sumSq = 0;
    std::uint64_t above = 0;
    std::uint64_t counts[4] = {0, 0, 0, 0};

    for (std::uint8_t val : v.voxels) {
        if (val < mn) mn = val;
        if (val > mx) mx = val;
        sum += val;
        sumSq += static_cast<std::uint64_t>(val) * val;
        if (val >= threshold) ++above;
        if (val >= denseMin) {
            ++counts[3];
        } else if (val >= threshold) {
            ++counts[2];
        } else if (val >= softMin) {
            ++counts[1];
        } else {
            ++counts[0];
        }
    }

    const double n = static_cast<double>(v.voxels.size());
    s.minVal = mn;
    s.maxVal = mx;
    s.mean = static_cast<double>(sum) / n;
    const double var = std::max(0.0, static_cast<double>(sumSq) / n - s.mean * s.mean);
    s.stddev = std::sqrt(var);
    s.aboveThresholdCount = above;
    s.aboveThresholdPercent = (100.0 * static_cast<double>(above)) / n;
    for (int k = 0; k < 4; ++k) s.classCounts[k] = counts[k];
    return s;
}

std::vector<std::uint8_t> removeIsolatedNoiseCPU(const Volume& v,
                                                 const std::vector<std::uint8_t>& mask,
                                                 int minNeighbors) {
    if (!v.valid() || mask.size() != v.voxels.size()) return mask;
    minNeighbors = std::clamp(minNeighbors, 0, 6);
    std::vector<std::uint8_t> out(mask.size(), 0);
    const int w = v.width;
    const int h = v.height;
    const int d = v.depth;
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;

    for (int z = 0; z < d; ++z) {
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
    }
    return out;
}

std::vector<std::uint8_t> filterConnectedComponentsCPU(const Volume& v,
                                                       const std::vector<std::uint8_t>& mask,
                                                       int minComponentVoxels,
                                                       ConnectedComponentStats* outStats) {
    if (outStats) *outStats = {};
    if (!v.valid() || mask.size() != v.voxels.size() || minComponentVoxels <= 1) return mask;

    const int w = v.width;
    const int h = v.height;
    const int d = v.depth;
    const std::size_t n = mask.size();
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;

    std::vector<std::uint32_t> labels(n, 0);
    std::vector<std::uint32_t> compSizes(1, 0); // 1-indexed
    std::vector<std::size_t> queueBuf;
    queueBuf.reserve(4096);

    std::uint32_t nextLabel = 1;
    for (std::size_t i = 0; i < n; ++i) {
        if (mask[i] == 0 || labels[i] != 0) continue;

        const std::uint32_t curLabel = nextLabel++;
        labels[i] = curLabel;
        queueBuf.clear();
        queueBuf.push_back(i);
        std::size_t head = 0;

        while (head < queueBuf.size()) {
            const std::size_t cur = queueBuf[head++];
            const int z = static_cast<int>(cur / sliceStride);
            const std::size_t rem = cur - static_cast<std::size_t>(z) * sliceStride;
            const int y = static_cast<int>(rem / static_cast<std::size_t>(w));
            const int x = static_cast<int>(rem - static_cast<std::size_t>(y) * w);

            auto tryVisit = [&](std::size_t nb) {
                if (mask[nb] != 0 && labels[nb] == 0) {
                    labels[nb] = curLabel;
                    queueBuf.push_back(nb);
                }
            };
            if (x > 0)     tryVisit(cur - 1);
            if (x + 1 < w) tryVisit(cur + 1);
            if (y > 0)     tryVisit(cur - static_cast<std::size_t>(w));
            if (y + 1 < h) tryVisit(cur + static_cast<std::size_t>(w));
            if (z > 0)     tryVisit(cur - sliceStride);
            if (z + 1 < d) tryVisit(cur + sliceStride);
        }

        compSizes.push_back(static_cast<std::uint32_t>(queueBuf.size()));
    }

    std::vector<std::uint8_t> out(n, 0);
    std::size_t removed = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t lbl = labels[i];
        if (lbl != 0) {
            if (static_cast<int>(compSizes[lbl]) >= minComponentVoxels) {
                out[i] = 255u;
            } else {
                ++removed;
            }
        }
    }

    if (outStats) {
        outStats->totalComponents = static_cast<int>(nextLabel - 1);
        int kept = 0;
        for (std::uint32_t lbl = 1; lbl < nextLabel; ++lbl) {
            if (static_cast<int>(compSizes[lbl]) >= minComponentVoxels) ++kept;
        }
        outStats->keptComponents = kept;
        outStats->removedVoxels = removed;
    }
    return out;
}

} // namespace skullview
