#include "volume.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace skullview {

namespace {

inline float sdEllipsoid(float x, float y, float z, float cx, float cy, float cz, float rx, float ry, float rz) {
    const float px = (x - cx) / rx;
    const float py = (y - cy) / ry;
    const float pz = (z - cz) / rz;
    const float k0 = std::sqrt(px * px + py * py + pz * pz);
    if (k0 < 1e-6f) return -std::min({rx, ry, rz});
    const float qx = px / rx;
    const float qy = py / ry;
    const float qz = pz / rz;
    const float k1 = std::sqrt(qx * qx + qy * qy + qz * qz);
    return k0 * (k0 - 1.0f) / std::max(k1, 1e-6f);
}

inline float sdCapsule(float x, float y, float z,
                       float ax, float ay, float az,
                       float bx, float by, float bz, float r) {
    const float pax = x - ax, pay = y - ay, paz = z - az;
    const float bax = bx - ax, bay = by - ay, baz = bz - az;
    const float baDot = bax * bax + bay * bay + baz * baz;
    const float h = std::clamp((pax * bax + pay * bay + paz * baz) / std::max(baDot, 1e-6f), 0.0f, 1.0f);
    const float dx = pax - bax * h;
    const float dy = pay - bay * h;
    const float dz = paz - baz * h;
    return std::sqrt(dx * dx + dy * dy + dz * dz) - r;
}

inline float smin(float a, float b, float k) {
    const float h = std::clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return (b * (1.0f - h) + a * h) - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}

inline float smoothstep01(float edge0, float edge1, float x) {
    const float t = std::clamp((x - edge0) / std::max(1e-6f, edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

Volume makeSkullPhantom(SkullPhantomCase caseType, int n) {
    n = std::clamp(n, 24, 256);
    Volume v;
    v.width = n;
    v.height = n;
    v.depth = n;
    // Realistic human cranial span ~200 mm across the volume.
    const float voxelMM = 200.0f / static_cast<float>(n);
    v.spacingX = voxelMM;
    v.spacingY = voxelMM;
    v.spacingZ = voxelMM;
    v.hasPhysicalSpacing = true;
    v.hasCalibratedHU = false; // Keep honest: synthetic 8-bit intensity phantom (not clinical DICOM HU)
    v.hasOrientation = true;
    v.modality = "SYNTH";

    switch (caseType) {
        case SkullPhantomCase::Normal:
            v.seriesDescription = "Anatomical Normal Skull Phantom";
            v.sourcePath = "built-in://01_normal_skull";
            v.sourceType = "01. Normal Skull (Anatomical Phantom)";
            break;
        case SkullPhantomCase::FrontalDepressedFracture:
            v.seriesDescription = "Frontal Depressed Fracture Phantom";
            v.sourcePath = "built-in://02_frontal_depressed_fracture";
            v.sourceType = "02. Frontal Depressed Fracture (Phantom)";
            break;
        case SkullPhantomCase::TemporalLinearFracture:
            v.seriesDescription = "Temporal-Parietal Linear Fracture Phantom";
            v.sourcePath = "built-in://03_temporal_linear_fracture";
            v.sourceType = "03. Temporal Linear Fracture (Phantom)";
            break;
        case SkullPhantomCase::CraniotomyDefect:
            v.seriesDescription = "Parietal Craniotomy Defect Phantom";
            v.sourcePath = "built-in://04_craniotomy_defect";
            v.sourceType = "04. Craniotomy Defect (Phantom)";
            break;
        case SkullPhantomCase::CranioplastyImplant:
            v.seriesDescription = "Cranioplasty Titanium Implant Phantom";
            v.sourcePath = "built-in://05_cranioplasty_implant";
            v.sourceType = "05. Cranioplasty Implant (Phantom)";
            break;
    }

    v.calibrationNote =
        "Smooth anti-aliased educational synthetic CT skull phantom (not clinical patient data; "
        "load real DICOM .dcm or NIfTI .nii scans for calibrated Hounsfield Units).";
    v.voxels.resize(static_cast<std::size_t>(n) * n * n, 0);

    const float c = (n - 1) * 0.5f;
    const float invHalf = 1.0f / (n * 0.48f);
    // Sub-voxel anti-aliasing transition bandwidth (~1.3 voxels) so GPU Marching Cubes
    // linear edge interpolation reconstructs silky-smooth, anatomically accurate surfaces.
    const float aaWidth = 2.4f / static_cast<float>(n);

    for (int z = 0; z < n; ++z) {
        const float pz = (z - c) * invHalf; // -1 (posterior/occiput) .. +1 (anterior/face)
        for (int y = 0; y < n; ++y) {
            const float py = (y - c) * invHalf; // -1 (superior/vertex) .. +1 (inferior/chin)
            for (int x = 0; x < n; ++x) {
                const float px = (x - c) * invHalf; // -1 (left) .. +1 (right)

                // Local inward indentation for Frontal Depressed Fracture case.
                float ex = px, ey = py, ez = pz;
                float fractureCut = 1.0f;
                if (caseType == SkullPhantomCase::FrontalDepressedFracture) {
                    const float dx = px - 0.22f;
                    const float dy = py + 0.34f;
                    const float dz = pz - 0.50f;
                    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (dist < 0.25f) {
                        const float f = 1.0f - dist / 0.25f;
                        const float push = 0.13f * f * f;
                        ex = px * (1.0f - push * 0.55f);
                        ey = py * (1.0f - push * 0.55f);
                        ez = pz + push * 1.15f;
                    }
                    // Fracture rim fissure + radiating linear crack.
                    if (pz > 0.28f && py < 0.02f) {
                        const float ring = std::fabs(dist - 0.23f) - 0.016f;
                        const float line = std::fabs((px - 0.22f) * 0.78f + (py + 0.34f) * 0.62f) - 0.015f;
                        if (px > -0.08f && px < 0.44f && py > -0.66f) {
                            fractureCut = std::min(ring, line);
                        } else {
                            fractureCut = ring;
                        }
                    }
                }

                // 1. Neurocranium (frontal + parietal + occipital + temporal anatomical contour).
                // Slightly narrower frontally, fuller parieto-occipitally.
                const float taperX = 0.62f - 0.08f * std::clamp(ez, -0.5f, 0.8f);
                const float dVault = sdEllipsoid(ex, ey, ez, 0.0f, -0.22f, -0.06f, taperX, 0.58f, 0.74f);
                const float dOcciput = sdEllipsoid(ex, ey, ez, 0.0f, -0.14f, -0.34f, 0.50f, 0.46f, 0.48f);
                const float dNeuroOuter = smin(dVault, dOcciput, 0.10f);

                // Inner endocranial cavity (shell thickness ~0.075 in normalized units ~7.5 mm).
                const float dVaultIn = sdEllipsoid(ex, ey, ez, 0.0f, -0.21f, -0.06f, taperX - 0.078f, 0.50f, 0.66f);
                const float dOcciputIn = sdEllipsoid(ex, ey, ez, 0.0f, -0.14f, -0.32f, 0.42f, 0.39f, 0.41f);
                const float dEndocranium = smin(dVaultIn, dOcciputIn, 0.09f);

                // 2. Supraorbital brow ridge, glabella & lateral orbital rims.
                const float dBrowL = sdCapsule(px, py, pz, -0.35f, -0.08f, 0.52f, -0.05f, -0.09f, 0.65f, 0.072f);
                const float dBrowR = sdCapsule(px, py, pz,  0.35f, -0.08f, 0.52f,  0.05f, -0.09f, 0.65f, 0.072f);
                const float dLatRimL = sdCapsule(px, py, pz, -0.35f, -0.06f, 0.52f, -0.34f, 0.14f, 0.52f, 0.058f);
                const float dLatRimR = sdCapsule(px, py, pz,  0.35f, -0.06f, 0.52f,  0.34f, 0.14f, 0.52f, 0.058f);
                const float dBrow = smin(smin(dBrowL, dBrowR, 0.05f), std::min(dLatRimL, dLatRimR), 0.04f);

                // 3. Facial skeleton: maxilla, bony nasal bridge & upper alveolar arch.
                const float dMaxilla = sdEllipsoid(px, py, pz, 0.0f, 0.25f, 0.45f, 0.35f, 0.24f, 0.29f);
                const float dNasalBridge = sdCapsule(px, py, pz, 0.0f, -0.08f, 0.64f, 0.0f, 0.10f, 0.70f, 0.062f);
                const float dUpperArch = sdEllipsoid(px, py, pz, 0.0f, 0.42f, 0.50f, 0.25f, 0.105f, 0.21f);

                // 4. Zygomatic arches (cheekbones arching laterally from maxilla to temporal bone).
                const float dZygL = sdCapsule(px, py, pz, -0.33f, 0.16f, 0.52f, -0.52f, 0.14f, 0.16f, 0.062f);
                const float dZygR = sdCapsule(px, py, pz,  0.33f, 0.16f, 0.52f,  0.52f, 0.14f, 0.16f, 0.062f);
                const float dZygPostL = sdCapsule(px, py, pz, -0.52f, 0.14f, 0.16f, -0.49f, 0.10f, -0.08f, 0.054f);
                const float dZygPostR = sdCapsule(px, py, pz,  0.52f, 0.14f, 0.16f,  0.49f, 0.10f, -0.08f, 0.054f);
                const float dZygoma = std::min(smin(dZygL, dZygPostL, 0.04f), smin(dZygR, dZygPostR, 0.04f));

                // 5. Mandible (U-shaped lower jaw body, chin protuberance, and ascending rami).
                const float dChin = sdEllipsoid(px, py, pz, 0.0f, 0.66f, 0.49f, 0.17f, 0.11f, 0.15f);
                const float dJawBodyL = sdCapsule(px, py, pz, -0.13f, 0.65f, 0.49f, -0.37f, 0.54f, 0.16f, 0.072f);
                const float dJawBodyR = sdCapsule(px, py, pz,  0.13f, 0.65f, 0.49f,  0.37f, 0.54f, 0.16f, 0.072f);
                const float dRamusL = sdCapsule(px, py, pz, -0.37f, 0.54f, 0.16f, -0.40f, 0.22f, 0.05f, 0.060f);
                const float dRamusR = sdCapsule(px, py, pz,  0.37f, 0.54f, 0.16f,  0.40f, 0.22f, 0.05f, 0.060f);
                const float dMandible = smin(dChin,
                                             std::min(smin(dJawBodyL, dRamusL, 0.05f),
                                                      smin(dJawBodyR, dRamusR, 0.05f)), 0.06f);

                // 6. Mastoid processes (behind ear canal).
                const float dMastL = sdEllipsoid(px, py, pz, -0.44f, 0.22f, -0.18f, 0.09f, 0.14f, 0.11f);
                const float dMastR = sdEllipsoid(px, py, pz,  0.44f, 0.22f, -0.18f, 0.09f, 0.14f, 0.11f);

                // Union outer anatomical bones smoothly.
                float dOuter = smin(dNeuroOuter, dBrow, 0.045f);
                dOuter = smin(dOuter, dMaxilla, 0.055f);
                dOuter = smin(dOuter, dNasalBridge, 0.035f);
                dOuter = smin(dOuter, dUpperArch, 0.035f);
                dOuter = smin(dOuter, dZygoma, 0.042f);
                dOuter = smin(dOuter, std::min(dMastL, dMastR), 0.05f);
                dOuter = smin(dOuter, dMandible, 0.025f);

                // 7. Carve internal cavities & anatomical openings (smooth CSG subtraction).
                // Endocranium + oral/pharyngeal cavity + bilateral orbital cones + piriform nasal cavity + foramen magnum.
                const float dOralCavity = sdEllipsoid(px, py, pz, 0.0f, 0.45f, 0.28f, 0.23f, 0.17f, 0.22f);
                const float dMouthGap = sdEllipsoid(px, py, pz, 0.0f, 0.53f, 0.56f, 0.23f, 0.042f, 0.19f);
                const float dOrbitL = sdEllipsoid(px, py, pz, -0.205f, 0.065f, 0.60f, 0.135f, 0.128f, 0.26f);
                const float dOrbitR = sdEllipsoid(px, py, pz,  0.205f, 0.065f, 0.60f, 0.135f, 0.128f, 0.26f);
                // Pear-shaped piriform nasal aperture (narrower superiorly under nasal bone, wider inferiorly).
                const float nasalHalfW = 0.048f + 0.036f * smoothstep01(0.14f, 0.34f, py);
                const float dNasal = sdEllipsoid(px, py, pz, 0.0f, 0.255f, 0.65f, nasalHalfW, 0.115f, 0.22f);
                const float dForamen = sdEllipsoid(px, py, pz, 0.0f, 0.34f, -0.18f, 0.14f, 0.18f, 0.16f);
                const float dTempFossaL = sdEllipsoid(px, py, pz, -0.37f, 0.16f, 0.22f, 0.10f, 0.13f, 0.18f);
                const float dTempFossaR = sdEllipsoid(px, py, pz,  0.37f, 0.16f, 0.22f, 0.10f, 0.13f, 0.18f);

                float dCarve = std::min(dEndocranium, dOralCavity);
                dCarve = std::min(dCarve, dMouthGap);
                dCarve = std::min(dCarve, std::min(dOrbitL, dOrbitR));
                dCarve = std::min(dCarve, dNasal);
                dCarve = std::min(dCarve, dForamen);
                dCarve = std::min(dCarve, std::min(dTempFossaL, dTempFossaR));

                // Signed distance to cortical bone (negative = inside bone, positive = outside).
                float dBone = smax(dOuter, -dCarve, 0.015f);

                // Apply pathology / surgical cases smoothly via SDF subtraction.
                float dImplant = 1.0f;
                if (caseType == SkullPhantomCase::FrontalDepressedFracture) {
                    dBone = std::max(dBone, -fractureCut);
                } else if (caseType == SkullPhantomCase::TemporalLinearFracture) {
                    if (px < -0.18f && pz > -0.46f && pz < 0.42f && py > -0.60f && py < 0.34f) {
                        const float mainCrack = std::fabs((py + 0.12f) - 0.65f * (pz - 0.02f)) - 0.018f;
                        const float branchCrack = std::fabs((py + 0.24f) + 0.50f * (pz + 0.10f)) - 0.015f;
                        const float cCut = (pz < 0.06f) ? std::min(mainCrack, branchCrack) : mainCrack;
                        dBone = std::max(dBone, -cCut);
                    }
                } else if (caseType == SkullPhantomCase::CraniotomyDefect) {
                    const float dy = (py + 0.28f) / 0.26f;
                    const float dz = (pz + 0.05f) / 0.30f;
                    const float dHole = (std::sqrt(dy * dy + dz * dz) - 1.0f) * 0.28f;
                    if (px < -0.15f) dBone = smax(dBone, -dHole, 0.01f);
                } else if (caseType == SkullPhantomCase::CranioplastyImplant) {
                    const float dy = (py + 0.26f) / 0.25f;
                    const float dz = (pz + 0.04f) / 0.29f;
                    const float rDef = std::sqrt(dy * dy + dz * dz);
                    if (px < -0.18f && rDef < 1.05f) {
                        const float dHole = (rDef - 1.0f) * 0.27f;
                        const float dPlate = std::max(dBone, (rDef - 0.86f) * 0.27f);
                        dImplant = std::min(dImplant, dPlate);
                        dBone = smax(dBone, -dHole, 0.008f);
                    }
                    const float screwCoords[4][2] = {{-0.51f, -0.04f}, {-0.01f, -0.04f}, {-0.26f, -0.33f}, {-0.26f, 0.25f}};
                    for (int s = 0; s < 4; ++s) {
                        const float sy = py - screwCoords[s][0];
                        const float sz = pz - screwCoords[s][1];
                        if (px < -0.22f) {
                            const float dScrew = std::sqrt(sy * sy + sz * sz) - 0.036f;
                            const float dShellBand = std::max(dNeuroOuter - 0.025f, -dEndocranium - 0.015f);
                            dImplant = std::min(dImplant, std::max(dScrew, dShellBand));
                        }
                    }
                }

                // Convert continuous signed distance into smooth CT-like intensity (0..255).
                const float boneMask = 1.0f - smoothstep01(-aaWidth, aaWidth, dBone);
                const float implantMask = 1.0f - smoothstep01(-aaWidth, aaWidth, dImplant);

                // Soft brain parenchyma & thin scalp halo around cranium.
                const float brainMask = 1.0f - smoothstep01(-aaWidth * 1.5f, aaWidth * 1.5f, dEndocranium);
                const float scalpMask = 1.0f - smoothstep01(-aaWidth * 2.0f, aaWidth * 2.0f, dNeuroOuter - 0.045f);

                // Deterministic mild CT quantum noise (reduced so fine smooth edges stay crisp).
                const std::uint32_t h = static_cast<std::uint32_t>(x * 73856093u ^ y * 19349663u ^ z * 83492791u);
                const float noise = static_cast<float>(static_cast<int>(h % 9u) - 4);

                float val = 12.0f + noise * 0.4f;
                if (scalpMask > 0.01f) val = std::max(val, 12.0f + 46.0f * scalpMask + noise * 0.5f);
                if (brainMask > 0.01f) {
                    float tissue = 74.0f;
                    const float ventL = sdEllipsoid(px, py, pz, -0.09f, -0.20f, -0.04f, 0.07f, 0.08f, 0.18f);
                    const float ventR = sdEllipsoid(px, py, pz,  0.09f, -0.20f, -0.04f, 0.07f, 0.08f, 0.18f);
                    if (std::min(ventL, ventR) < 0.0f) tissue = 38.0f;
                    val = val * (1.0f - brainMask) + (tissue + noise * 0.6f) * brainMask;
                }
                if (boneMask > 0.001f) {
                    const float boneVal = 216.0f + noise * 0.6f;
                    val = val * (1.0f - boneMask) + boneVal * boneMask;
                }
                if (implantMask > 0.001f) {
                    const float impVal = 252.0f + noise * 0.3f;
                    val = val * (1.0f - implantMask) + impVal * implantMask;
                }

                // Small salt specks well outside the skull to demonstrate Connected-Component Filtering.
                if (dOuter > 0.25f && (h % 2503u) == 0u) {
                    val = 232.0f;
                }

                // Clear boundary margin (1 voxel) so Marching Cubes boundaries stay closed & clean.
                if (x == 0 || y == 0 || z == 0 || x == n - 1 || y == n - 1 || z == n - 1) {
                    val = 10.0f;
                }

                const int clamped = std::clamp(static_cast<int>(std::lround(val)), 0, 255);
                v.voxels[(static_cast<std::size_t>(z) * n + y) * n + x] = static_cast<std::uint8_t>(clamped);
            }
        }
    }
    return v;
}

Volume makeDemoVolume(int n) {
    return makeSkullPhantom(SkullPhantomCase::Normal, n);
}

Volume downsampleVolume(const Volume& input, int factor) {
    if (!input.valid() || factor <= 1) return input;
    const int nw = std::max(2, input.width / factor);
    const int nh = std::max(2, input.height / factor);
    const int nd = std::max(2, input.depth / factor);

    Volume out = input;
    out.width = nw;
    out.height = nh;
    out.depth = nd;
    out.spacingX = input.spacingX * static_cast<float>(factor);
    out.spacingY = input.spacingY * static_cast<float>(factor);
    out.spacingZ = input.spacingZ * static_cast<float>(factor);

    const std::size_t outCount = static_cast<std::size_t>(nw) * nh * nd;
    out.voxels.assign(outCount, 0);
    const bool hasHu = (input.huValues.size() == input.voxels.size());
    out.huValues.clear();
    if (hasHu) out.huValues.assign(outCount, 0.0f);

    for (int z = 0; z < nd; ++z) {
        for (int y = 0; y < nh; ++y) {
            for (int x = 0; x < nw; ++x) {
                unsigned int sum = 0;
                double sumHu = 0.0;
                int cnt = 0;
                for (int dz = 0; dz < factor && z * factor + dz < input.depth; ++dz) {
                    const int sz = z * factor + dz;
                    for (int dy = 0; dy < factor && y * factor + dy < input.height; ++dy) {
                        const int sy = y * factor + dy;
                        for (int dx = 0; dx < factor && x * factor + dx < input.width; ++dx) {
                            const int sx = x * factor + dx;
                            const std::size_t sIdx = (static_cast<std::size_t>(sz) * input.height + sy) * input.width + sx;
                            sum += input.voxels[sIdx];
                            if (hasHu) sumHu += input.huValues[sIdx];
                            ++cnt;
                        }
                    }
                }
                const std::size_t dIdx = (static_cast<std::size_t>(z) * nh + y) * nw + x;
                out.voxels[dIdx] = static_cast<std::uint8_t>((sum + static_cast<unsigned int>(cnt) / 2u) / static_cast<unsigned int>(cnt));
                if (hasHu) out.huValues[dIdx] = static_cast<float>(sumHu / static_cast<double>(cnt));
            }
        }
    }
    return out;
}

Volume resampleIsotropicTrilinear(const Volume& input, float targetSpacingMM) {
    if (!input.valid()) return input;
    const float sx = (input.spacingX > 1e-5f) ? input.spacingX : 1.0f;
    const float sy = (input.spacingY > 1e-5f) ? input.spacingY : 1.0f;
    const float sz = (input.spacingZ > 1e-5f) ? input.spacingZ : 1.0f;

    float iso = (targetSpacingMM > 1e-5f) ? targetSpacingMM : std::min({sx, sy, sz});

    const float physX = static_cast<float>(input.width - 1) * sx;
    const float physY = static_cast<float>(input.height - 1) * sy;
    const float physZ = static_cast<float>(input.depth - 1) * sz;

    // Guard against exceeding 8 GB RAM (keep resampled volume <= 32M voxels).
    constexpr std::size_t kMaxIsoVoxels = 32ull * 1024ull * 1024ull;
    while (true) {
        const std::size_t nw = static_cast<std::size_t>(std::max(2, static_cast<int>(std::lround(physX / iso)) + 1));
        const std::size_t nh = static_cast<std::size_t>(std::max(2, static_cast<int>(std::lround(physY / iso)) + 1));
        const std::size_t nd = static_cast<std::size_t>(std::max(2, static_cast<int>(std::lround(physZ / iso)) + 1));
        if (nw * nh * nd <= kMaxIsoVoxels) break;
        iso *= 1.15f;
    }

    const int nw = std::max(2, static_cast<int>(std::lround(physX / iso)) + 1);
    const int nh = std::max(2, static_cast<int>(std::lround(physY / iso)) + 1);
    const int nd = std::max(2, static_cast<int>(std::lround(physZ / iso)) + 1);

    Volume out = input;
    out.width = nw;
    out.height = nh;
    out.depth = nd;
    out.spacingX = iso;
    out.spacingY = iso;
    out.spacingZ = iso;
    const std::size_t outCount = static_cast<std::size_t>(nw) * nh * nd;
    out.voxels.assign(outCount, 0);
    const bool hasHu = (input.huValues.size() == input.voxels.size());
    out.huValues.clear();
    if (hasHu) out.huValues.assign(outCount, 0.0f);

    const int iw = input.width, ih = input.height, id = input.depth;
    const std::size_t inSlice = static_cast<std::size_t>(iw) * ih;

    auto trilinearAt = [&](const auto& arr, float fx, float fy, float fz) -> float {
        const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, iw - 1);
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ih - 1);
        const int z0 = std::clamp(static_cast<int>(std::floor(fz)), 0, id - 1);
        const int x1 = std::min(x0 + 1, iw - 1);
        const int y1 = std::min(y0 + 1, ih - 1);
        const int z1 = std::min(z0 + 1, id - 1);
        const float tx = std::clamp(fx - x0, 0.0f, 1.0f);
        const float ty = std::clamp(fy - y0, 0.0f, 1.0f);
        const float tz = std::clamp(fz - z0, 0.0f, 1.0f);

        auto at = [&](int x, int y, int z) -> float {
            return static_cast<float>(arr[static_cast<std::size_t>(z) * inSlice + static_cast<std::size_t>(y) * iw + x]);
        };
        const float c00 = at(x0, y0, z0) * (1.0f - tx) + at(x1, y0, z0) * tx;
        const float c10 = at(x0, y1, z0) * (1.0f - tx) + at(x1, y1, z0) * tx;
        const float c01 = at(x0, y0, z1) * (1.0f - tx) + at(x1, y0, z1) * tx;
        const float c11 = at(x0, y1, z1) * (1.0f - tx) + at(x1, y1, z1) * tx;
        const float c0 = c00 * (1.0f - ty) + c10 * ty;
        const float c1 = c01 * (1.0f - ty) + c11 * ty;
        return c0 * (1.0f - tz) + c1 * tz;
    };

    for (int z = 0; z < nd; ++z) {
        const float fz = (static_cast<float>(z) * iso) / sz;
        for (int y = 0; y < nh; ++y) {
            const float fy = (static_cast<float>(y) * iso) / sy;
            for (int x = 0; x < nw; ++x) {
                const float fx = (static_cast<float>(x) * iso) / sx;
                const std::size_t dstIdx = (static_cast<std::size_t>(z) * nh + y) * nw + x;
                const float vVal = trilinearAt(input.voxels, fx, fy, fz);
                out.voxels[dstIdx] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(vVal)), 0, 255));
                if (hasHu) {
                    out.huValues[dstIdx] = trilinearAt(input.huValues, fx, fy, fz);
                }
            }
        }
    }
    return out;
}

void applyWindowLevel(const Volume& source,
                      std::vector<std::uint8_t>& outVoxels,
                      float windowCenter,
                      float windowWidth) {
    if (!source.valid()) return;
    const std::size_t n = source.voxels.size();
    outVoxels.resize(n);
    const float safeWidth = std::max(1.0f, windowWidth);
    const float lo = windowCenter - safeWidth * 0.5f;
    const float invSpan = 255.0f / safeWidth;

    if (source.hasCalibratedHU && source.huValues.size() == n) {
        for (std::size_t i = 0; i < n; ++i) {
            const float scaled = (source.huValues[i] - lo) * invSpan;
            outVoxels[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(scaled)), 0, 255));
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const float scaled = (static_cast<float>(source.voxels[i]) - lo) * invSpan;
            outVoxels[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(scaled)), 0, 255));
        }
    }
}

bool loadRawVolume(const std::string& path, int w, int h, int d, Volume& out, std::string& error) {
    if (w <= 1 || h <= 1 || d <= 1) {
        error = "RAW volume dimensions must each be greater than 1.";
        return false;
    }
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(d);
    if (count > 512ull * 1024ull * 1024ull) {
        error = "RAW volume exceeds 512 MB safety limit for 8 GB RAM systems.";
        return false;
    }

    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        error = "Cannot open RAW volume file: " + path;
        return false;
    }
    std::vector<std::uint8_t> data(count);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count));
    if (f.gcount() != static_cast<std::streamsize>(count) || f.peek() != EOF) {
        error = "RAW file size does not match " + std::to_string(w) + "x" +
                std::to_string(h) + "x" + std::to_string(d) + " 8-bit voxels.";
        return false;
    }

    Volume vol;
    vol.width = w;
    vol.height = h;
    vol.depth = d;
    vol.voxels = std::move(data);
    vol.sourcePath = path;
    vol.sourceType = "8-bit RAW Volume";
    vol.hasPhysicalSpacing = false;
    vol.hasCalibratedHU = false;
    vol.calibrationNote = "8-bit RAW volume does not contain physical voxel spacing or Hounsfield Unit metadata.";
    out = std::move(vol);
    return true;
}

static void writeLe16(std::ofstream& out, std::uint16_t v) {
    char b[2] = {static_cast<char>(v & 0xFFu), static_cast<char>((v >> 8) & 0xFFu)};
    out.write(b, 2);
}

static void writeLe32(std::ofstream& out, std::uint32_t v) {
    char b[4] = {
        static_cast<char>(v & 0xFFu),
        static_cast<char>((v >> 8) & 0xFFu),
        static_cast<char>((v >> 16) & 0xFFu),
        static_cast<char>((v >> 24) & 0xFFu)
    };
    out.write(b, 4);
}

bool saveSliceStackBMP(const Volume& vol, const std::string& folder, std::string& error) {
    if (!vol.valid()) {
        error = "Cannot export invalid volume.";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::u8path(folder), ec);
    if (ec) {
        error = "Failed to create output folder: " + ec.message();
        return false;
    }

    const std::uint32_t w = static_cast<std::uint32_t>(vol.width);
    const std::uint32_t h = static_cast<std::uint32_t>(vol.height);
    const std::uint32_t rowStride = ((w + 3u) / 4u) * 4u;
    const std::uint32_t pixelBytes = rowStride * h;
    const std::uint32_t paletteBytes = 256u * 4u;
    const std::uint32_t dataOffset = 14u + 40u + paletteBytes;
    const std::uint32_t fileSize = dataOffset + pixelBytes;

    std::vector<std::uint8_t> rowBuf(rowStride, 0);

    for (int z = 0; z < vol.depth; ++z) {
        char name[64];
        std::snprintf(name, sizeof(name), "slice_%04d.bmp", z + 1);
        fs::path filePath = fs::u8path(folder) / name;
        std::ofstream out(filePath, std::ios::binary);
        if (!out) {
            error = "Failed to open BMP for writing: " + filePath.u8string();
            return false;
        }

        out.write("BM", 2);
        writeLe32(out, fileSize);
        writeLe16(out, 0);
        writeLe16(out, 0);
        writeLe32(out, dataOffset);

        writeLe32(out, 40u);
        writeLe32(out, w);
        writeLe32(out, h);
        writeLe16(out, 1u);
        writeLe16(out, 8u);
        writeLe32(out, 0u);
        writeLe32(out, pixelBytes);
        writeLe32(out, 2835u);
        writeLe32(out, 2835u);
        writeLe32(out, 256u);
        writeLe32(out, 256u);

        for (int i = 0; i < 256; ++i) {
            const char entry[4] = {
                static_cast<char>(i),
                static_cast<char>(i),
                static_cast<char>(i),
                0
            };
            out.write(entry, 4);
        }

        const std::size_t sliceOffset = static_cast<std::size_t>(z) * vol.width * vol.height;
        for (int y = vol.height - 1; y >= 0; --y) {
            std::fill(rowBuf.begin(), rowBuf.end(), std::uint8_t{0});
            const std::uint8_t* srcRow = vol.voxels.data() + sliceOffset + static_cast<std::size_t>(y) * vol.width;
            std::copy(srcRow, srcRow + vol.width, rowBuf.begin());
            out.write(reinterpret_cast<const char*>(rowBuf.data()), static_cast<std::streamsize>(rowStride));
        }

        if (!out) {
            error = "Write error while saving slice: " + filePath.u8string();
            return false;
        }
    }
    return true;
}

} // namespace skullview
