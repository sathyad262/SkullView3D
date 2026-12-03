#include "reconstruction.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <unordered_map>

namespace skullview {

namespace {

inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 scale(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(Vec3 a) { return dot(a, a); }

struct EdgeKey {
    std::uint64_t a;
    std::uint64_t b;
    bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& k) const noexcept {
        std::uint64_t h = k.a * 0x9e3779b97f4a7c15ull ^ (k.b + 0xbf58476d1ce4e5b9ull);
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27);
        return static_cast<std::size_t>(h);
    }
};

struct CellKey {
    int x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct CellKeyHash {
    std::size_t operator()(const CellKey& k) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(k.x) * 73856093ull ^
                          static_cast<std::uint64_t>(k.y) * 19349663ull ^
                          static_cast<std::uint64_t>(k.z) * 83492791ull;
        return static_cast<std::size_t>(h);
    }
};

} // namespace

void recomputeSmoothNormals(Mesh& mesh) {
    if (mesh.vertices.empty()) {
        mesh.boundsMin = {0.0f, 0.0f, 0.0f};
        mesh.boundsMax = {0.0f, 0.0f, 0.0f};
        return;
    }

    for (auto& v : mesh.vertices) {
        v.normal = {0.0f, 0.0f, 0.0f};
    }

    const std::size_t triCount = mesh.indices.size() / 3u;
    for (std::size_t t = 0; t < triCount; ++t) {
        const std::uint32_t i0 = mesh.indices[t * 3u + 0u];
        const std::uint32_t i1 = mesh.indices[t * 3u + 1u];
        const std::uint32_t i2 = mesh.indices[t * 3u + 2u];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) continue;
        const Vec3& p0 = mesh.vertices[i0].position;
        const Vec3& p1 = mesh.vertices[i1].position;
        const Vec3& p2 = mesh.vertices[i2].position;
        const Vec3 fn = cross(sub(p1, p0), sub(p2, p0));
        mesh.vertices[i0].normal = add(mesh.vertices[i0].normal, fn);
        mesh.vertices[i1].normal = add(mesh.vertices[i1].normal, fn);
        mesh.vertices[i2].normal = add(mesh.vertices[i2].normal, fn);
    }

    Vec3 bMin{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    Vec3 bMax{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
    for (auto& v : mesh.vertices) {
        const float len = std::sqrt(lengthSq(v.normal));
        if (len > 1e-7f) {
            v.normal = scale(v.normal, 1.0f / len);
        } else {
            v.normal = {0.0f, 1.0f, 0.0f};
        }
        bMin.x = std::min(bMin.x, v.position.x);
        bMin.y = std::min(bMin.y, v.position.y);
        bMin.z = std::min(bMin.z, v.position.z);
        bMax.x = std::max(bMax.x, v.position.x);
        bMax.y = std::max(bMax.y, v.position.y);
        bMax.z = std::max(bMax.z, v.position.z);
    }
    mesh.boundsMin = bMin;
    mesh.boundsMax = bMax;
}

void computeVolumetricAO(Mesh& mesh, const Volume& volume, const std::vector<std::uint8_t>& mask) {
    if (mesh.vertices.empty() || !volume.valid() || mask.size() != volume.voxels.size()) return;

    const int w = volume.width, h = volume.height, d = volume.depth;
    const float sxPhys = (volume.spacingX > 0.0f) ? volume.spacingX : 1.0f;
    const float syPhys = (volume.spacingY > 0.0f) ? volume.spacingY : 1.0f;
    const float szPhys = (volume.spacingZ > 0.0f) ? volume.spacingZ : 1.0f;
    const float extentX = static_cast<float>(w - 1) * sxPhys;
    const float extentY = static_cast<float>(h - 1) * syPhys;
    const float extentZ = static_cast<float>(d - 1) * szPhys;
    const float maxExtent = std::max({extentX, extentY, extentZ, 1e-5f});
    const float normScale = 2.0f / maxExtent;
    const float halfX = 0.5f * extentX * normScale;
    const float halfY = 0.5f * extentY * normScale;
    const float halfZ = 0.5f * extentZ * normScale;
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;

    // 14 uniform hemisphere-test directions (6 axial + 8 diagonal).
    static constexpr float kDirs[14][3] = {
        { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1},
        { 0.577f, 0.577f, 0.577f}, {-0.577f, 0.577f, 0.577f},
        { 0.577f,-0.577f, 0.577f}, {-0.577f,-0.577f, 0.577f},
        { 0.577f, 0.577f,-0.577f}, {-0.577f, 0.577f,-0.577f},
        { 0.577f,-0.577f,-0.577f}, {-0.577f,-0.577f,-0.577f}
    };
    static constexpr float kRadii[3] = {2.2f, 4.5f, 7.5f};

    auto sampleMask = [&](float gx, float gy, float gz) -> bool {
        const int ix = static_cast<int>(std::lround(gx));
        const int iy = static_cast<int>(std::lround(gy));
        const int iz = static_cast<int>(std::lround(gz));
        if (ix < 0 || ix >= w || iy < 0 || iy >= h || iz < 0 || iz >= d) return false;
        return mask[static_cast<std::size_t>(iz) * sliceStride + static_cast<std::size_t>(iy) * w + ix] != 0;
    };

    const long long nVerts = static_cast<long long>(mesh.vertices.size());
#ifdef SKULLVIEW_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < nVerts; ++i) {
        Vertex& v = mesh.vertices[static_cast<std::size_t>(i)];
        const float gx = (v.position.x + halfX) / (sxPhys * normScale);
        const float gy = (halfY - v.position.y) / (syPhys * normScale);
        const float gz = (v.position.z + halfZ) / (szPhys * normScale);

        // Convert outward normal to grid direction (Y is flipped).
        const float nx = v.normal.x;
        const float ny = -v.normal.y;
        const float nz = v.normal.z;

        float occluded = 0.0f;
        float totalW = 0.0f;
        for (int dir = 0; dir < 14; ++dir) {
            const float dx = kDirs[dir][0], dy = kDirs[dir][1], dz = kDirs[dir][2];
            const float nd = dx * nx + dy * ny + dz * nz;
            if (nd <= 0.08f) continue; // Only sample outward hemisphere
            for (int r = 0; r < 3; ++r) {
                const float dist = kRadii[r];
                const float wSample = nd / (1.0f + 0.18f * dist);
                totalW += wSample;
                if (sampleMask(gx + dx * dist, gy + dy * dist, gz + dz * dist)) {
                    occluded += wSample;
                }
            }
        }
        const float occFrac = (totalW > 1e-4f) ? (occluded / totalW) : 0.0f;
        v.ao = std::clamp(1.0f - 0.78f * occFrac, 0.24f, 1.0f);
    }
}

Mesh buildSurfaceMesh(const Volume& volume,
                      const std::vector<std::uint8_t>& mask,
                      int step,
                      float isoValue) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    Mesh mesh;
    step = std::max(1, step);
    mesh.voxelStep = step;
    mesh.methodName = (isoValue >= 0.0f)
        ? "CPU Marching Tetrahedra (Sub-Voxel)"
        : "CPU Marching Tetrahedra (Reference)";

    if (!volume.valid() || mask.size() != volume.voxels.size()) return mesh;

    const int w = volume.width, h = volume.height, d = volume.depth;
    if (w <= step || h <= step || d <= step) return mesh;

    const float sxPhys = (volume.spacingX > 0.0f) ? volume.spacingX : 1.0f;
    const float syPhys = (volume.spacingY > 0.0f) ? volume.spacingY : 1.0f;
    const float szPhys = (volume.spacingZ > 0.0f) ? volume.spacingZ : 1.0f;

    const float extentX = static_cast<float>(w - 1) * sxPhys;
    const float extentY = static_cast<float>(h - 1) * syPhys;
    const float extentZ = static_cast<float>(d - 1) * szPhys;
    const float maxExtent = std::max({extentX, extentY, extentZ, 1e-5f});
    const float normScale = 2.0f / maxExtent;

    const float halfX = 0.5f * extentX * normScale;
    const float halfY = 0.5f * extentY * normScale;
    const float halfZ = 0.5f * extentZ * normScale;

    auto gridPos = [&](int x, int y, int z) -> Vec3 {
        return {
            static_cast<float>(x) * sxPhys * normScale - halfX,
            halfY - static_cast<float>(y) * syPhys * normScale,
            static_cast<float>(z) * szPhys * normScale - halfZ
        };
    };

    auto gridIndex = [&](int x, int y, int z) -> std::uint64_t {
        return (static_cast<std::uint64_t>(z) * static_cast<std::uint64_t>(h) +
                static_cast<std::uint64_t>(y)) * static_cast<std::uint64_t>(w) +
               static_cast<std::uint64_t>(x);
    };

    std::unordered_map<EdgeKey, std::uint32_t, EdgeKeyHash> edgeVertexMap;
    edgeVertexMap.reserve(65536);
    mesh.vertices.reserve(65536);
    mesh.indices.reserve(196608);

    const bool useInterp = (isoValue >= 0.0f);

    auto getOrCreateEdgeVertex = [&](std::uint64_t idxA, const Vec3& posA, float valA,
                                     std::uint64_t idxB, const Vec3& posB, float valB) -> std::uint32_t {
        EdgeKey key = (idxA < idxB) ? EdgeKey{idxA, idxB} : EdgeKey{idxB, idxA};
        auto it = edgeVertexMap.find(key);
        if (it != edgeVertexMap.end()) return it->second;
        const std::uint32_t newId = static_cast<std::uint32_t>(mesh.vertices.size());
        float t = 0.5f;
        if (useInterp) {
            const float denom = valB - valA;
            if (std::fabs(denom) > 1e-4f) {
                t = std::clamp((isoValue - valA) / denom, 0.02f, 0.98f);
            }
        }
        Vertex v{};
        v.position = add(scale(posA, 1.0f - t), scale(posB, t));
        v.ao = 1.0f;
        mesh.vertices.push_back(v);
        edgeVertexMap.emplace(key, newId);
        return newId;
    };

    auto emitOrientedTriangle = [&](std::uint32_t ia, std::uint32_t ib, std::uint32_t ic,
                                    const Vec3& outwardHint) {
        if (ia == ib || ib == ic || ic == ia) return;
        const Vec3& pa = mesh.vertices[ia].position;
        const Vec3& pb = mesh.vertices[ib].position;
        const Vec3& pc = mesh.vertices[ic].position;
        Vec3 faceN = cross(sub(pb, pa), sub(pc, pa));
        if (lengthSq(faceN) < 1e-14f) return;
        if (dot(faceN, outwardHint) < 0.0f) std::swap(ib, ic);
        mesh.indices.push_back(ia);
        mesh.indices.push_back(ib);
        mesh.indices.push_back(ic);
    };

    static constexpr int kTets[6][4] = {
        {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
        {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}
    };
    static constexpr int kCorners[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
    };

    for (int z = 0; z + step < d; z += step) {
        for (int y = 0; y + step < h; y += step) {
            for (int x = 0; x + step < w; x += step) {
                std::array<std::uint64_t, 8> gIdx{};
                std::array<bool, 8> inside{};
                int insideCount = 0;
                for (int c = 0; c < 8; ++c) {
                    const int xx = x + kCorners[c][0] * step;
                    const int yy = y + kCorners[c][1] * step;
                    const int zz = z + kCorners[c][2] * step;
                    gIdx[c] = gridIndex(xx, yy, zz);
                    inside[c] = (mask[static_cast<std::size_t>(gIdx[c])] != 0);
                    if (inside[c]) ++insideCount;
                }
                if (insideCount == 0 || insideCount == 8) continue;

                std::array<Vec3, 8> pos{};
                std::array<float, 8> sval{};
                for (int c = 0; c < 8; ++c) {
                    pos[c] = gridPos(x + kCorners[c][0] * step,
                                     y + kCorners[c][1] * step,
                                     z + kCorners[c][2] * step);
                    sval[c] = static_cast<float>(volume.voxels[static_cast<std::size_t>(gIdx[c])]);
                }

                for (const auto& tet : kTets) {
                    int inIdx[4], outIdx[4];
                    int ni = 0, no = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int c = tet[k];
                        if (inside[c]) inIdx[ni++] = c;
                        else outIdx[no++] = c;
                    }
                    if (ni == 0 || ni == 4) continue;

                    Vec3 inCenter{0, 0, 0}, outCenter{0, 0, 0};
                    for (int i = 0; i < ni; ++i) inCenter = add(inCenter, pos[inIdx[i]]);
                    inCenter = scale(inCenter, 1.0f / static_cast<float>(ni));
                    for (int i = 0; i < no; ++i) outCenter = add(outCenter, pos[outIdx[i]]);
                    outCenter = scale(outCenter, 1.0f / static_cast<float>(no));
                    const Vec3 outward = sub(outCenter, inCenter);

                    auto ev = [&](int a, int b) {
                        return getOrCreateEdgeVertex(gIdx[a], pos[a], sval[a], gIdx[b], pos[b], sval[b]);
                    };

                    if (ni == 1) {
                        emitOrientedTriangle(ev(inIdx[0], outIdx[0]), ev(inIdx[0], outIdx[1]), ev(inIdx[0], outIdx[2]), outward);
                    } else if (ni == 3) {
                        emitOrientedTriangle(ev(outIdx[0], inIdx[0]), ev(outIdx[0], inIdx[1]), ev(outIdx[0], inIdx[2]), outward);
                    } else {
                        const std::uint32_t v00 = ev(inIdx[0], outIdx[0]);
                        const std::uint32_t v01 = ev(inIdx[0], outIdx[1]);
                        const std::uint32_t v10 = ev(inIdx[1], outIdx[0]);
                        const std::uint32_t v11 = ev(inIdx[1], outIdx[1]);
                        emitOrientedTriangle(v00, v01, v10, outward);
                        emitOrientedTriangle(v01, v11, v10, outward);
                    }
                }
            }
        }
    }

    recomputeSmoothNormals(mesh);
    computeVolumetricAO(mesh, volume, mask);

    const auto t1 = std::chrono::high_resolution_clock::now();
    mesh.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return mesh;
}

void smoothMesh(Mesh& mesh, int iterations, float lambda, float mu) {
    if (mesh.empty() || iterations <= 0) return;
    const std::size_t nVerts = mesh.vertices.size();
    std::vector<Vec3> accum(nVerts);
    std::vector<std::uint32_t> counts(nVerts);

    auto applyStep = [&](float factor) {
        std::fill(accum.begin(), accum.end(), Vec3{0.0f, 0.0f, 0.0f});
        std::fill(counts.begin(), counts.end(), 0u);
        const std::size_t nTris = mesh.indices.size() / 3u;
        for (std::size_t t = 0; t < nTris; ++t) {
            const std::uint32_t i0 = mesh.indices[t * 3u + 0u];
            const std::uint32_t i1 = mesh.indices[t * 3u + 1u];
            const std::uint32_t i2 = mesh.indices[t * 3u + 2u];
            const Vec3 p0 = mesh.vertices[i0].position;
            const Vec3 p1 = mesh.vertices[i1].position;
            const Vec3 p2 = mesh.vertices[i2].position;
            accum[i0] = add(accum[i0], add(p1, p2)); counts[i0] += 2;
            accum[i1] = add(accum[i1], add(p0, p2)); counts[i1] += 2;
            accum[i2] = add(accum[i2], add(p0, p1)); counts[i2] += 2;
        }
        for (std::size_t i = 0; i < nVerts; ++i) {
            if (counts[i] == 0) continue;
            const Vec3 avg = scale(accum[i], 1.0f / static_cast<float>(counts[i]));
            const Vec3 delta = sub(avg, mesh.vertices[i].position);
            mesh.vertices[i].position = add(mesh.vertices[i].position, scale(delta, factor));
        }
    };

    for (int it = 0; it < iterations; ++it) {
        applyStep(lambda);
        applyStep(mu);
    }
    recomputeSmoothNormals(mesh);
}

Mesh simplifyMesh(const Mesh& input, int gridCellsPerAxis) {
    if (input.empty() || gridCellsPerAxis < 8) return input;
    const auto t0 = std::chrono::high_resolution_clock::now();

    const Vec3 span = sub(input.boundsMax, input.boundsMin);
    const float maxSpan = std::max({span.x, span.y, span.z, 1e-4f});
    const float invCell = static_cast<float>(gridCellsPerAxis) / maxSpan;

    struct ClusterAccum {
        Vec3 posSum{0.0f, 0.0f, 0.0f};
        float aoSum = 0.0f;
        std::uint32_t count = 0;
        std::uint32_t newIdx = 0;
    };

    std::unordered_map<CellKey, ClusterAccum, CellKeyHash> clusters;
    clusters.reserve(input.vertices.size() / 2u + 64u);
    std::vector<CellKey> vertToCell(input.vertices.size());

    for (std::size_t i = 0; i < input.vertices.size(); ++i) {
        const Vec3& p = input.vertices[i].position;
        CellKey k{
            static_cast<int>(std::floor((p.x - input.boundsMin.x) * invCell)),
            static_cast<int>(std::floor((p.y - input.boundsMin.y) * invCell)),
            static_cast<int>(std::floor((p.z - input.boundsMin.z) * invCell))
        };
        vertToCell[i] = k;
        auto& c = clusters[k];
        c.posSum = add(c.posSum, p);
        c.aoSum += input.vertices[i].ao;
        ++c.count;
    }

    Mesh out;
    out.voxelStep = input.voxelStep;
    out.methodName = input.methodName + " (Decimated)";
    out.vertices.reserve(clusters.size());
    for (auto& kv : clusters) {
        kv.second.newIdx = static_cast<std::uint32_t>(out.vertices.size());
        Vertex v{};
        const float invCnt = 1.0f / static_cast<float>(kv.second.count);
        v.position = scale(kv.second.posSum, invCnt);
        v.ao = kv.second.aoSum * invCnt;
        out.vertices.push_back(v);
    }

    out.indices.reserve(input.indices.size());
    const std::size_t nTris = input.indices.size() / 3u;
    for (std::size_t t = 0; t < nTris; ++t) {
        const std::uint32_t n0 = clusters[vertToCell[input.indices[t * 3u + 0u]]].newIdx;
        const std::uint32_t n1 = clusters[vertToCell[input.indices[t * 3u + 1u]]].newIdx;
        const std::uint32_t n2 = clusters[vertToCell[input.indices[t * 3u + 2u]]].newIdx;
        if (n0 == n1 || n1 == n2 || n2 == n0) continue;
        out.indices.push_back(n0);
        out.indices.push_back(n1);
        out.indices.push_back(n2);
    }

    recomputeSmoothNormals(out);
    const auto t1 = std::chrono::high_resolution_clock::now();
    out.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

bool exportMeshSTL(const Mesh& mesh, const std::string& path, std::string& error) {
    if (mesh.empty()) { error = "Cannot export empty mesh to STL."; return false; }
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(path);
    if (p.has_parent_path()) { std::error_code ec; fs::create_directories(p.parent_path(), ec); }
    std::ofstream out(p, std::ios::binary);
    if (!out) { error = "Cannot open STL file for writing: " + path; return false; }

    char header[80] = {};
    std::snprintf(header, sizeof(header), "SkullView 3D Binary STL Export (Educational Prototype)");
    out.write(header, 80);

    const std::uint32_t nTris = static_cast<std::uint32_t>(mesh.triangleCount());
    out.write(reinterpret_cast<const char*>(&nTris), 4);

    const std::uint16_t attrBytes = 0;
    for (std::uint32_t t = 0; t < nTris; ++t) {
        const Vec3& a = mesh.vertices[mesh.indices[t * 3u + 0u]].position;
        const Vec3& b = mesh.vertices[mesh.indices[t * 3u + 1u]].position;
        const Vec3& c = mesh.vertices[mesh.indices[t * 3u + 2u]].position;
        Vec3 n = cross(sub(b, a), sub(c, a));
        const float len = std::sqrt(lengthSq(n));
        if (len > 1e-7f) n = scale(n, 1.0f / len);
        else n = {0.0f, 1.0f, 0.0f};
        const float floats[12] = {n.x, n.y, n.z, a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z};
        out.write(reinterpret_cast<const char*>(floats), sizeof(floats));
        out.write(reinterpret_cast<const char*>(&attrBytes), 2);
    }
    return static_cast<bool>(out);
}

bool exportMeshOBJ(const Mesh& mesh, const std::string& path, std::string& error) {
    if (mesh.empty()) { error = "Cannot export empty mesh to OBJ."; return false; }
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(path);
    if (p.has_parent_path()) { std::error_code ec; fs::create_directories(p.parent_path(), ec); }
    std::ofstream out(p);
    if (!out) { error = "Cannot open OBJ file for writing: " + path; return false; }

    out << "# SkullView 3D Wavefront OBJ Export (Educational Prototype)\n";
    out << "# Vertices: " << mesh.vertexCount() << " | Triangles: " << mesh.triangleCount() << "\n";
    out << std::fixed << std::setprecision(6);

    for (const auto& v : mesh.vertices) {
        out << "v " << v.position.x << ' ' << v.position.y << ' ' << v.position.z << '\n';
    }
    for (const auto& v : mesh.vertices) {
        out << "vn " << v.normal.x << ' ' << v.normal.y << ' ' << v.normal.z << '\n';
    }
    const std::size_t nTris = mesh.triangleCount();
    for (std::size_t t = 0; t < nTris; ++t) {
        const std::uint32_t i0 = mesh.indices[t * 3u + 0u] + 1u;
        const std::uint32_t i1 = mesh.indices[t * 3u + 1u] + 1u;
        const std::uint32_t i2 = mesh.indices[t * 3u + 2u] + 1u;
        out << "f " << i0 << "//" << i0 << ' ' << i1 << "//" << i1 << ' ' << i2 << "//" << i2 << '\n';
    }
    return static_cast<bool>(out);
}

} // namespace skullview
