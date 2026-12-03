#pragma once

#include "volume.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace skullview {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Vertex {
    Vec3 position;
    Vec3 normal;
    float ao = 1.0f; // Volumetric ambient occlusion [0.2 .. 1.0] for realistic cavity/socket depth
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;
    Vec3 boundsMin{0.0f, 0.0f, 0.0f};
    Vec3 boundsMax{0.0f, 0.0f, 0.0f};
    double buildTimeMs = 0.0;
    int voxelStep = 1;
    std::string methodName = "CPU Marching Tetrahedra";

    std::size_t vertexCount() const { return vertices.size(); }
    std::size_t triangleCount() const { return indices.size() / 3u; }
    bool empty() const { return indices.empty(); }
};

// Recomputes area-weighted smooth vertex normals and updates bounding box.
void recomputeSmoothNormals(Mesh& mesh);

// Computes per-vertex volumetric Ambient Occlusion from the 3D volume/mask so orbital sockets,
// nasal cavity, and cranial recesses shade with natural soft contact shadows.
void computeVolumetricAO(Mesh& mesh, const Volume& volume, const std::vector<std::uint8_t>& mask);

// Reference CPU 3D reconstruction using indexed Marching Tetrahedra (with optional sub-voxel
// scalar linear interpolation when isoValue > 0).
Mesh buildSurfaceMesh(const Volume& volume,
                      const std::vector<std::uint8_t>& mask,
                      int step = 1,
                      float isoValue = -1.0f);

// Volume-preserving Taubin (lambda/mu) mesh smoothing; recomputes smooth vertex normals.
void smoothMesh(Mesh& mesh, int iterations = 2, float lambda = 0.45f, float mu = -0.48f);

// Spatial vertex-clustering mesh simplification (gridCellsPerAxis e.g. 48..192; lower = fewer triangles).
Mesh simplifyMesh(const Mesh& input, int gridCellsPerAxis);

// Exports mesh to Binary STL (.stl) with per-triangle outward normals.
bool exportMeshSTL(const Mesh& mesh, const std::string& path, std::string& error);

// Exports mesh to Wavefront OBJ (.obj) with vertex positions, smooth normals, and indexed faces.
bool exportMeshOBJ(const Mesh& mesh, const std::string& path, std::string& error);

} // namespace skullview
