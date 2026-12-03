#pragma once

#include "volume.hpp"

#include <string>
#include <vector>

namespace skullview {

struct VoxelPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct DistanceMeasurement {
    std::string label;
    VoxelPoint a;
    VoxelPoint b;
};

struct AngleMeasurement {
    std::string label;
    VoxelPoint a;
    VoxelPoint vertex;
    VoxelPoint c;
};

struct RegionMarker {
    std::string label;
    std::string note;
    VoxelPoint pos;
    float color[3] = {0.28f, 0.85f, 0.92f};
};

struct AnnotationSet {
    std::vector<DistanceMeasurement> distances;
    std::vector<AngleMeasurement> angles;
    std::vector<RegionMarker> markers;

    void clear() {
        distances.clear();
        angles.clear();
        markers.clear();
    }
};

// Computes physical distance (mm if volume.hasPhysicalSpacing, else voxel units).
float computeDistanceMM(const DistanceMeasurement& m, const Volume& v);

// Computes angle at vertex (in degrees, 0..180) accounting for physical voxel spacing.
float computeAngleDegrees(const AngleMeasurement& m, const Volume& v);

// Persists and reloads annotations & measurements to a readable structured text file.
bool saveAnnotationsFile(const AnnotationSet& set, const std::string& path, std::string& error);
bool loadAnnotationsFile(const std::string& path, AnnotationSet& out, std::string& error);

} // namespace skullview
