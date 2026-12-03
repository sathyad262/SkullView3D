#pragma once

#include "annotations.hpp"

#include <mutex>
#include <string>
#include <vector>

namespace skullview {

enum class LogLevel {
    Info = 0,
    Warning = 1,
    Error = 2
};

struct LogEntry {
    std::string timestamp;
    LogLevel level = LogLevel::Info;
    std::string message;
};

class ActivityLog {
public:
    void add(LogLevel level, const std::string& message);
    std::vector<LogEntry> snapshot() const;
    void clear();

private:
    mutable std::mutex mutex_;
    std::vector<LogEntry> entries_;
};

// Lightweight undoable parameter snapshot for processing/segmentation/reconstruction history.
struct OperationSnapshot {
    std::string description;
    bool enableGaussian = true;
    int gaussianPasses = 1;
    bool enableMedian = false;
    bool enableNormalize = false;
    bool enableIsolatedNoiseRemoval = false;
    bool enableConnectedComponents = false;
    int minComponentVoxels = 250;
    int boneThreshold = 135;
    int softTissueMin = 40;
    int denseBoneMin = 190;
    bool useGpuMarchingCubes = true;
    int smoothIterations = 0;
    float simplifyGridScale = 1.0f;
    float windowCenter = 128.0f;
    float windowWidth = 255.0f;
};

struct ProjectSession {
    std::string datasetType = "Synthetic";
    std::string datasetPath;
    int demoResolution = 96;
    int downsampleFactor = 1;

    OperationSnapshot params;

    int crossX = 48;
    int crossY = 48;
    int crossZ = 48;

    float camYaw = -28.0f;
    float camPitch = 16.0f;
    float camDistance = 3.0f;
    int renderMode = 0;
    float surfaceAlpha = 0.55f;

    int vrPreset = 0;
    float vrOpacity = 1.0f;
    float vrStepSize = 0.006f;

    AnnotationSet annotations;
};

bool saveProjectSession(const ProjectSession& session, const std::string& path, std::string& error);
bool loadProjectSession(const std::string& path, ProjectSession& out, std::string& error);

} // namespace skullview
