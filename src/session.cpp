#include "session.hpp"

#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace skullview {

void ActivityLog::add(LogLevel level, const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::time_t now = std::time(nullptr);
    std::tm tmNow{};
#ifdef _WIN32
    localtime_s(&tmNow, &now);
#else
    localtime_r(&now, &tmNow);
#endif
    char tbuf[32];
    std::snprintf(tbuf, sizeof(tbuf), "%02d:%02d:%02d", tmNow.tm_hour, tmNow.tm_min, tmNow.tm_sec);
    entries_.push_back({tbuf, level, message});
    if (entries_.size() > 500) {
        entries_.erase(entries_.begin(), entries_.begin() + 100);
    }
}

std::vector<LogEntry> ActivityLog::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_;
}

void ActivityLog::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
}

bool saveProjectSession(const ProjectSession& s, const std::string& path, std::string& error) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(p);
    if (!out) {
        error = "Could not open session file for writing: " + path;
        return false;
    }

    out << "# SkullView3D Project Session v2\n";
    out << "datasetType=" << s.datasetType << "\n";
    out << "datasetPath=" << s.datasetPath << "\n";
    out << "demoResolution=" << s.demoResolution << "\n";
    out << "downsampleFactor=" << s.downsampleFactor << "\n";
    out << "enableGaussian=" << (s.params.enableGaussian ? 1 : 0) << "\n";
    out << "gaussianPasses=" << s.params.gaussianPasses << "\n";
    out << "enableMedian=" << (s.params.enableMedian ? 1 : 0) << "\n";
    out << "enableNormalize=" << (s.params.enableNormalize ? 1 : 0) << "\n";
    out << "enableIsolatedNoiseRemoval=" << (s.params.enableIsolatedNoiseRemoval ? 1 : 0) << "\n";
    out << "enableConnectedComponents=" << (s.params.enableConnectedComponents ? 1 : 0) << "\n";
    out << "minComponentVoxels=" << s.params.minComponentVoxels << "\n";
    out << "boneThreshold=" << s.params.boneThreshold << "\n";
    out << "softTissueMin=" << s.params.softTissueMin << "\n";
    out << "denseBoneMin=" << s.params.denseBoneMin << "\n";
    out << "useGpuMarchingCubes=" << (s.params.useGpuMarchingCubes ? 1 : 0) << "\n";
    out << "smoothIterations=" << s.params.smoothIterations << "\n";
    out << "simplifyGridScale=" << s.params.simplifyGridScale << "\n";
    out << "windowCenter=" << s.params.windowCenter << "\n";
    out << "windowWidth=" << s.params.windowWidth << "\n";
    out << "crossX=" << s.crossX << "\n";
    out << "crossY=" << s.crossY << "\n";
    out << "crossZ=" << s.crossZ << "\n";
    out << "camYaw=" << s.camYaw << "\n";
    out << "camPitch=" << s.camPitch << "\n";
    out << "camDistance=" << s.camDistance << "\n";
    out << "renderMode=" << s.renderMode << "\n";
    out << "surfaceAlpha=" << s.surfaceAlpha << "\n";
    out << "vrPreset=" << s.vrPreset << "\n";
    out << "vrOpacity=" << s.vrOpacity << "\n";
    out << "vrStepSize=" << s.vrStepSize << "\n";
    out.close();

    // Save accompanying annotations next to session file.
    std::string annErr;
    saveAnnotationsFile(s.annotations, path + ".annotations.txt", annErr);
    return true;
}

bool loadProjectSession(const std::string& path, ProjectSession& out, std::string& error) {
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) {
        error = "Could not open session file: " + path;
        return false;
    }

    ProjectSession s;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq);
        const std::string v = line.substr(eq + 1);
        try {
            if (k == "datasetType") s.datasetType = v;
            else if (k == "datasetPath") s.datasetPath = v;
            else if (k == "demoResolution") s.demoResolution = std::stoi(v);
            else if (k == "downsampleFactor") s.downsampleFactor = std::stoi(v);
            else if (k == "enableGaussian") s.params.enableGaussian = (std::stoi(v) != 0);
            else if (k == "gaussianPasses") s.params.gaussianPasses = std::stoi(v);
            else if (k == "enableMedian") s.params.enableMedian = (std::stoi(v) != 0);
            else if (k == "enableNormalize") s.params.enableNormalize = (std::stoi(v) != 0);
            else if (k == "enableIsolatedNoiseRemoval") s.params.enableIsolatedNoiseRemoval = (std::stoi(v) != 0);
            else if (k == "enableConnectedComponents") s.params.enableConnectedComponents = (std::stoi(v) != 0);
            else if (k == "minComponentVoxels") s.params.minComponentVoxels = std::stoi(v);
            else if (k == "boneThreshold") s.params.boneThreshold = std::stoi(v);
            else if (k == "softTissueMin") s.params.softTissueMin = std::stoi(v);
            else if (k == "denseBoneMin") s.params.denseBoneMin = std::stoi(v);
            else if (k == "useGpuMarchingCubes") s.params.useGpuMarchingCubes = (std::stoi(v) != 0);
            else if (k == "smoothIterations") s.params.smoothIterations = std::stoi(v);
            else if (k == "simplifyGridScale") s.params.simplifyGridScale = std::stof(v);
            else if (k == "windowCenter") s.params.windowCenter = std::stof(v);
            else if (k == "windowWidth") s.params.windowWidth = std::stof(v);
            else if (k == "crossX") s.crossX = std::stoi(v);
            else if (k == "crossY") s.crossY = std::stoi(v);
            else if (k == "crossZ") s.crossZ = std::stoi(v);
            else if (k == "camYaw") s.camYaw = std::stof(v);
            else if (k == "camPitch") s.camPitch = std::stof(v);
            else if (k == "camDistance") s.camDistance = std::stof(v);
            else if (k == "renderMode") s.renderMode = std::stoi(v);
            else if (k == "surfaceAlpha") s.surfaceAlpha = std::stof(v);
            else if (k == "vrPreset") s.vrPreset = std::stoi(v);
            else if (k == "vrOpacity") s.vrOpacity = std::stof(v);
            else if (k == "vrStepSize") s.vrStepSize = std::stof(v);
        } catch (...) {
        }
    }

    std::string annErr;
    if (std::filesystem::exists(std::filesystem::u8path(path + ".annotations.txt"))) {
        loadAnnotationsFile(path + ".annotations.txt", s.annotations, annErr);
    }
    out = std::move(s);
    return true;
}

} // namespace skullview
