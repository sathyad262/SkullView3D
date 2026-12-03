#include "annotations.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace skullview {

namespace {

constexpr float kRadToDeg = 57.29577951308232f;

std::string sanitizeField(std::string s) {
    for (char& c : s) {
        if (c == '|' || c == '\n' || c == '\r') c = ' ';
    }
    return s;
}

std::vector<std::string> splitPipe(const std::string& line) {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, '|')) {
        parts.push_back(item);
    }
    return parts;
}

} // namespace

float computeDistanceMM(const DistanceMeasurement& m, const Volume& v) {
    const float sx = (v.spacingX > 0.0f) ? v.spacingX : 1.0f;
    const float sy = (v.spacingY > 0.0f) ? v.spacingY : 1.0f;
    const float sz = (v.spacingZ > 0.0f) ? v.spacingZ : 1.0f;
    const float dx = (m.b.x - m.a.x) * sx;
    const float dy = (m.b.y - m.a.y) * sy;
    const float dz = (m.b.z - m.a.z) * sz;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

float computeAngleDegrees(const AngleMeasurement& m, const Volume& v) {
    const float sx = (v.spacingX > 0.0f) ? v.spacingX : 1.0f;
    const float sy = (v.spacingY > 0.0f) ? v.spacingY : 1.0f;
    const float sz = (v.spacingZ > 0.0f) ? v.spacingZ : 1.0f;

    const float u[3] = {(m.a.x - m.vertex.x) * sx, (m.a.y - m.vertex.y) * sy, (m.a.z - m.vertex.z) * sz};
    const float w[3] = {(m.c.x - m.vertex.x) * sx, (m.c.y - m.vertex.y) * sy, (m.c.z - m.vertex.z) * sz};

    const float lu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const float lw = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (lu < 1e-6f || lw < 1e-6f) return 0.0f;
    const float cosVal = std::clamp((u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / (lu * lw), -1.0f, 1.0f);
    return std::acos(cosVal) * kRadToDeg;
}

bool saveAnnotationsFile(const AnnotationSet& set, const std::string& path, std::string& error) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(p);
    if (!out) {
        error = "Could not open annotations file for writing: " + path;
        return false;
    }

    out << "# SkullView3D Annotations v1 (Educational Visualization Only)\n";
    for (const auto& d : set.distances) {
        out << "DIST|" << sanitizeField(d.label) << "|"
            << d.a.x << "|" << d.a.y << "|" << d.a.z << "|"
            << d.b.x << "|" << d.b.y << "|" << d.b.z << "\n";
    }
    for (const auto& a : set.angles) {
        out << "ANG|" << sanitizeField(a.label) << "|"
            << a.a.x << "|" << a.a.y << "|" << a.a.z << "|"
            << a.vertex.x << "|" << a.vertex.y << "|" << a.vertex.z << "|"
            << a.c.x << "|" << a.c.y << "|" << a.c.z << "\n";
    }
    for (const auto& m : set.markers) {
        out << "MARK|" << sanitizeField(m.label) << "|" << sanitizeField(m.note) << "|"
            << m.pos.x << "|" << m.pos.y << "|" << m.pos.z << "|"
            << m.color[0] << "|" << m.color[1] << "|" << m.color[2] << "\n";
    }
    return static_cast<bool>(out);
}

bool loadAnnotationsFile(const std::string& path, AnnotationSet& out, std::string& error) {
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) {
        error = "Could not open annotations file: " + path;
        return false;
    }

    AnnotationSet loaded;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto parts = splitPipe(line);
        if (parts.empty()) continue;
        try {
            if (parts[0] == "DIST" && parts.size() >= 8) {
                DistanceMeasurement d;
                d.label = parts[1];
                d.a = {std::stof(parts[2]), std::stof(parts[3]), std::stof(parts[4])};
                d.b = {std::stof(parts[5]), std::stof(parts[6]), std::stof(parts[7])};
                loaded.distances.push_back(std::move(d));
            } else if (parts[0] == "ANG" && parts.size() >= 11) {
                AngleMeasurement a;
                a.label = parts[1];
                a.a = {std::stof(parts[2]), std::stof(parts[3]), std::stof(parts[4])};
                a.vertex = {std::stof(parts[5]), std::stof(parts[6]), std::stof(parts[7])};
                a.c = {std::stof(parts[8]), std::stof(parts[9]), std::stof(parts[10])};
                loaded.angles.push_back(std::move(a));
            } else if (parts[0] == "MARK" && parts.size() >= 9) {
                RegionMarker m;
                m.label = parts[1];
                m.note = parts[2];
                m.pos = {std::stof(parts[3]), std::stof(parts[4]), std::stof(parts[5])};
                m.color[0] = std::stof(parts[6]);
                m.color[1] = std::stof(parts[7]);
                m.color[2] = std::stof(parts[8]);
                loaded.markers.push_back(std::move(m));
            }
        } catch (...) {
            // Skip malformed line safely.
        }
    }
    out = std::move(loaded);
    return true;
}

} // namespace skullview
