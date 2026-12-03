#pragma once

#include "volume.hpp"

#include <string>

namespace skullview {

struct AppLaunchOptions {
    Volume initialVolume;
    bool hasInitialVolume = false;
    int initialThreshold = 135;
    std::string shaderDir = "shaders";
    // When non-empty, renders key GUI views with real data/benchmarks and saves PNGs, then exits.
    std::string autoScreenshotDir;
};

// Launches the interactive GLFW + OpenGL 3.3 + Dear ImGui desktop application.
// Returns 0 on clean exit, non-zero on initialization error.
int runSkullViewGUI(const AppLaunchOptions& options);

} // namespace skullview
