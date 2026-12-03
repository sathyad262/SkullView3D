#include "benchmark.hpp"
#include "cuda_processor.hpp"
#include "gui.hpp"
#include "image_loader.hpp"
#include "openmp_processor.hpp"
#include "pdf_report.hpp"
#include "preprocessing.hpp"
#include "reconstruction.hpp"
#include "segmentation.hpp"
#include "volume.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>

static void printUsage() {
    std::cout << "SkullView 3D Professional Edition - GPU-Accelerated 3D Skull Reconstruction & CT Workstation\n"
              << "Usage:\n"
              << "  SkullView3D.exe                                        (Launch GUI with synthetic phantom)\n"
              << "  SkullView3D.exe --folder <slice_dir> [threshold]       (Launch GUI with CT image stack)\n"
              << "  SkullView3D.exe --dicom <dicom_dir> [threshold]        (Launch GUI with DICOM .dcm series)\n"
              << "  SkullView3D.exe --nifti <file.nii> [threshold]         (Launch GUI with NIfTI-1 volume)\n"
              << "  SkullView3D.exe <file.raw> W H D [threshold]           (Launch GUI with 8-bit RAW volume)\n"
              << "  SkullView3D.exe --benchmark-csv <out.csv> [trials]     (Run 10-op scaling benchmarks & export CSV)\n"
              << "  SkullView3D.exe --export-demo-artifacts <dir>          (Export STL, OBJ, PDF & sample CT slices)\n"
              << "  SkullView3D.exe --capture-screenshots <dir>            (Capture 6 live UI screenshots & exit)\n";
}

int main(int argc, char** argv) {
    using namespace skullview;

    AppLaunchOptions opts;
    if (std::filesystem::exists("shaders/skull.vert")) {
        opts.shaderDir = "shaders";
    } else if (argc > 0) {
        auto exeDir = std::filesystem::u8path(argv[0]).parent_path();
        if (std::filesystem::exists(exeDir / "shaders" / "skull.vert")) {
            opts.shaderDir = (exeDir / "shaders").u8string();
        }
    }

    if (argc >= 2) {
        const std::string arg1 = argv[1];
        if (arg1 == "--help" || arg1 == "-h") {
            printUsage();
            return 0;
        }
        if (arg1 == "--benchmark-csv") {
            const std::string outCsv = (argc >= 3) ? argv[2] : "benchmarks/benchmark_results.csv";
            const int trials = (argc >= 4) ? std::max(1, std::stoi(argv[3])) : 5;
            const auto gpu = queryCudaDevice();
            std::cout << "Running SkullView 3D Pro 10-Operation Scaling Benchmark Suite...\n"
                      << "GPU: " << gpu.name << " (CC " << gpu.computeMajor << "." << gpu.computeMinor
                      << ", VRAM " << static_cast<int>(gpu.usedMemoryMB) << "/" << static_cast<int>(gpu.totalMemoryMB) << " MB)\n"
                      << "OpenMP max threads: " << getOpenMPMaxThreads() << " | Trials: " << trials << "\n";
            auto rows = runScalingBenchmarkSuite(getOpenMPMaxThreads(), trials);
            std::string err;
            if (!exportBenchmarksCSV(rows, outCsv, err)) {
                std::cerr << "CSV export failed: " << err << "\n";
                return 1;
            }
            std::cout << "Exported " << rows.size() << " measured benchmark rows to " << outCsv << "\n";
            return 0;
        }
        if (arg1 == "--export-demo-artifacts") {
            const std::string dir = (argc >= 3) ? argv[2] : "exports";
            Volume v = makeDemoVolume(96);
            auto q = validateVolumeQuality(v);
            auto gpu = queryCudaDevice();
            std::vector<std::uint8_t> mask;
            CudaTimingResult ct{};
            bool okGpu = thresholdCUDA(v, 135, mask, ct);
            if (!okGpu) mask = thresholdOpenMP(v, 135);
            VolumeStats stats = computeStatsCPU(v, 135);
            Mesh mesh;
            if (!gpu.available || !reconstructMarchingCubesCUDA(v, mask, 1, mesh, ct)) {
                mesh = buildSurfaceMesh(v, mask, 1);
            }
            smoothMesh(mesh, 2);
            auto bench = runVolumeBenchmarks(v, 135, getOpenMPMaxThreads(), 3);
            std::string err;
            exportMeshSTL(mesh, dir + "/skull_phantom.stl", err);
            exportMeshOBJ(mesh, dir + "/skull_phantom.obj", err);
            PdfReportData rd{};
            rd.volume = &v; rd.quality = &q; rd.stats = &stats; rd.mesh = &mesh;
            rd.gpu = &gpu; rd.benchmarks = &bench; rd.threshold = 135;
            rd.backendSummary = gpu.available ? ("CUDA GPU (" + gpu.name + ")") : "OpenMP CPU";
            exportProcessingReportPDF(rd, dir + "/skullview_report.pdf", err);
            std::cout << "Exported STL, OBJ, and PDF report to " << dir << "\n";
            return 0;
        }
        if (arg1 == "--generate-dataset-pack") {
            const std::string baseDir = (argc >= 3) ? argv[2] : "data/datasets";
            const int sz = (argc >= 4) ? std::clamp(std::stoi(argv[3]), 48, 128) : 80;
            struct PackItem { SkullPhantomCase c; const char* folder; };
            const PackItem items[5] = {
                {SkullPhantomCase::Normal,                   "01_normal_skull"},
                {SkullPhantomCase::FrontalDepressedFracture, "02_frontal_depressed_fracture"},
                {SkullPhantomCase::TemporalLinearFracture,   "03_temporal_linear_fracture"},
                {SkullPhantomCase::CraniotomyDefect,         "04_craniotomy_defect"},
                {SkullPhantomCase::CranioplastyImplant,      "05_cranioplasty_implant"}
            };
            for (const auto& item : items) {
                Volume v = makeSkullPhantom(item.c, sz);
                std::string err;
                const std::string outDir = baseDir + "/" + item.folder;
                if (!saveSliceStackBMP(v, outDir, err)) {
                    std::cerr << "Failed generating " << outDir << ": " << err << "\n";
                    return 1;
                }
                std::cout << "Generated " << v.depth << " slices (" << sz << "x" << sz << ") -> " << outDir << "\n";
            }
            return 0;
        }
        if (arg1 == "--generate-sample") {
            const std::string outDir = (argc >= 3) ? argv[2] : "data/sample_ct_slices";
            const int sz = (argc >= 4) ? std::clamp(std::stoi(argv[3]), 32, 128) : 64;
            Volume v = makeDemoVolume(sz);
            std::string err;
            if (!saveSliceStackBMP(v, outDir, err)) {
                std::cerr << "Sample generation failed: " << err << "\n";
                return 1;
            }
            std::cout << "Generated " << v.depth << " synthetic CT slices in " << outDir << "\n";
            return 0;
        }
        if (arg1 == "--capture-screenshots") {
            opts.autoScreenshotDir = (argc >= 3) ? argv[2] : "screenshots";
            return runSkullViewGUI(opts);
        }
        if (arg1 == "--folder" && argc >= 3) {
            if (argc >= 4) opts.initialThreshold = std::stoi(argv[3]);
            std::string err;
            if (!loadImageStackFolder(argv[2], opts.initialVolume, err)) {
                std::cerr << "Failed to load CT slice folder: " << err << "\n";
                return 1;
            }
            opts.hasInitialVolume = true;
        } else if (arg1 == "--dicom" && argc >= 3) {
            if (argc >= 4) opts.initialThreshold = std::stoi(argv[3]);
            std::string err;
            if (!loadDicomSeriesFolder(argv[2], opts.initialVolume, err)) {
                std::cerr << "Failed to load DICOM series: " << err << "\n";
                return 1;
            }
            opts.hasInitialVolume = true;
        } else if (arg1 == "--nifti" && argc >= 3) {
            if (argc >= 4) opts.initialThreshold = std::stoi(argv[3]);
            std::string err;
            if (!loadNiftiVolume(argv[2], opts.initialVolume, err)) {
                std::cerr << "Failed to load NIfTI volume: " << err << "\n";
                return 1;
            }
            opts.hasInitialVolume = true;
        } else if (argc >= 5) {
            const int w = std::stoi(argv[2]), h = std::stoi(argv[3]), d = std::stoi(argv[4]);
            if (argc >= 6) opts.initialThreshold = std::stoi(argv[5]);
            std::string err;
            if (!loadRawVolume(arg1, w, h, d, opts.initialVolume, err)) {
                std::cerr << "Failed to load RAW volume: " << err << "\n";
                return 1;
            }
            opts.hasInitialVolume = true;
        } else {
            printUsage();
            return 1;
        }
    }

    return runSkullViewGUI(opts);
}
