#include "pdf_report.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace skullview {

namespace {

std::string pdfEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '(' || c == ')' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c >= 32 && c <= 126) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back(' ');
        }
    }
    return out;
}

struct PdfLine {
    std::string text;
    int fontSize = 10;
    bool bold = false;
};

} // namespace

bool exportProcessingReportPDF(const PdfReportData& data,
                               const std::string& pdfPath,
                               std::string& error) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(pdfPath);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    std::vector<PdfLine> lines;
    auto addH1 = [&](const std::string& t) { lines.push_back({t, 16, true}); };
    auto addH2 = [&](const std::string& t) { lines.push_back({"", 6, false}); lines.push_back({t, 12, true}); };
    auto addBody = [&](const std::string& t) { lines.push_back({t, 9, false}); };

    std::time_t now = std::time(nullptr);
    std::tm tmNow{};
#ifdef _WIN32
    localtime_s(&tmNow, &now);
#else
    localtime_r(&now, &tmNow);
#endif
    char dateBuf[64];
    std::snprintf(dateBuf, sizeof(dateBuf), "%04d-%02d-%02d %02d:%02d:%02d",
                  tmNow.tm_year + 1900, tmNow.tm_mon + 1, tmNow.tm_mday,
                  tmNow.tm_hour, tmNow.tm_min, tmNow.tm_sec);

    addH1("SkullView 3D Professional Edition - Processing Report");
    addBody(std::string("Generated: ") + dateBuf);
    addBody("DISCLAIMER: Educational visualization prototype only. NOT clinically validated for diagnosis or treatment.");

    addH2("1. Dataset & Calibration Summary");
    if (data.volume && data.volume->valid()) {
        const auto& v = *data.volume;
        char b[256];
        std::snprintf(b, sizeof(b), "Source: %s (%s)", v.sourceType.c_str(), v.sourcePath.c_str());
        addBody(b);
        std::snprintf(b, sizeof(b), "Dimensions: %d x %d x %d (%zu voxels, %.2f MB RAM)",
                      v.width, v.height, v.depth, v.voxelCount(), v.memoryMB());
        addBody(b);
        std::snprintf(b, sizeof(b), "Spacing: %.3f x %.3f x %.3f mm (%s) | Calibrated HU: %s",
                      v.spacingX, v.spacingY, v.spacingZ,
                      v.hasPhysicalSpacing ? "Preserved" : "Assumed Isotropic",
                      v.hasCalibratedHU ? "YES" : "NO (8-bit display grayscale)");
        addBody(b);
    }

    if (data.quality && data.quality->valid) {
        addBody("Quality Check: " + data.quality->summary);
    }

    addH2("2. Hardware & Segmentation Results");
    if (data.gpu) {
        char b[256];
        std::snprintf(b, sizeof(b), "GPU: %s | Compute %d.%d | VRAM: %.0f / %.0f MB | Active Backend: %s",
                      data.gpu->name.c_str(), data.gpu->computeMajor, data.gpu->computeMinor,
                      data.gpu->usedMemoryMB, data.gpu->totalMemoryMB, data.backendSummary.c_str());
        addBody(b);
    }
    if (data.stats) {
        char b[256];
        std::snprintf(b, sizeof(b), "Bone Threshold: %d | Segmented Voxels: %llu (%.2f%%) | Mean: %.2f | StdDev: %.2f",
                      data.threshold,
                      static_cast<unsigned long long>(data.stats->aboveThresholdCount),
                      data.stats->aboveThresholdPercent, data.stats->mean, data.stats->stddev);
        addBody(b);
    }

    addH2("3. 3D Surface Reconstruction");
    if (data.mesh) {
        char b[256];
        std::snprintf(b, sizeof(b), "Method: %s | Triangles: %zu | Unique Vertices: %zu | Build Time: %.2f ms",
                      data.mesh->methodName.c_str(), data.mesh->triangleCount(),
                      data.mesh->vertexCount(), data.mesh->buildTimeMs);
        addBody(b);
    }

    if (data.annotations &&
        (!data.annotations->distances.empty() || !data.annotations->angles.empty() || !data.annotations->markers.empty())) {
        addH2("4. Educational Measurements & Annotations");
        const char* unit = (data.volume && data.volume->hasPhysicalSpacing) ? "mm" : "voxels";
        for (const auto& d : data.annotations->distances) {
            const float dist = data.volume ? computeDistanceMM(d, *data.volume) : 0.0f;
            char b[256];
            std::snprintf(b, sizeof(b), "Distance [%s]: %.2f %s  (%.1f,%.1f,%.1f) -> (%.1f,%.1f,%.1f)",
                          d.label.c_str(), dist, unit, d.a.x, d.a.y, d.a.z, d.b.x, d.b.y, d.b.z);
            addBody(b);
        }
        for (const auto& a : data.annotations->angles) {
            const float deg = data.volume ? computeAngleDegrees(a, *data.volume) : 0.0f;
            char b[256];
            std::snprintf(b, sizeof(b), "Angle [%s]: %.2f deg at vertex (%.1f,%.1f,%.1f)",
                          a.label.c_str(), deg, a.vertex.x, a.vertex.y, a.vertex.z);
            addBody(b);
        }
        for (const auto& m : data.annotations->markers) {
            char b[256];
            std::snprintf(b, sizeof(b), "Marker [%s] at (%.1f,%.1f,%.1f): %s",
                          m.label.c_str(), m.pos.x, m.pos.y, m.pos.z, m.note.c_str());
            addBody(b);
        }
    }

    if (data.benchmarks && !data.benchmarks->empty()) {
        addH2("5. Measured Performance Benchmarks (CPU vs OpenMP vs CUDA)");
        addBody("Operation                 | Volume    | CPU(ms) | OMP-D(ms) | CUDA-T(ms) | CUDA-K(ms) | KernSpd | Match");
        addBody("--------------------------------------------------------------------------------------------------------");
        const std::size_t maxRows = std::min<std::size_t>(data.benchmarks->size(), 22u);
        for (std::size_t i = 0; i < maxRows; ++i) {
            const auto& r = (*data.benchmarks)[i];
            const bool ok = r.ompStaticMatchesCpu && r.ompDynamicMatchesCpu && (!r.cudaAvailable || r.cudaMatchesCpu);
            char b[256];
            std::snprintf(b, sizeof(b), "%-25.25s | %-9.9s | %7.3f | %9.3f | %10.3f | %10.3f | %6.2fx | %s",
                          r.operation.c_str(), r.volumeLabel.c_str(),
                          r.cpuMs, r.ompDynamicMs, r.cudaTotalMs, r.cudaKernelMs,
                          r.speedupCudaKernel, ok ? "PASS" : "FAIL");
            addBody(b);
        }
    }

    // Paginate into standard US Letter pages (612 x 792 pt).
    std::vector<std::string> pageStreams;
    std::ostringstream cur;
    int y = 752;
    auto flushPage = [&]() {
        if (!cur.str().empty()) {
            pageStreams.push_back(cur.str());
            cur.str("");
            cur.clear();
        }
        y = 752;
    };

    for (const auto& ln : lines) {
        const int step = ln.fontSize + 5;
        if (y - step < 48) flushPage();
        if (!ln.text.empty()) {
            cur << "BT /" << (ln.bold ? "F2" : "F1") << ' ' << ln.fontSize
                << " Tf 42 " << y << " Td (" << pdfEscape(ln.text) << ") Tj ET\n";
        }
        y -= step;
    }
    flushPage();
    if (pageStreams.empty()) pageStreams.push_back("BT /F1 10 Tf 42 752 Td (Empty Report) Tj ET\n");

    // Assemble PDF 1.4 binary object table with exact xref byte offsets.
    // Objects: 1=Catalog, 2=Pages, 3=Courier(F1), 4=Courier-Bold(F2), then per page: Page obj + Content obj.
    const int numPages = static_cast<int>(pageStreams.size());
    const int totalObjs = 4 + numPages * 2;
    std::vector<std::size_t> offsets(static_cast<std::size_t>(totalObjs + 1), 0);

    std::ostringstream pdf;
    pdf << "%PDF-1.4\n";

    auto beginObj = [&](int id) {
        offsets[static_cast<std::size_t>(id)] = static_cast<std::size_t>(pdf.tellp());
        pdf << id << " 0 obj\n";
    };

    beginObj(1);
    pdf << "<< /Type /Catalog /Pages 2 0 R >>\nendobj\n";

    beginObj(2);
    pdf << "<< /Type /Pages /Kids [";
    for (int i = 0; i < numPages; ++i) {
        pdf << (5 + i * 2) << " 0 R ";
    }
    pdf << "] /Count " << numPages << " >>\nendobj\n";

    beginObj(3);
    pdf << "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n";

    beginObj(4);
    pdf << "<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold >>\nendobj\n";

    for (int i = 0; i < numPages; ++i) {
        const int pageId = 5 + i * 2;
        const int contentId = 6 + i * 2;
        beginObj(pageId);
        pdf << "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            << "/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            << "/Contents " << contentId << " 0 R >>\nendobj\n";

        beginObj(contentId);
        const std::string& st = pageStreams[static_cast<std::size_t>(i)];
        pdf << "<< /Length " << st.size() << " >>\nstream\n" << st << "endstream\nendobj\n";
    }

    const std::size_t xrefPos = static_cast<std::size_t>(pdf.tellp());
    pdf << "xref\n0 " << (totalObjs + 1) << "\n";
    pdf << "0000000000 65535 f \n";
    for (int i = 1; i <= totalObjs; ++i) {
        char entry[32];
        std::snprintf(entry, sizeof(entry), "%010zu 00000 n \n", offsets[static_cast<std::size_t>(i)]);
        pdf << entry;
    }
    pdf << "trailer\n<< /Size " << (totalObjs + 1) << " /Root 1 0 R >>\nstartxref\n" << xrefPos << "\n%%EOF\n";

    std::ofstream out(p, std::ios::binary);
    if (!out) {
        error = "Cannot write PDF file: " + pdfPath;
        return false;
    }
    const std::string bytes = pdf.str();
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

} // namespace skullview
