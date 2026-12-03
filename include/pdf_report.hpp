#pragma once

#include "annotations.hpp"
#include "benchmark.hpp"
#include "cuda_processor.hpp"
#include "preprocessing.hpp"
#include "reconstruction.hpp"
#include "volume.hpp"

#include <string>
#include <vector>

namespace skullview {

struct PdfReportData {
    const Volume* volume = nullptr;
    const QualityReport* quality = nullptr;
    const VolumeStats* stats = nullptr;
    const Mesh* mesh = nullptr;
    const CudaDeviceInfo* gpu = nullptr;
    const AnnotationSet* annotations = nullptr;
    const std::vector<BenchmarkRow>* benchmarks = nullptr;
    int threshold = 135;
    std::string backendSummary;
};

// Generates a standards-compliant PDF 1.4 processing & benchmark report directly in C++17.
bool exportProcessingReportPDF(const PdfReportData& data,
                               const std::string& pdfPath,
                               std::string& error);

} // namespace skullview
