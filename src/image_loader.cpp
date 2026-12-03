#include "image_loader.hpp"
#include "cuda_processor.hpp"
#include "preprocessing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <gdiplus.h>
#include <shobjidl.h>
#pragma comment(lib, "gdiplus.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "comdlg32.lib")
#endif

namespace skullview {

bool naturalLessWide(const std::wstring& a, const std::wstring& b) {
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const bool da = std::iswdigit(a[i]) != 0;
        const bool db = std::iswdigit(b[j]) != 0;
        if (da && db) {
            std::size_t ia0 = i;
            while (i < a.size() && a[i] == L'0') ++i;
            std::size_t ib0 = j;
            while (j < b.size() && b[j] == L'0') ++j;

            std::size_t ia1 = i;
            while (ia1 < a.size() && std::iswdigit(a[ia1])) ++ia1;
            std::size_t ib1 = j;
            while (ib1 < b.size() && std::iswdigit(b[ib1])) ++ib1;

            const std::size_t lenA = ia1 - i;
            const std::size_t lenB = ib1 - j;
            if (lenA != lenB) return lenA < lenB;
            for (std::size_t k = 0; k < lenA; ++k) {
                if (a[i + k] != b[j + k]) return a[i + k] < b[j + k];
            }
            const std::size_t fullA = ia1 - ia0;
            const std::size_t fullB = ib1 - ib0;
            if (fullA != fullB) return fullA < fullB;
            i = ia1;
            j = ib1;
        } else {
            const wchar_t ca = static_cast<wchar_t>(std::towlower(a[i]));
            const wchar_t cb = static_cast<wchar_t>(std::towlower(b[j]));
            if (ca != cb) return ca < cb;
            ++i;
            ++j;
        }
    }
    return a.size() < b.size();
}

#ifdef _WIN32
bool loadImageStackFolder(const std::string& folder,
                          Volume& out,
                          std::string& error,
                          std::vector<std::string>* warnings,
                          LoadProgressCallback progressCb,
                          bool useGpuGrayscale) {
    namespace fs = std::filesystem;
    if (warnings) warnings->clear();

    std::vector<fs::path> images;
    try {
        const fs::path dirPath = fs::u8path(folder);
        if (!fs::exists(dirPath) || !fs::is_directory(dirPath)) {
            error = "Folder does not exist or is not a directory: " + folder;
            return false;
        }
        for (const auto& entry : fs::directory_iterator(dirPath)) {
            if (!entry.is_regular_file()) continue;
            std::wstring ext = entry.path().extension().wstring();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
            if (ext == L".png" || ext == L".jpg" || ext == L".jpeg" ||
                ext == L".bmp" || ext == L".tif" || ext == L".tiff") {
                images.push_back(entry.path());
            }
        }
    } catch (const std::exception& e) {
        error = std::string("Cannot read CT folder: ") + e.what();
        return false;
    }

    std::sort(images.begin(), images.end(), [](const fs::path& lhs, const fs::path& rhs) {
        return naturalLessWide(lhs.filename().wstring(), rhs.filename().wstring());
    });

    if (images.size() < 2) {
        error = "Select a folder containing at least 2 PNG, JPG, BMP, or TIFF CT slices.";
        return false;
    }

    Gdiplus::GdiplusStartupInput startupInput;
    ULONG_PTR token = 0;
    if (Gdiplus::GdiplusStartup(&token, &startupInput, nullptr) != Gdiplus::Ok) {
        error = "Could not initialize Windows GDI+ image decoder.";
        return false;
    }

    int width = 0;
    int height = 0;
    const int totalSlices = static_cast<int>(images.size());
    std::vector<std::uint8_t> voxels;
    std::vector<std::uint8_t> bgraSlice;
    std::vector<std::uint8_t> graySlice;
    bool success = true;
    int blankSlices = 0;

    {
        for (int s = 0; s < totalSlices; ++s) {
            const fs::path& file = images[static_cast<std::size_t>(s)];
            if (progressCb) {
                progressCb(s, totalSlices, file.filename().u8string());
            }

            Gdiplus::Bitmap bitmap(file.c_str());
            if (bitmap.GetLastStatus() != Gdiplus::Ok) {
                error = "Could not decode image: " + file.u8string();
                success = false;
                break;
            }

            const int w = static_cast<int>(bitmap.GetWidth());
            const int h = static_cast<int>(bitmap.GetHeight());
            if (w <= 1 || h <= 1) {
                error = "Image dimensions are too small (" + std::to_string(w) + "x" +
                        std::to_string(h) + "): " + file.filename().u8string();
                success = false;
                break;
            }

            if (width == 0) {
                width = w;
                height = h;
                const std::size_t totalVoxels = static_cast<std::size_t>(width) *
                                                static_cast<std::size_t>(height) *
                                                static_cast<std::size_t>(totalSlices);
                if (totalVoxels > 512ull * 1024ull * 1024ull) {
                    error = "CT stack exceeds 512 MB memory limit (" +
                            std::to_string(width) + "x" + std::to_string(height) + "x" +
                            std::to_string(totalSlices) + "). Downsample slices for an 8 GB RAM machine.";
                    success = false;
                    break;
                }
                voxels.resize(totalVoxels);
                bgraSlice.resize(static_cast<std::size_t>(width) * height * 4u);
                graySlice.resize(static_cast<std::size_t>(width) * height);
            } else if (w != width || h != height) {
                error = "Dimension mismatch at " + file.filename().u8string() + ": expected " +
                        std::to_string(width) + "x" + std::to_string(height) + ", got " +
                        std::to_string(w) + "x" + std::to_string(h) + ".";
                success = false;
                break;
            }

            Gdiplus::Rect rect(0, 0, w, h);
            Gdiplus::BitmapData bmpData{};
            if (bitmap.LockBits(&rect, Gdiplus::ImageLockModeRead, PixelFormat32bppARGB, &bmpData) != Gdiplus::Ok) {
                error = "Failed to lock pixel buffer for: " + file.filename().u8string();
                success = false;
                break;
            }

            const int stride = bmpData.Stride;
            const auto* scan0 = static_cast<const std::uint8_t*>(bmpData.Scan0);
            for (int y = 0; y < h; ++y) {
                const std::uint8_t* srcRow = (stride >= 0)
                    ? (scan0 + static_cast<std::size_t>(y) * static_cast<std::size_t>(stride))
                    : (scan0 + static_cast<std::size_t>(h - 1 - y) * static_cast<std::size_t>(-stride));
                std::memcpy(bgraSlice.data() + static_cast<std::size_t>(y) * w * 4u,
                            srcRow,
                            static_cast<std::size_t>(w) * 4u);
            }
            bitmap.UnlockBits(&bmpData);

            const std::size_t slicePixels = static_cast<std::size_t>(w) * h;
            bool usedGpu = false;
            if (useGpuGrayscale) {
                CudaTimingResult timing{};
                if (convertBgraToGrayscaleCUDA(bgraSlice, slicePixels, graySlice, timing)) {
                    usedGpu = true;
                }
            }
            if (!usedGpu) {
                graySlice = bgraToGrayscaleCPU(bgraSlice, slicePixels);
            }

            auto [mn, mx] = std::minmax_element(graySlice.begin(), graySlice.end());
            if (mn != graySlice.end() && *mn == *mx) {
                ++blankSlices;
            }

            std::memcpy(voxels.data() + static_cast<std::size_t>(s) * slicePixels,
                        graySlice.data(),
                        slicePixels);
        }
    }

    Gdiplus::GdiplusShutdown(token);
    if (!success) return false;

    if (progressCb) {
        progressCb(totalSlices, totalSlices, "Complete");
    }
    if (warnings && blankSlices > 0) {
        warnings->push_back(std::to_string(blankSlices) +
                            " slice(s) have uniform intensity (possible blank/padding slices).");
    }

    Volume vol;
    vol.width = width;
    vol.height = height;
    vol.depth = totalSlices;
    vol.spacingX = 1.0f;
    vol.spacingY = 1.0f;
    vol.spacingZ = 1.0f;
    vol.hasPhysicalSpacing = false;
    vol.hasCalibratedHU = false;
    vol.hasOrientation = false;
    vol.modality = "IMG";
    vol.voxels = std::move(voxels);
    vol.sourcePath = folder;
    vol.sourceType = "8-bit CT Image Stack";
    vol.calibrationNote =
        "Loaded from 8-bit PNG/JPG/BMP/TIFF image exports. These files store display grayscale "
        "intensities (0-255) and do NOT preserve calibrated DICOM Hounsfield Units, window/level, "
        "patient orientation, or physical voxel spacing.";
    out = std::move(vol);
    return true;
}

std::string browseForFolderDialog(void* ownerHwnd) {
    std::string result;
    HRESULT hrInit = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    const bool didInit = SUCCEEDED(hrInit);

    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_PPV_ARGS(&dialog)))) {
        DWORD opts = 0;
        if (SUCCEEDED(dialog->GetOptions(&opts))) {
            dialog->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        }
        dialog->SetTitle(L"Select CT / DICOM Folder");
        if (SUCCEEDED(dialog->Show(static_cast<HWND>(ownerHwnd)))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item))) {
                PWSTR widePath = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &widePath)) && widePath) {
                    int bytes = WideCharToMultiByte(CP_UTF8, 0, widePath, -1, nullptr, 0, nullptr, nullptr);
                    if (bytes > 1) {
                        result.resize(static_cast<std::size_t>(bytes - 1));
                        WideCharToMultiByte(CP_UTF8, 0, widePath, -1, result.data(), bytes, nullptr, nullptr);
                    }
                    CoTaskMemFree(widePath);
                }
                item->Release();
            }
        }
        dialog->Release();
    }

    if (didInit) CoUninitialize();
    return result;
}

std::string browseForFileDialog(const wchar_t* filter, void* ownerHwnd) {
    wchar_t fileBuf[MAX_PATH * 4] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = static_cast<HWND>(ownerHwnd);
    ofn.lpstrFilter = filter ? filter : L"All Files (*.*)\0*.*\0";
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = static_cast<DWORD>(sizeof(fileBuf) / sizeof(fileBuf[0]));
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&ofn)) return {};

    int bytes = WideCharToMultiByte(CP_UTF8, 0, fileBuf, -1, nullptr, 0, nullptr, nullptr);
    if (bytes <= 1) return {};
    std::string out(static_cast<std::size_t>(bytes - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, fileBuf, -1, out.data(), bytes, nullptr, nullptr);
    return out;
}

std::string saveFileDialog(const wchar_t* filter, const wchar_t* defaultExt, void* ownerHwnd) {
    wchar_t fileBuf[MAX_PATH * 4] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = static_cast<HWND>(ownerHwnd);
    ofn.lpstrFilter = filter ? filter : L"All Files (*.*)\0*.*\0";
    ofn.lpstrDefExt = defaultExt;
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = static_cast<DWORD>(sizeof(fileBuf) / sizeof(fileBuf[0]));
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetSaveFileNameW(&ofn)) return {};

    int bytes = WideCharToMultiByte(CP_UTF8, 0, fileBuf, -1, nullptr, 0, nullptr, nullptr);
    if (bytes <= 1) return {};
    std::string out(static_cast<std::size_t>(bytes - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, fileBuf, -1, out.data(), bytes, nullptr, nullptr);
    return out;
}
#else
bool loadImageStackFolder(const std::string&, Volume&, std::string& error,
                          std::vector<std::string>*, LoadProgressCallback, bool) {
    error = "Folder image loading requires Windows GDI+.";
    return false;
}
std::string browseForFolderDialog(void*) { return {}; }
std::string browseForFileDialog(const wchar_t*, void*) { return {}; }
std::string saveFileDialog(const wchar_t*, const wchar_t*, void*) { return {}; }
#endif

// ---------------- Native DICOM Part-10 Series Loader ----------------

namespace {

inline std::uint16_t readU16LE(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}

inline std::uint32_t readU32LE(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::string trimDicomString(const std::uint8_t* data, std::size_t len) {
    std::string s(reinterpret_cast<const char*>(data), len);
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ' || s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    std::size_t start = 0;
    while (start < s.size() && s[start] == ' ') ++start;
    return s.substr(start);
}

std::vector<float> parseDicomFloats(const std::string& s) {
    std::vector<float> vals;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, '\\')) {
        try {
            vals.push_back(std::stof(tok));
        } catch (...) {
        }
    }
    return vals;
}

bool isLongExplicitVR(const char vr[2]) {
    const char* longVRs[] = {"OB", "OD", "OF", "OL", "OW", "SQ", "UC", "UN", "UR", "UT"};
    for (const char* lv : longVRs) {
        if (vr[0] == lv[0] && vr[1] == lv[1]) return true;
    }
    return false;
}

bool looksLikeKnownVR(const char vr[2]) {
    return (vr[0] >= 'A' && vr[0] <= 'Z') && (vr[1] >= 'A' && vr[1] <= 'Z');
}

struct DicomSliceData {
    std::filesystem::path filePath;
    int rows = 0;
    int cols = 0;
    int bitsAllocated = 16;
    int pixelRep = 0; // 0 = unsigned, 1 = signed
    int samplesPerPixel = 1;
    int instanceNumber = 0;
    bool hasImagePos = false;
    float posZ = 0.0f;
    float spacingX = 1.0f;
    float spacingY = 1.0f;
    float sliceThickness = 1.0f;
    bool hasPixelSpacing = false;
    bool hasOrientation = false;
    std::array<float, 6> orientation = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    float rescaleSlope = 1.0f;
    float rescaleIntercept = 0.0f;
    bool hasWindow = false;
    float windowCenter = 400.0f;
    float windowWidth = 1800.0f;
    std::string modality = "CT";
    std::string seriesDesc;
    std::string transferSyntax;
    std::vector<float> huPixels;
};

bool parseDicomFile(const std::filesystem::path& path, DicomSliceData& out, std::string& error) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        error = "Cannot open DICOM file: " + path.u8string();
        return false;
    }
    const std::streamsize fileSize = f.tellg();
    if (fileSize < 132) {
        error = "File too small to be a DICOM Part-10 file: " + path.filename().u8string();
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(fileSize));
    f.read(reinterpret_cast<char*>(buf.data()), fileSize);

    if (std::memcmp(buf.data() + 128, "DICM", 4) != 0) {
        error = "Missing DICM Part-10 preamble in: " + path.filename().u8string();
        return false;
    }

    out = {};
    out.filePath = path;

    std::size_t pos = 132;
    bool implicitVR = false;

    while (pos + 8 <= buf.size()) {
        const std::uint16_t group = readU16LE(buf.data() + pos);
        const std::uint16_t elem = readU16LE(buf.data() + pos + 2);
        pos += 4;

        // Meta header (group 0x0002) is always Explicit VR Little-Endian.
        bool useExplicit = (group == 0x0002) || !implicitVR;
        char vr[2] = {'U', 'N'};
        std::uint32_t length = 0;

        if (group == 0xFFFE) {
            // Sequence item delimiter tags have no VR.
            if (pos + 4 > buf.size()) break;
            length = readU32LE(buf.data() + pos);
            pos += 4;
            if (length != 0xFFFFFFFFu && pos + length <= buf.size()) pos += length;
            continue;
        }

        if (useExplicit && pos + 2 <= buf.size() &&
            looksLikeKnownVR(reinterpret_cast<const char*>(buf.data() + pos))) {
            vr[0] = static_cast<char>(buf[pos]);
            vr[1] = static_cast<char>(buf[pos + 1]);
            pos += 2;
            if (isLongExplicitVR(vr)) {
                if (pos + 6 > buf.size()) break;
                pos += 2; // reserved
                length = readU32LE(buf.data() + pos);
                pos += 4;
            } else {
                if (pos + 2 > buf.size()) break;
                length = readU16LE(buf.data() + pos);
                pos += 2;
            }
        } else {
            if (pos + 4 > buf.size()) break;
            length = readU32LE(buf.data() + pos);
            pos += 4;
        }

        // Undefined length sequence/encapsulated pixel data.
        if (length == 0xFFFFFFFFu) {
            if (group == 0x7FE0 && elem == 0x0010) {
                error = "Compressed/encapsulated DICOM PixelData (" + out.transferSyntax +
                        ") is not supported natively. Decompress with dcmdjpeg or convert via dcm2niix -z n.";
                return false;
            }
            // Scan forward for sequence delimitation tag (FFFE,E0DD).
            while (pos + 8 <= buf.size()) {
                if (readU16LE(buf.data() + pos) == 0xFFFE && readU16LE(buf.data() + pos + 2) == 0xE0DD) {
                    pos += 8;
                    break;
                }
                ++pos;
            }
            continue;
        }

        if (pos + length > buf.size()) break;
        const std::uint8_t* valPtr = buf.data() + pos;
        pos += length;

        if (group == 0x0002 && elem == 0x0010) {
            out.transferSyntax = trimDicomString(valPtr, length);
            if (out.transferSyntax == "1.2.840.10008.1.2") {
                implicitVR = true;
            } else if (out.transferSyntax == "1.2.840.10008.1.2.1") {
                implicitVR = false;
            } else if (out.transferSyntax == "1.2.840.10008.1.2.2") {
                error = "Explicit VR Big-Endian DICOM transfer syntax is unsupported.";
                return false;
            } else if (!out.transferSyntax.empty()) {
                error = "Compressed DICOM Transfer Syntax (" + out.transferSyntax +
                        ") detected. Please decompress using dcmdjpeg or dcm2niix -z n.";
                return false;
            }
        } else if (group == 0x0008 && elem == 0x0060) {
            out.modality = trimDicomString(valPtr, length);
        } else if (group == 0x0008 && elem == 0x103E) {
            out.seriesDesc = trimDicomString(valPtr, length);
        } else if (group == 0x0018 && elem == 0x0050) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (!v.empty() && v[0] > 0.0f) out.sliceThickness = v[0];
        } else if (group == 0x0020 && elem == 0x0013) {
            try { out.instanceNumber = std::stoi(trimDicomString(valPtr, length)); } catch (...) {}
        } else if (group == 0x0020 && elem == 0x0032) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (v.size() >= 3) {
                out.hasImagePos = true;
                out.posZ = v[2];
            }
        } else if (group == 0x0020 && elem == 0x0037) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (v.size() >= 6) {
                out.hasOrientation = true;
                for (int k = 0; k < 6; ++k) out.orientation[k] = v[k];
            }
        } else if (group == 0x0028 && elem == 0x0002 && length >= 2) {
            out.samplesPerPixel = readU16LE(valPtr);
        } else if (group == 0x0028 && elem == 0x0010 && length >= 2) {
            out.rows = readU16LE(valPtr);
        } else if (group == 0x0028 && elem == 0x0011 && length >= 2) {
            out.cols = readU16LE(valPtr);
        } else if (group == 0x0028 && elem == 0x0030) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (v.size() >= 2 && v[0] > 0.0f && v[1] > 0.0f) {
                out.spacingY = v[0];
                out.spacingX = v[1];
                out.hasPixelSpacing = true;
            }
        } else if (group == 0x0028 && elem == 0x0100 && length >= 2) {
            out.bitsAllocated = readU16LE(valPtr);
        } else if (group == 0x0028 && elem == 0x0103 && length >= 2) {
            out.pixelRep = readU16LE(valPtr);
        } else if (group == 0x0028 && elem == 0x1050) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (!v.empty()) { out.windowCenter = v[0]; out.hasWindow = true; }
        } else if (group == 0x0028 && elem == 0x1051) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (!v.empty() && v[0] > 0.0f) { out.windowWidth = v[0]; out.hasWindow = true; }
        } else if (group == 0x0028 && elem == 0x1052) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (!v.empty()) out.rescaleIntercept = v[0];
        } else if (group == 0x0028 && elem == 0x1053) {
            auto v = parseDicomFloats(trimDicomString(valPtr, length));
            if (!v.empty() && v[0] != 0.0f) out.rescaleSlope = v[0];
        } else if (group == 0x7FE0 && elem == 0x0010) {
            if (out.rows <= 1 || out.cols <= 1 || out.samplesPerPixel != 1) {
                error = "Unsupported DICOM pixel geometry in: " + path.filename().u8string();
                return false;
            }
            const std::size_t pixelCount = static_cast<std::size_t>(out.rows) * out.cols;
            out.huPixels.resize(pixelCount);
            if (out.bitsAllocated == 16) {
                if (length < pixelCount * 2u) {
                    error = "Truncated 16-bit DICOM PixelData in: " + path.filename().u8string();
                    return false;
                }
                for (std::size_t i = 0; i < pixelCount; ++i) {
                    const std::uint16_t rawU = readU16LE(valPtr + i * 2u);
                    const float rawF = (out.pixelRep != 0)
                        ? static_cast<float>(static_cast<std::int16_t>(rawU))
                        : static_cast<float>(rawU);
                    out.huPixels[i] = rawF * out.rescaleSlope + out.rescaleIntercept;
                }
            } else if (out.bitsAllocated == 8) {
                if (length < pixelCount) {
                    error = "Truncated 8-bit DICOM PixelData in: " + path.filename().u8string();
                    return false;
                }
                for (std::size_t i = 0; i < pixelCount; ++i) {
                    out.huPixels[i] = static_cast<float>(valPtr[i]) * out.rescaleSlope + out.rescaleIntercept;
                }
            } else {
                error = "Unsupported BitsAllocated (" + std::to_string(out.bitsAllocated) + ") in DICOM.";
                return false;
            }
            break;
        }
    }

    if (out.huPixels.empty()) {
        error = "No PixelData tag (7FE0,0010) found in: " + path.filename().u8string();
        return false;
    }
    return true;
}

void writeDicomTagExplicit(std::vector<std::uint8_t>& out,
                           std::uint16_t group,
                           std::uint16_t elem,
                           const char vr[2],
                           const void* data,
                           std::uint32_t len) {
    auto pushU16 = [&](std::uint16_t v) {
        out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    };
    auto pushU32 = [&](std::uint32_t v) {
        out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
    };
    const bool padOdd = (len % 2u) != 0;
    const std::uint32_t paddedLen = len + (padOdd ? 1u : 0u);
    pushU16(group);
    pushU16(elem);
    out.push_back(static_cast<std::uint8_t>(vr[0]));
    out.push_back(static_cast<std::uint8_t>(vr[1]));
    if (isLongExplicitVR(vr)) {
        pushU16(0);
        pushU32(paddedLen);
    } else {
        pushU16(static_cast<std::uint16_t>(paddedLen));
    }
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    out.insert(out.end(), bytes, bytes + len);
    if (padOdd) {
        const std::uint8_t padByte = (vr[0] == 'U' && vr[1] == 'I') ? 0x00 : ' ';
        out.push_back(padByte);
    }
}

void writeDicomStringTag(std::vector<std::uint8_t>& out,
                         std::uint16_t group,
                         std::uint16_t elem,
                         const char vr[2],
                         const std::string& s) {
    writeDicomTagExplicit(out, group, elem, vr, s.data(), static_cast<std::uint32_t>(s.size()));
}

} // namespace

bool loadDicomSeriesFolder(const std::string& folder,
                           Volume& out,
                           std::string& error,
                           std::vector<std::string>* warnings,
                           LoadProgressCallback progressCb,
                           float windowCenterOverride,
                           float windowWidthOverride) {
    namespace fs = std::filesystem;
    if (warnings) warnings->clear();

    std::vector<fs::path> candidates;
    try {
        const fs::path dirPath = fs::u8path(folder);
        if (!fs::exists(dirPath) || !fs::is_directory(dirPath)) {
            error = "DICOM folder does not exist: " + folder;
            return false;
        }
        for (const auto& entry : fs::directory_iterator(dirPath)) {
            if (!entry.is_regular_file()) continue;
            std::wstring ext = entry.path().extension().wstring();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
            if (ext == L".dcm" || ext == L".dicom" || ext.empty()) {
                // Quick check for DICM magic at offset 128.
                std::ifstream probe(entry.path(), std::ios::binary);
                char magic[4] = {};
                if (probe.seekg(128, std::ios::beg) && probe.read(magic, 4) &&
                    std::memcmp(magic, "DICM", 4) == 0) {
                    candidates.push_back(entry.path());
                }
            }
        }
    } catch (const std::exception& e) {
        error = std::string("Cannot scan DICOM folder: ") + e.what();
        return false;
    }

    if (candidates.size() < 2) {
        error = "Select a folder containing at least 2 valid DICOM Part-10 (.dcm) CT slices.";
        return false;
    }

    std::vector<DicomSliceData> slices;
    slices.reserve(candidates.size());
    const int total = static_cast<int>(candidates.size());
    for (int i = 0; i < total; ++i) {
        if (progressCb) progressCb(i, total, candidates[static_cast<std::size_t>(i)].filename().u8string());
        DicomSliceData sd;
        if (!parseDicomFile(candidates[static_cast<std::size_t>(i)], sd, error)) {
            return false;
        }
        if (!slices.empty() && (sd.cols != slices[0].cols || sd.rows != slices[0].rows)) {
            error = "DICOM slice dimension mismatch at " + sd.filePath.filename().u8string();
            return false;
        }
        slices.push_back(std::move(sd));
    }

    // Sort physically by ImagePositionPatient.z if present, else InstanceNumber, else natural filename.
    const bool allHavePos = std::all_of(slices.begin(), slices.end(), [](const DicomSliceData& s) { return s.hasImagePos; });
    std::sort(slices.begin(), slices.end(), [&](const DicomSliceData& a, const DicomSliceData& b) {
        if (allHavePos && std::fabs(a.posZ - b.posZ) > 1e-4f) return a.posZ < b.posZ;
        if (a.instanceNumber != b.instanceNumber) return a.instanceNumber < b.instanceNumber;
        return naturalLessWide(a.filePath.filename().wstring(), b.filePath.filename().wstring());
    });

    const int w = slices[0].cols;
    const int h = slices[0].rows;
    const int d = static_cast<int>(slices.size());
    const std::size_t count = static_cast<std::size_t>(w) * h * d;
    if (count > 128ull * 1024ull * 1024ull) {
        error = "DICOM volume exceeds 128M voxel safety ceiling for 8 GB RAM.";
        return false;
    }

    float spacingZ = slices[0].sliceThickness;
    if (allHavePos && d >= 2) {
        const float dz = std::fabs(slices[1].posZ - slices[0].posZ);
        if (dz > 1e-4f) spacingZ = dz;
    }

    std::vector<float> hu(count);
    float huMin = std::numeric_limits<float>::max();
    float huMax = std::numeric_limits<float>::lowest();
    const std::size_t slicePixels = static_cast<std::size_t>(w) * h;

    for (int z = 0; z < d; ++z) {
        const auto& s = slices[static_cast<std::size_t>(z)].huPixels;
        std::memcpy(hu.data() + static_cast<std::size_t>(z) * slicePixels, s.data(), slicePixels * sizeof(float));
        for (float v : s) {
            if (v < huMin) huMin = v;
            if (v > huMax) huMax = v;
        }
    }

    const float winC = (windowWidthOverride > 0.0f) ? windowCenterOverride :
                       (slices[0].hasWindow ? slices[0].windowCenter : 400.0f);
    const float winW = (windowWidthOverride > 0.0f) ? windowWidthOverride :
                       (slices[0].hasWindow ? slices[0].windowWidth : 1800.0f);

    Volume vol;
    vol.width = w;
    vol.height = h;
    vol.depth = d;
    vol.spacingX = slices[0].spacingX;
    vol.spacingY = slices[0].spacingY;
    vol.spacingZ = spacingZ;
    vol.hasPhysicalSpacing = slices[0].hasPixelSpacing || allHavePos;
    vol.hasCalibratedHU = true;
    vol.hasOrientation = slices[0].hasOrientation;
    vol.orientation = slices[0].orientation;
    vol.huMin = huMin;
    vol.huMax = huMax;
    vol.defaultWindowCenter = winC;
    vol.defaultWindowWidth = winW;
    vol.modality = slices[0].modality;
    vol.seriesDescription = slices[0].seriesDesc;
    vol.huValues = std::move(hu);
    vol.voxels.resize(count);
    applyWindowLevel(vol, vol.voxels, winC, winW);
    vol.sourcePath = folder;
    vol.sourceType = "DICOM Series (.dcm)";
    vol.calibrationNote =
        "Native DICOM Part-10 reader preserved calibrated Hounsfield Units [" +
        std::to_string(static_cast<int>(huMin)) + ", " + std::to_string(static_cast<int>(huMax)) +
        " HU], physical spacing (" + std::to_string(vol.spacingX).substr(0, 5) + " x " +
        std::to_string(vol.spacingY).substr(0, 5) + " x " + std::to_string(vol.spacingZ).substr(0, 5) +
        " mm), and slice orientation.";

    if (progressCb) progressCb(total, total, "Complete");
    out = std::move(vol);
    return true;
}

bool saveDicomSeriesFolder(const Volume& vol, const std::string& folder, std::string& error) {
    if (!vol.valid()) {
        error = "Cannot export invalid volume to DICOM.";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::u8path(folder), ec);
    if (ec) {
        error = "Failed to create DICOM output directory: " + ec.message();
        return false;
    }

    const bool hasHu = (vol.huValues.size() == vol.voxels.size());
    const std::size_t slicePixels = vol.slicePixelCount();

    for (int z = 0; z < vol.depth; ++z) {
        std::vector<std::uint8_t> dcm(128, 0);
        dcm.push_back('D'); dcm.push_back('I'); dcm.push_back('C'); dcm.push_back('M');

        // Transfer Syntax UID: Explicit VR Little Endian
        writeDicomStringTag(dcm, 0x0002, 0x0010, "UI", "1.2.840.10008.1.2.1");
        writeDicomStringTag(dcm, 0x0008, 0x0060, "CS", vol.modality.empty() ? "CT" : vol.modality);
        writeDicomStringTag(dcm, 0x0008, 0x103E, "LO", vol.seriesDescription.empty() ? "SkullView3D Export" : vol.seriesDescription);

        char buf[128];
        std::snprintf(buf, sizeof(buf), "%.4f", vol.spacingZ);
        writeDicomStringTag(dcm, 0x0018, 0x0050, "DS", buf);

        std::snprintf(buf, sizeof(buf), "%d", z + 1);
        writeDicomStringTag(dcm, 0x0020, 0x0013, "IS", buf);

        std::snprintf(buf, sizeof(buf), "0.0\\0.0\\%.4f", static_cast<float>(z) * vol.spacingZ);
        writeDicomStringTag(dcm, 0x0020, 0x0032, "DS", buf);

        std::snprintf(buf, sizeof(buf), "%.4f\\%.4f\\%.4f\\%.4f\\%.4f\\%.4f",
                      vol.orientation[0], vol.orientation[1], vol.orientation[2],
                      vol.orientation[3], vol.orientation[4], vol.orientation[5]);
        writeDicomStringTag(dcm, 0x0020, 0x0037, "DS", buf);

        const std::uint16_t spp = 1;
        const std::uint16_t rows = static_cast<std::uint16_t>(vol.height);
        const std::uint16_t cols = static_cast<std::uint16_t>(vol.width);
        const std::uint16_t bitsAlloc = 16;
        const std::uint16_t bitsStored = 16;
        const std::uint16_t highBit = 15;
        const std::uint16_t pixelRep = 1; // signed int16

        writeDicomTagExplicit(dcm, 0x0028, 0x0002, "US", &spp, 2);
        writeDicomTagExplicit(dcm, 0x0028, 0x0010, "US", &rows, 2);
        writeDicomTagExplicit(dcm, 0x0028, 0x0011, "US", &cols, 2);

        std::snprintf(buf, sizeof(buf), "%.4f\\%.4f", vol.spacingY, vol.spacingX);
        writeDicomStringTag(dcm, 0x0028, 0x0030, "DS", buf);

        writeDicomTagExplicit(dcm, 0x0028, 0x0100, "US", &bitsAlloc, 2);
        writeDicomTagExplicit(dcm, 0x0028, 0x0101, "US", &bitsStored, 2);
        writeDicomTagExplicit(dcm, 0x0028, 0x0102, "US", &highBit, 2);
        writeDicomTagExplicit(dcm, 0x0028, 0x0103, "US", &pixelRep, 2);

        std::snprintf(buf, sizeof(buf), "%.1f", vol.defaultWindowCenter);
        writeDicomStringTag(dcm, 0x0028, 0x1050, "DS", buf);
        std::snprintf(buf, sizeof(buf), "%.1f", vol.defaultWindowWidth);
        writeDicomStringTag(dcm, 0x0028, 0x1051, "DS", buf);

        writeDicomStringTag(dcm, 0x0028, 0x1052, "DS", hasHu ? "0.0" : "-1000.0");
        writeDicomStringTag(dcm, 0x0028, 0x1053, "DS", hasHu ? "1.0" : "8.0");

        std::vector<std::int16_t> pix(slicePixels);
        const std::size_t off = static_cast<std::size_t>(z) * slicePixels;
        for (std::size_t i = 0; i < slicePixels; ++i) {
            if (hasHu) {
                pix[i] = static_cast<std::int16_t>(std::clamp(static_cast<int>(std::lround(vol.huValues[off + i])), -32768, 32767));
            } else {
                pix[i] = static_cast<std::int16_t>(vol.voxels[off + i]);
            }
        }
        writeDicomTagExplicit(dcm, 0x7FE0, 0x0010, "OW", pix.data(), static_cast<std::uint32_t>(pix.size() * 2u));

        char fname[64];
        std::snprintf(fname, sizeof(fname), "ct_%04d.dcm", z + 1);
        std::ofstream f(fs::u8path(folder) / fname, std::ios::binary);
        if (!f) {
            error = "Failed writing DICOM file: " + std::string(fname);
            return false;
        }
        f.write(reinterpret_cast<const char*>(dcm.data()), static_cast<std::streamsize>(dcm.size()));
    }
    return true;
}

// ---------------- Uncompressed NIfTI-1 Loader ----------------

#pragma pack(push, 1)
struct Nifti1Header {
    std::int32_t sizeof_hdr;
    char data_type[10];
    char db_name[18];
    std::int32_t extents;
    std::int16_t session_error;
    char regular;
    char dim_info;
    std::int16_t dim[8];
    float intent_p1;
    float intent_p2;
    float intent_p3;
    std::int16_t intent_code;
    std::int16_t datatype;
    std::int16_t bitpix;
    std::int16_t slice_start;
    float pixdim[8];
    float vox_offset;
    float scl_slope;
    float scl_inter;
    std::int16_t slice_end;
    char slice_code;
    char xyzt_units;
    float cal_max;
    float cal_min;
    float slice_duration;
    float toffset;
    std::int32_t glmax;
    std::int32_t glmin;
    char descrip[80];
    char aux_file[24];
    std::int16_t qform_code;
    std::int16_t sform_code;
    float quatern_b;
    float quatern_c;
    float quatern_d;
    float qoffset_x;
    float qoffset_y;
    float qoffset_z;
    float srow_x[4];
    float srow_y[4];
    float srow_z[4];
    char intent_name[16];
    char magic[4];
};
#pragma pack(pop)
static_assert(sizeof(Nifti1Header) == 348, "NIfTI-1 header must be 348 bytes.");

bool loadNiftiVolume(const std::string& path,
                     Volume& out,
                     std::string& error,
                     float windowCenter,
                     float windowWidth) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        error = "Cannot open NIfTI file: " + path;
        return false;
    }

    Nifti1Header hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (f.gcount() != sizeof(hdr)) {
        error = "File is too small to be a valid NIfTI-1 (.nii) file.";
        return false;
    }
    if (hdr.sizeof_hdr != 348) {
        error = "Unsupported NIfTI header size (only uncompressed little-endian .nii is supported; decompress .nii.gz first).";
        return false;
    }
    if (std::strncmp(hdr.magic, "n+1", 3) != 0) {
        error = "Invalid NIfTI-1 magic signature (expected single-file 'n+1').";
        return false;
    }
    if (hdr.dim[0] < 3 || hdr.dim[1] <= 1 || hdr.dim[2] <= 1 || hdr.dim[3] <= 1) {
        error = "NIfTI volume must be at least 3D with dimensions > 1.";
        return false;
    }

    const int w = hdr.dim[1];
    const int h = hdr.dim[2];
    const int d = hdr.dim[3];
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(d);
    if (count > 128ull * 1024ull * 1024ull) {
        error = "NIfTI volume exceeds 128M voxel safety limit for 8 GB RAM.";
        return false;
    }

    const std::size_t offset = static_cast<std::size_t>(std::max(348.0f, hdr.vox_offset));
    f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!f) {
        error = "Failed to seek to NIfTI voxel data offset.";
        return false;
    }

    const float slope = (hdr.scl_slope == 0.0f) ? 1.0f : hdr.scl_slope;
    const float inter = hdr.scl_inter;

    std::vector<float> hu(count);
    auto readTyped = [&](auto dummy) -> bool {
        using T = decltype(dummy);
        std::vector<T> raw(count);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(count * sizeof(T)));
        if (static_cast<std::size_t>(f.gcount()) != count * sizeof(T)) return false;
        for (std::size_t i = 0; i < count; ++i) {
            hu[i] = static_cast<float>(raw[i]) * slope + inter;
        }
        return true;
    };

    bool ok = false;
    switch (hdr.datatype) {
        case 2:   ok = readTyped(std::uint8_t{}); break;
        case 4:   ok = readTyped(std::int16_t{}); break;
        case 512: ok = readTyped(std::uint16_t{}); break;
        case 16:  ok = readTyped(float{}); break;
        default:
            error = "Unsupported NIfTI datatype code: " + std::to_string(hdr.datatype);
            return false;
    }
    if (!ok) {
        error = "Unexpected EOF while reading NIfTI voxel payload.";
        return false;
    }

    float huMin = std::numeric_limits<float>::max();
    float huMax = std::numeric_limits<float>::lowest();
    for (float v : hu) {
        if (std::isfinite(v)) {
            huMin = std::min(huMin, v);
            huMax = std::max(huMax, v);
        }
    }

    const bool looksLikeHU = (huMin < -100.0f || huMax > 300.0f);
    Volume vol;
    vol.width = w;
    vol.height = h;
    vol.depth = d;
    vol.spacingX = (hdr.pixdim[1] > 0.0f) ? hdr.pixdim[1] : 1.0f;
    vol.spacingY = (hdr.pixdim[2] > 0.0f) ? hdr.pixdim[2] : 1.0f;
    vol.spacingZ = (hdr.pixdim[3] > 0.0f) ? hdr.pixdim[3] : 1.0f;
    vol.hasPhysicalSpacing = (hdr.pixdim[1] > 0.0f && hdr.pixdim[2] > 0.0f && hdr.pixdim[3] > 0.0f);
    vol.hasCalibratedHU = looksLikeHU;
    vol.huMin = huMin;
    vol.huMax = huMax;
    vol.defaultWindowCenter = looksLikeHU ? windowCenter : 0.5f * (huMin + huMax);
    vol.defaultWindowWidth = looksLikeHU ? windowWidth : std::max(1.0f, huMax - huMin);
    vol.huValues = std::move(hu);
    vol.voxels.resize(count);
    applyWindowLevel(vol, vol.voxels, vol.defaultWindowCenter, vol.defaultWindowWidth);
    vol.sourcePath = path;
    vol.sourceType = "NIfTI-1 (.nii) Medical Volume";
    vol.calibrationNote =
        "NIfTI-1 reader preserved physical voxel spacing (" +
        std::to_string(vol.spacingX).substr(0, 5) + " x " +
        std::to_string(vol.spacingY).substr(0, 5) + " x " +
        std::to_string(vol.spacingZ).substr(0, 5) + " mm) and raw scaled intensities [" +
        std::to_string(static_cast<int>(huMin)) + ", " +
        std::to_string(static_cast<int>(huMax)) + "].";
    out = std::move(vol);
    return true;
}

bool saveNiftiVolume(const Volume& vol, const std::string& path, std::string& error) {
    if (!vol.valid()) {
        error = "Cannot save invalid volume to NIfTI.";
        return false;
    }
    std::ofstream out(std::filesystem::u8path(path), std::ios::binary);
    if (!out) {
        error = "Cannot create NIfTI file: " + path;
        return false;
    }

    Nifti1Header hdr{};
    hdr.sizeof_hdr = 348;
    hdr.dim[0] = 3;
    hdr.dim[1] = static_cast<std::int16_t>(vol.width);
    hdr.dim[2] = static_cast<std::int16_t>(vol.height);
    hdr.dim[3] = static_cast<std::int16_t>(vol.depth);
    hdr.pixdim[0] = 1.0f;
    hdr.pixdim[1] = vol.spacingX;
    hdr.pixdim[2] = vol.spacingY;
    hdr.pixdim[3] = vol.spacingZ;
    hdr.vox_offset = 352.0f;
    hdr.scl_slope = 1.0f;
    hdr.scl_inter = 0.0f;
    std::memcpy(hdr.magic, "n+1\0", 4);

    const bool writeFloatHU = !vol.huValues.empty() && vol.huValues.size() == vol.voxels.size();
    hdr.datatype = writeFloatHU ? 16 : 2;
    hdr.bitpix = writeFloatHU ? 32 : 8;

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    const char pad[4] = {0, 0, 0, 0};
    out.write(pad, 4);

    if (writeFloatHU) {
        out.write(reinterpret_cast<const char*>(vol.huValues.data()),
                  static_cast<std::streamsize>(vol.huValues.size() * sizeof(float)));
    } else {
        out.write(reinterpret_cast<const char*>(vol.voxels.data()),
                  static_cast<std::streamsize>(vol.voxels.size()));
    }
    if (!out) {
        error = "Failed writing NIfTI payload.";
        return false;
    }
    return true;
}

} // namespace skullview
