#pragma once

#include "volume.hpp"

#include <functional>
#include <string>
#include <vector>

namespace skullview {

using LoadProgressCallback =
    std::function<void(int loadedSlices, int totalSlices, const std::string& currentFile)>;

// Natural numerical comparator (e.g. slice_2.png < slice_10.png).
bool naturalLessWide(const std::wstring& a, const std::wstring& b);

// Loads a folder of PNG, JPG, JPEG, BMP, or TIFF CT slices in natural numerical order.
// Note: 8-bit PNG/JPG/BMP/TIFF exports represent display grayscale and do NOT preserve
// calibrated DICOM Hounsfield Units or physical voxel spacing.
bool loadImageStackFolder(const std::string& folder,
                          Volume& out,
                          std::string& error,
                          std::vector<std::string>* warnings = nullptr,
                          LoadProgressCallback progressCb = nullptr,
                          bool useGpuGrayscale = true);

// Loads a folder of uncompressed DICOM Part-10 (.dcm) CT slices, preserving calibrated
// Hounsfield Units (RescaleSlope/Intercept), physical PixelSpacing, SliceThickness /
// ImagePositionPatient Z spacing, and ImageOrientationPatient.
bool loadDicomSeriesFolder(const std::string& folder,
                           Volume& out,
                           std::string& error,
                           std::vector<std::string>* warnings = nullptr,
                           LoadProgressCallback progressCb = nullptr,
                           float windowCenterOverride = 0.0f,
                           float windowWidthOverride = 0.0f);

// Exports a Volume as a valid uncompressed Explicit VR Little-Endian DICOM Part-10 series
// (for automated round-trip testing and synthetic DICOM workflows).
bool saveDicomSeriesFolder(const Volume& vol, const std::string& folder, std::string& error);

// Loads an uncompressed NIfTI-1 (.nii) medical volume, preserving physical voxel spacing
// (pixdim[1..3]) and calibrated Hounsfield Unit scaling (scl_slope / scl_inter).
bool loadNiftiVolume(const std::string& path,
                     Volume& out,
                     std::string& error,
                     float windowCenter = 400.0f,
                     float windowWidth = 1800.0f);

// Saves a Volume as an uncompressed NIfTI-1 (.nii) file (useful for tests/export).
bool saveNiftiVolume(const Volume& vol, const std::string& path, std::string& error);

// Native Windows folder and file selection dialogs (returns empty string if cancelled).
std::string browseForFolderDialog(void* ownerHwnd = nullptr);
std::string browseForFileDialog(const wchar_t* filter, void* ownerHwnd = nullptr);
std::string saveFileDialog(const wchar_t* filter, const wchar_t* defaultExt, void* ownerHwnd = nullptr);

} // namespace skullview
