#pragma once

#include "reconstruction.hpp"
#include "volume.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace skullview {

enum class RenderMode {
    Solid = 0,
    Wireframe = 1,
    SolidWireframe = 2,
    Transparent = 3
};

struct CameraSettings {
    float yawDeg = -24.0f;
    float pitchDeg = 12.0f;
    float distance = 2.85f;
    float panX = 0.0f;
    float panY = 0.0f;
    bool autoRotate = false;

    void reset()    { yawDeg = -24.0f; pitchDeg = 12.0f; distance = 2.85f; panX = 0.0f; panY = 0.0f; }
    void setFront() { yawDeg =   0.0f; pitchDeg =  4.0f; distance = 2.85f; panX = 0.0f; panY = 0.0f; }
    void setLeft()  { yawDeg =  90.0f; pitchDeg =  4.0f; distance = 2.85f; panX = 0.0f; panY = 0.0f; }
    void setRight() { yawDeg = -90.0f; pitchDeg =  4.0f; distance = 2.85f; panX = 0.0f; panY = 0.0f; }
    void setRear()  { yawDeg = 180.0f; pitchDeg =  6.0f; distance = 2.85f; panX = 0.0f; panY = 0.0f; }
    void setTop()   { yawDeg =   0.0f; pitchDeg = 82.0f; distance = 2.95f; panX = 0.0f; panY = 0.0f; }
};

struct RenderSettings {
    RenderMode mode = RenderMode::Solid;
    float bgColor[3] = {0.055f, 0.072f, 0.105f};
    float boneColor[3] = {0.88f, 0.82f, 0.71f}; // Realistic warm ivory cortical bone albedo
    float lightIntensity = 1.05f;
    float roughness = 0.48f;                    // PBR microfacet roughness (semi-matte bone)
    float aoStrength = 0.88f;                   // Volumetric ambient occlusion depth
    float surfaceAlpha = 0.50f;                 // Used in Transparent mode
};

enum class TransferPreset {
    CTBone = 0,
    SoftTissueAndBone = 1,
    SkinAndSkull = 2,
    MIP = 3,
    Custom = 4
};

struct VolumeRenderSettings {
    TransferPreset preset = TransferPreset::CTBone;
    float opacityScale = 1.0f;
    float stepSize = 0.006f;
    bool enableShading = true;
    float tfLow = 0.42f;
    float tfMid = 0.65f;
    float tfHigh = 0.88f;
    float softColor[3] = {0.72f, 0.32f, 0.28f};
    float boneColor[3] = {0.95f, 0.91f, 0.82f};
    float bgColor[3] = {0.045f, 0.062f, 0.095f};
    double lastRenderMs = 0.0;
};

struct SliceTextureSlot {
    unsigned int texId = 0;
    int width = 0;
    int height = 0;
};

class SkullRenderer {
public:
    SkullRenderer() = default;
    ~SkullRenderer();

    SkullRenderer(const SkullRenderer&) = delete;
    SkullRenderer& operator=(const SkullRenderer&) = delete;

    bool init(const std::string& shaderDir, std::string& error);
    void shutdown();

    void uploadMesh(const Mesh& mesh);
    void uploadRawMesh(const Mesh& rawMesh); // Secondary mesh for synchronized Before vs After view
    void uploadVolume3D(const Volume& volume);
    void updateTransferFunction(const VolumeRenderSettings& cfg);

    // Renders the refined 3D mesh into an offscreen OpenGL FBO texture.
    unsigned int render3D(int width, int height,
                          const CameraSettings& camera,
                          const RenderSettings& settings);

    // Renders the raw ("Before") 3D mesh into a separate FBO texture with shared camera.
    unsigned int renderRaw3D(int width, int height,
                             const CameraSettings& camera,
                             const RenderSettings& settings);

    // Renders the 3D volume directly via GLSL ray-casting into an offscreen FBO texture.
    unsigned int renderVolumeRayCast(int width, int height,
                                     const Volume& volume,
                                     const CameraSettings& camera,
                                     VolumeRenderSettings& vrSettings);

    // Updates Axial (XY), Coronal (XZ), and Sagittal (YZ) MPR slice textures.
    void updateMprTextures(const Volume& volume,
                           const std::vector<std::uint8_t>& mask,
                           int crossX, int crossY, int crossZ,
                           bool showOverlay,
                           bool showMaskOnly);

    // Updates original (unprocessed) axial slice texture for Original vs. Processed comparison.
    unsigned int updateRawAxialTexture(const Volume& rawVolume, int sliceZ);

    unsigned int get3DTexture() const { return fboColorTex_; }
    unsigned int getVolumeTexture() const { return volFboTex_; }
    const SliceTextureSlot& getAxialSlice() const { return axialTex_; }
    const SliceTextureSlot& getCoronalSlice() const { return coronalTex_; }
    const SliceTextureSlot& getSagittalSlice() const { return sagittalTex_; }
    const SliceTextureSlot& getRawAxialSlice() const { return rawAxialTex_; }

    std::size_t getUploadedTriangleCount() const { return indexCount_ / 3u; }

    static bool saveFramebufferImage(int width, int height, const std::string& path, std::string& error);

private:
    bool ensureFramebuffer(unsigned int& fbo, unsigned int& tex, unsigned int& rbo,
                           int& curW, int& curH, int width, int height);
    unsigned int renderMeshIntoFbo(unsigned int vao, std::size_t indexCount,
                                   unsigned int& fbo, unsigned int& tex, unsigned int& rbo,
                                   int& curW, int& curH, int width, int height,
                                   const CameraSettings& camera, const RenderSettings& settings);
    void uploadRgbTexture(SliceTextureSlot& slot, int w, int h, const std::vector<std::uint8_t>& rgb);

    unsigned int shaderProgram_ = 0;
    unsigned int volumeProgram_ = 0;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
    unsigned int ebo_ = 0;
    unsigned int rawVao_ = 0;
    unsigned int rawVbo_ = 0;
    unsigned int rawEbo_ = 0;
    unsigned int emptyVao_ = 0;
    std::size_t indexCount_ = 0;
    std::size_t rawIndexCount_ = 0;

    unsigned int fbo_ = 0;
    unsigned int fboColorTex_ = 0;
    unsigned int fboDepthRbo_ = 0;
    int fboW_ = 0;
    int fboH_ = 0;

    unsigned int rawFbo_ = 0;
    unsigned int rawFboTex_ = 0;
    unsigned int rawFboRbo_ = 0;
    int rawFboW_ = 0;
    int rawFboH_ = 0;

    unsigned int volFbo_ = 0;
    unsigned int volFboTex_ = 0;
    unsigned int volFboRbo_ = 0;
    int volFboW_ = 0;
    int volFboH_ = 0;

    unsigned int volumeTex3D_ = 0;
    unsigned int transferTex1D_ = 0;
    bool hasVolume3D_ = false;

    SliceTextureSlot axialTex_{};
    SliceTextureSlot coronalTex_{};
    SliceTextureSlot sagittalTex_{};
    SliceTextureSlot rawAxialTex_{};
    std::vector<std::uint8_t> rgbScratch_;
};

} // namespace skullview
