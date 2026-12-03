#include "renderer.hpp"
#include "gl_loader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <gdiplus.h>
#endif

namespace skullview {

namespace {

constexpr float kPi = 3.14159265358979323846f;

constexpr const char* kFallbackVert = R"(#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aAO;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMatrix;
out vec3 vWorldPos;
out vec3 vNormal;
out float vAO;
void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(uNormalMatrix * aNormal);
    vAO = aAO;
    gl_Position = uProj * uView * worldPos;
}
)";

constexpr const char* kFallbackFrag = R"(#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in float vAO;
uniform vec3 uCameraPos;
uniform vec3 uBoneColor;
uniform float uLightIntensity;
uniform float uRoughness;
uniform float uAoStrength;
uniform float uAlpha;
uniform int uWireframeTint;
out vec4 FragColor;
const float PI = 3.14159265359;
float distributionGGX(vec3 N, vec3 H, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}
float geometrySchlickGGX(float NdotV, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}
float geometrySmith(vec3 N, vec3 V, vec3 L, float rough) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), rough) *
           geometrySchlickGGX(max(dot(N, L), 0.0), rough);
}
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
vec3 evalPBRLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float rough, vec3 F0) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    float wrapDiff = max((dot(N, L) + 0.18) / 1.18, 0.0);
    float NDF = distributionGGX(N, H, rough);
    float G = geometrySmith(N, V, L, rough);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);
    vec3 kD = (vec3(1.0) - F);
    return (kD * albedo / PI) * radiance * wrapDiff + spec * radiance * NdotL;
}
vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
void main() {
    if (uWireframeTint != 0) { FragColor = vec4(0.18, 0.78, 0.88, 1.0); return; }
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(uCameraPos - vWorldPos);
    float rough = clamp(uRoughness, 0.20, 0.95);
    float rawAo = clamp(vAO, 0.18, 1.0);
    float ao = mix(1.0, pow(rawAo, 1.45), clamp(uAoStrength, 0.0, 1.0));
    vec3 creviceTint = uBoneColor * vec3(0.66, 0.58, 0.48);
    vec3 albedo = mix(creviceTint, uBoneColor, ao);
    vec3 F0 = vec3(0.042);
    vec3 keyDir  = normalize(vec3( 0.58,  0.72,  0.82));
    vec3 fillDir = normalize(vec3(-0.78,  0.22,  0.55));
    vec3 rimDir  = normalize(vec3( 0.08,  0.50, -0.88));
    vec3 Lo = vec3(0.0);
    Lo += evalPBRLight(N, V, keyDir,  vec3(1.82, 1.74, 1.60) * uLightIntensity, albedo, rough, F0);
    Lo += evalPBRLight(N, V, fillDir, vec3(0.55, 0.68, 0.86) * uLightIntensity, albedo, rough, F0);
    Lo += evalPBRLight(N, V, rimDir,  vec3(0.48, 0.58, 0.70) * uLightIntensity, albedo, rough, F0);
    float hemi = 0.5 * N.y + 0.5;
    vec3 envAmbient = mix(vec3(0.08, 0.09, 0.12), vec3(0.22, 0.20, 0.18), hemi);
    vec3 color = envAmbient * albedo * ao + Lo * mix(0.35, 1.0, ao);
    float outAlpha = uAlpha;
    if (uAlpha < 0.99) {
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.2);
        color = mix(color, vec3(0.45, 0.88, 0.96), fresnel * 0.32);
        outAlpha = clamp(uAlpha * (0.42 + 0.88 * fresnel), 0.08, 0.95);
    }
    color = acesToneMap(color);
    color = pow(color, vec3(1.0 / 2.2));
    FragColor = vec4(color, outAlpha);
}
)";

constexpr const char* kFallbackVolVert = R"(#version 330 core
out vec2 vUV;
void main() {
    const vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
    vUV = 0.5 * pos[gl_VertexID] + 0.5;
}
)";

constexpr const char* kFallbackVolFrag = R"(#version 330 core
in vec2 vUV;
uniform sampler3D uVolumeTex;
uniform sampler1D uTransferTex;
uniform mat3 uInvRot;
uniform vec3 uCamOrigin;
uniform vec3 uBoxHalf;
uniform vec3 uBgColor;
uniform float uAspect;
uniform float uTanHalfFov;
uniform float uStepSize;
uniform float uOpacityScale;
uniform int uUseMip;
uniform int uEnableShading;
out vec4 FragColor;
vec2 intersectBox(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax) {
    vec3 invD = 1.0 / rd;
    vec3 t0 = (bMin - ro) * invD;
    vec3 t1 = (bMax - ro) * invD;
    vec3 tsmall = min(t0, t1);
    vec3 tbig = max(t0, t1);
    return vec2(max(max(tsmall.x, tsmall.y), tsmall.z), min(min(tbig.x, tbig.y), tbig.z));
}
void main() {
    vec2 ndc = vUV * 2.0 - 1.0;
    vec3 rayView = normalize(vec3(ndc.x * uAspect * uTanHalfFov, ndc.y * uTanHalfFov, -1.0));
    vec3 ro = uInvRot * uCamOrigin;
    vec3 rd = normalize(uInvRot * rayView);
    vec2 hit = intersectBox(ro, rd, -uBoxHalf, uBoxHalf);
    if (hit.x > hit.y || hit.y < 0.0) { FragColor = vec4(uBgColor, 1.0); return; }
    float tStart = max(hit.x, 0.0), tEnd = hit.y;
    float stepLen = clamp(uStepSize, 0.0025, 0.03);
    vec3 invBoxSize = 1.0 / max(2.0 * uBoxHalf, vec3(1e-4));
    if (uUseMip != 0) {
        float maxVal = 0.0;
        for (float t = tStart; t < tEnd; t += stepLen) {
            vec3 uvw = (ro + rd * t + uBoxHalf) * invBoxSize;
            uvw.y = 1.0 - uvw.y;
            maxVal = max(maxVal, texture(uVolumeTex, uvw).r);
        }
        vec4 tf = texture(uTransferTex, maxVal);
        FragColor = vec4(mix(uBgColor, tf.rgb, clamp(maxVal * uOpacityScale, 0.0, 1.0)), 1.0);
        return;
    }
    vec4 accum = vec4(0.0);
    vec3 lightDir = normalize(uInvRot * normalize(vec3(0.6, 0.75, 0.85)));
    for (float t = tStart; t < tEnd; t += stepLen) {
        vec3 uvw = (ro + rd * t + uBoxHalf) * invBoxSize;
        uvw.y = 1.0 - uvw.y;
        float d = texture(uVolumeTex, uvw).r;
        vec4 tf = texture(uTransferTex, d);
        float a = 1.0 - pow(max(1.0 - clamp(tf.a * uOpacityScale, 0.0, 0.999), 0.001), stepLen / 0.008);
        if (a > 0.002) {
            vec3 col = tf.rgb;
            if (uEnableShading != 0) {
                float e = 0.012;
                vec3 g = vec3(
                    texture(uVolumeTex, uvw + vec3(e,0,0)).r - texture(uVolumeTex, uvw - vec3(e,0,0)).r,
                    texture(uVolumeTex, uvw + vec3(0,e,0)).r - texture(uVolumeTex, uvw - vec3(0,e,0)).r,
                    texture(uVolumeTex, uvw + vec3(0,0,e)).r - texture(uVolumeTex, uvw - vec3(0,0,e)).r);
                float gl = length(g);
                if (gl > 0.015) {
                    vec3 N = g / gl;
                    float diff = abs(dot(N, lightDir));
                    col = tf.rgb * (0.28 + 0.85 * diff);
                }
            }
            accum.rgb += (1.0 - accum.a) * col * a;
            accum.a += (1.0 - accum.a) * a;
            if (accum.a > 0.97) break;
        }
    }
    FragColor = vec4(clamp(accum.rgb + (1.0 - accum.a) * uBgColor, 0.0, 1.0), 1.0);
}
)";

std::string readTextFile(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

unsigned int buildProgram(const std::string& vSrc, const std::string& fSrc, std::string& error) {
    auto compile = [&](GLenum type, const std::string& src) -> unsigned int {
        unsigned int sh = gl::CreateShader(type);
        const char* c = src.c_str();
        gl::ShaderSource(sh, 1, &c, nullptr);
        gl::CompileShader(sh);
        GLint ok = 0;
        gl::GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            GLint len = 0;
            gl::GetShaderiv(sh, GL_INFO_LOG_LENGTH, &len);
            std::string log(static_cast<std::size_t>(std::max(1, len)), '\0');
            gl::GetShaderInfoLog(sh, len, nullptr, log.data());
            gl::DeleteShader(sh);
            error = "Shader compile failed: " + log;
            return 0;
        }
        return sh;
    };

    unsigned int vs = compile(GL_VERTEX_SHADER, vSrc);
    if (!vs) return 0;
    unsigned int fs = compile(GL_FRAGMENT_SHADER, fSrc);
    if (!fs) { gl::DeleteShader(vs); return 0; }

    unsigned int prog = gl::CreateProgram();
    gl::AttachShader(prog, vs);
    gl::AttachShader(prog, fs);
    gl::LinkProgram(prog);
    gl::DeleteShader(vs);
    gl::DeleteShader(fs);

    GLint linked = 0;
    gl::GetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        GLint len = 0;
        gl::GetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        std::string log(static_cast<std::size_t>(std::max(1, len)), '\0');
        gl::GetProgramInfoLog(prog, len, nullptr, log.data());
        gl::DeleteProgram(prog);
        error = "Shader link failed: " + log;
        return 0;
    }
    return prog;
}

using Mat4 = std::array<float, 16>;

Mat4 mat4Identity() { return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}; }

Mat4 mat4Multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + row] * b[col * 4 + k];
            r[col * 4 + row] = s;
        }
    }
    return r;
}

Mat4 mat4Perspective(float fovDeg, float aspect, float zNear, float zFar) {
    const float f = 1.0f / std::tan(fovDeg * 0.5f * kPi / 180.0f);
    Mat4 m{};
    m[0] = f / std::max(0.01f, aspect);
    m[5] = f;
    m[10] = (zFar + zNear) / (zNear - zFar);
    m[11] = -1.0f;
    m[14] = (2.0f * zFar * zNear) / (zNear - zFar);
    return m;
}

Mat4 mat4Translate(float x, float y, float z) {
    Mat4 m = mat4Identity();
    m[12] = x; m[13] = y; m[14] = z;
    return m;
}

Mat4 mat4RotateX(float deg) {
    const float r = deg * kPi / 180.0f;
    const float c = std::cos(r), s = std::sin(r);
    Mat4 m = mat4Identity();
    m[5] = c; m[9] = -s; m[6] = s; m[10] = c;
    return m;
}

Mat4 mat4RotateY(float deg) {
    const float r = deg * kPi / 180.0f;
    const float c = std::cos(r), s = std::sin(r);
    Mat4 m = mat4Identity();
    m[0] = c; m[8] = s; m[2] = -s; m[10] = c;
    return m;
}

std::array<float, 9> extractMat3(const Mat4& m) {
    return {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
}

std::array<float, 9> transposeMat3(const std::array<float, 9>& m) {
    return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]};
}

void writePixelColor(std::uint8_t* dstRgb, std::uint8_t g, bool hasMask, bool isBone,
                     bool showOverlay, bool showMaskOnly) {
    std::uint8_t r = g, gr = g, b = g;
    if (showMaskOnly && hasMask) {
        r = isBone ? 245u : 16u;
        gr = isBone ? 235u : 22u;
        b = isBone ? 215u : 32u;
    } else if (showOverlay && isBone) {
        r = static_cast<std::uint8_t>(std::min(255, static_cast<int>(g * 0.55f + 115.0f)));
        gr = static_cast<std::uint8_t>(std::min(255, static_cast<int>(g * 0.72f + 45.0f)));
        b = static_cast<std::uint8_t>(std::min(255, static_cast<int>(g * 0.40f + 18.0f)));
    }
    dstRgb[0] = r; dstRgb[1] = gr; dstRgb[2] = b;
}

} // namespace

SkullRenderer::~SkullRenderer() { shutdown(); }

bool SkullRenderer::init(const std::string& shaderDir, std::string& error) {
    if (!gl::loadOpenGLFunctions()) {
        error = "Failed to load required OpenGL 3.3 functions.";
        return false;
    }

    namespace fs = std::filesystem;
    std::string vSrc = readTextFile(fs::u8path(shaderDir) / "skull.vert");
    std::string fSrc = readTextFile(fs::u8path(shaderDir) / "skull.frag");
    if (vSrc.empty()) vSrc = kFallbackVert;
    if (fSrc.empty()) fSrc = kFallbackFrag;
    shaderProgram_ = buildProgram(vSrc, fSrc, error);
    if (!shaderProgram_) return false;

    std::string vvSrc = readTextFile(fs::u8path(shaderDir) / "volume.vert");
    std::string vfSrc = readTextFile(fs::u8path(shaderDir) / "volume.frag");
    if (vvSrc.empty()) vvSrc = kFallbackVolVert;
    if (vfSrc.empty()) vfSrc = kFallbackVolFrag;
    volumeProgram_ = buildProgram(vvSrc, vfSrc, error);
    if (!volumeProgram_) return false;

    auto setupMeshVao = [](unsigned int& vao, unsigned int& vbo, unsigned int& ebo) {
        gl::GenVertexArrays(1, &vao);
        gl::GenBuffers(1, &vbo);
        gl::GenBuffers(1, &ebo);
        gl::BindVertexArray(vao);
        gl::BindBuffer(GL_ARRAY_BUFFER, vbo);
        gl::BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        gl::EnableVertexAttribArray(0);
        gl::VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(0));
        gl::EnableVertexAttribArray(1);
        gl::VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(sizeof(Vec3)));
        gl::EnableVertexAttribArray(2);
        gl::VertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(2u * sizeof(Vec3)));
        gl::BindVertexArray(0);
    };
    setupMeshVao(vao_, vbo_, ebo_);
    setupMeshVao(rawVao_, rawVbo_, rawEbo_);

    gl::GenVertexArrays(1, &emptyVao_);

    auto initTex2D = [](SliceTextureSlot& slot) {
        glGenTextures(1, &slot.texId);
        glBindTexture(GL_TEXTURE_2D, slot.texId);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, 0);
    };
    initTex2D(axialTex_);
    initTex2D(coronalTex_);
    initTex2D(sagittalTex_);
    initTex2D(rawAxialTex_);

    glGenTextures(1, &volumeTex3D_);
    glBindTexture(GL_TEXTURE_3D, volumeTex3D_);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_3D, 0);

    glGenTextures(1, &transferTex1D_);
    glBindTexture(GL_TEXTURE_1D, transferTex1D_);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_1D, 0);

    VolumeRenderSettings defaultVr{};
    updateTransferFunction(defaultVr);

    return ensureFramebuffer(fbo_, fboColorTex_, fboDepthRbo_, fboW_, fboH_, 800, 600) &&
           ensureFramebuffer(rawFbo_, rawFboTex_, rawFboRbo_, rawFboW_, rawFboH_, 600, 600) &&
           ensureFramebuffer(volFbo_, volFboTex_, volFboRbo_, volFboW_, volFboH_, 800, 600);
}

void SkullRenderer::shutdown() {
    auto delFbo = [](unsigned int& f, unsigned int& t, unsigned int& r, int& w, int& h) {
        if (f) { gl::DeleteFramebuffers(1, &f); f = 0; }
        if (t) { glDeleteTextures(1, &t); t = 0; }
        if (r) { gl::DeleteRenderbuffers(1, &r); r = 0; }
        w = h = 0;
    };
    delFbo(fbo_, fboColorTex_, fboDepthRbo_, fboW_, fboH_);
    delFbo(rawFbo_, rawFboTex_, rawFboRbo_, rawFboW_, rawFboH_);
    delFbo(volFbo_, volFboTex_, volFboRbo_, volFboW_, volFboH_);

    auto delSlot = [](SliceTextureSlot& s) {
        if (s.texId) { glDeleteTextures(1, &s.texId); s.texId = 0; }
        s.width = s.height = 0;
    };
    delSlot(axialTex_);
    delSlot(coronalTex_);
    delSlot(sagittalTex_);
    delSlot(rawAxialTex_);

    if (volumeTex3D_) { glDeleteTextures(1, &volumeTex3D_); volumeTex3D_ = 0; }
    if (transferTex1D_) { glDeleteTextures(1, &transferTex1D_); transferTex1D_ = 0; }
    if (vao_) { gl::DeleteVertexArrays(1, &vao_); vao_ = 0; }
    if (rawVao_) { gl::DeleteVertexArrays(1, &rawVao_); rawVao_ = 0; }
    if (emptyVao_) { gl::DeleteVertexArrays(1, &emptyVao_); emptyVao_ = 0; }
    if (vbo_) { gl::DeleteBuffers(1, &vbo_); vbo_ = 0; }
    if (ebo_) { gl::DeleteBuffers(1, &ebo_); ebo_ = 0; }
    if (rawVbo_) { gl::DeleteBuffers(1, &rawVbo_); rawVbo_ = 0; }
    if (rawEbo_) { gl::DeleteBuffers(1, &rawEbo_); rawEbo_ = 0; }
    if (shaderProgram_) { gl::DeleteProgram(shaderProgram_); shaderProgram_ = 0; }
    if (volumeProgram_) { gl::DeleteProgram(volumeProgram_); volumeProgram_ = 0; }
    indexCount_ = 0;
    rawIndexCount_ = 0;
    hasVolume3D_ = false;
}

bool SkullRenderer::ensureFramebuffer(unsigned int& fbo, unsigned int& tex, unsigned int& rbo,
                                      int& curW, int& curH, int width, int height) {
    width = std::clamp(width, 64, 4096);
    height = std::clamp(height, 64, 4096);
    if (fbo != 0 && width == curW && height == curH) return true;

    if (fbo) gl::DeleteFramebuffers(1, &fbo);
    if (tex) glDeleteTextures(1, &tex);
    if (rbo) gl::DeleteRenderbuffers(1, &rbo);

    gl::GenFramebuffers(1, &fbo);
    gl::BindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    gl::FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);

    gl::GenRenderbuffers(1, &rbo);
    gl::BindRenderbuffer(GL_RENDERBUFFER, rbo);
    gl::RenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
    gl::FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo);

    const GLenum status = gl::CheckFramebufferStatus(GL_FRAMEBUFFER);
    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) return false;
    curW = width;
    curH = height;
    return true;
}

void SkullRenderer::uploadMesh(const Mesh& mesh) {
    indexCount_ = mesh.indices.size();
    gl::BindVertexArray(vao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, vbo_);
    gl::BufferData(GL_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(mesh.vertices.size() * sizeof(Vertex)),
                   mesh.vertices.empty() ? nullptr : mesh.vertices.data(),
                   GL_STATIC_DRAW);
    gl::BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    gl::BufferData(GL_ELEMENT_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(mesh.indices.size() * sizeof(std::uint32_t)),
                   mesh.indices.empty() ? nullptr : mesh.indices.data(),
                   GL_STATIC_DRAW);
    gl::BindVertexArray(0);
}

void SkullRenderer::uploadRawMesh(const Mesh& rawMesh) {
    rawIndexCount_ = rawMesh.indices.size();
    gl::BindVertexArray(rawVao_);
    gl::BindBuffer(GL_ARRAY_BUFFER, rawVbo_);
    gl::BufferData(GL_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(rawMesh.vertices.size() * sizeof(Vertex)),
                   rawMesh.vertices.empty() ? nullptr : rawMesh.vertices.data(),
                   GL_STATIC_DRAW);
    gl::BindBuffer(GL_ELEMENT_ARRAY_BUFFER, rawEbo_);
    gl::BufferData(GL_ELEMENT_ARRAY_BUFFER,
                   static_cast<GLsizeiptr>(rawMesh.indices.size() * sizeof(std::uint32_t)),
                   rawMesh.indices.empty() ? nullptr : rawMesh.indices.data(),
                   GL_STATIC_DRAW);
    gl::BindVertexArray(0);
}

void SkullRenderer::uploadVolume3D(const Volume& volume) {
    if (!volume.valid() || volumeTex3D_ == 0) return;
    glBindTexture(GL_TEXTURE_3D, volumeTex3D_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    gl::TexImage3D(GL_TEXTURE_3D, 0, GL_R8, volume.width, volume.height, volume.depth,
                   0, GL_RED, GL_UNSIGNED_BYTE, volume.voxels.data());
    glBindTexture(GL_TEXTURE_3D, 0);
    hasVolume3D_ = true;
}

void SkullRenderer::updateTransferFunction(const VolumeRenderSettings& cfg) {
    if (transferTex1D_ == 0) return;
    std::array<std::uint8_t, 256 * 4> lut{};
    auto smoothstep = [](float e0, float e1, float x) {
        const float t = std::clamp((x - e0) / std::max(1e-4f, e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    for (int i = 0; i < 256; ++i) {
        const float d = static_cast<float>(i) / 255.0f;
        float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;

        if (cfg.preset == TransferPreset::CTBone) {
            const float wBone = smoothstep(0.45f, 0.72f, d);
            r = cfg.boneColor[0] * (0.75f + 0.25f * d);
            g = cfg.boneColor[1] * (0.72f + 0.28f * d);
            b = cfg.boneColor[2] * (0.68f + 0.32f * d);
            a = wBone * 0.85f;
        } else if (cfg.preset == TransferPreset::SoftTissueAndBone) {
            const float wSoft = smoothstep(0.18f, 0.30f, d) * (1.0f - smoothstep(0.45f, 0.58f, d));
            const float wBone = smoothstep(0.50f, 0.75f, d);
            r = cfg.softColor[0] * wSoft + cfg.boneColor[0] * wBone;
            g = cfg.softColor[1] * wSoft + cfg.boneColor[1] * wBone;
            b = cfg.softColor[2] * wSoft + cfg.boneColor[2] * wBone;
            a = std::clamp(wSoft * 0.14f + wBone * 0.85f, 0.0f, 1.0f);
        } else if (cfg.preset == TransferPreset::SkinAndSkull) {
            const float wSkin = smoothstep(0.16f, 0.28f, d) * (1.0f - smoothstep(0.36f, 0.48f, d));
            const float wBone = smoothstep(0.52f, 0.76f, d);
            r = 0.82f * wSkin + cfg.boneColor[0] * wBone;
            g = 0.64f * wSkin + cfg.boneColor[1] * wBone;
            b = 0.54f * wSkin + cfg.boneColor[2] * wBone;
            a = std::clamp(wSkin * 0.09f + wBone * 0.88f, 0.0f, 1.0f);
        } else if (cfg.preset == TransferPreset::MIP) {
            r = 0.25f + 0.75f * d;
            g = 0.55f + 0.45f * d;
            b = 0.80f + 0.20f * d;
            a = d;
        } else {
            // Custom ramp controlled by tfLow, tfMid, tfHigh.
            const float wSoft = smoothstep(cfg.tfLow, cfg.tfMid, d) * (1.0f - smoothstep(cfg.tfMid, cfg.tfHigh, d));
            const float wBone = smoothstep(cfg.tfMid, cfg.tfHigh, d);
            r = cfg.softColor[0] * wSoft + cfg.boneColor[0] * wBone;
            g = cfg.softColor[1] * wSoft + cfg.boneColor[1] * wBone;
            b = cfg.softColor[2] * wSoft + cfg.boneColor[2] * wBone;
            a = std::clamp(wSoft * 0.22f + wBone * 0.90f, 0.0f, 1.0f);
        }

        lut[i * 4 + 0] = static_cast<std::uint8_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
        lut[i * 4 + 1] = static_cast<std::uint8_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
        lut[i * 4 + 2] = static_cast<std::uint8_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
        lut[i * 4 + 3] = static_cast<std::uint8_t>(std::clamp(a * 255.0f, 0.0f, 255.0f));
    }

    glBindTexture(GL_TEXTURE_1D, transferTex1D_);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 256, 0, GL_RGBA, GL_UNSIGNED_BYTE, lut.data());
    glBindTexture(GL_TEXTURE_1D, 0);
}

unsigned int SkullRenderer::renderMeshIntoFbo(unsigned int vao, std::size_t indexCount,
                                              unsigned int& fbo, unsigned int& tex, unsigned int& rbo,
                                              int& curW, int& curH, int width, int height,
                                              const CameraSettings& camera, const RenderSettings& settings) {
    if (!ensureFramebuffer(fbo, tex, rbo, curW, curH, width, height)) {
        return tex;
    }

    gl::BindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, curW, curH);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glClearColor(settings.bgColor[0], settings.bgColor[1], settings.bgColor[2], 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (shaderProgram_ != 0 && indexCount > 0) {
        const float aspect = static_cast<float>(curW) / static_cast<float>(std::max(1, curH));
        const Mat4 proj = mat4Perspective(40.0f, aspect, 0.1f, 30.0f);
        const Mat4 view = mat4Translate(camera.panX, camera.panY, -camera.distance);
        const Mat4 model = mat4Multiply(mat4RotateX(camera.pitchDeg), mat4RotateY(camera.yawDeg));
        const auto normalMat = extractMat3(model);
        const float camPos[3] = {-camera.panX, -camera.panY, camera.distance};

        gl::UseProgram(shaderProgram_);
        gl::UniformMatrix4fv(gl::GetUniformLocation(shaderProgram_, "uModel"), 1, GL_FALSE, model.data());
        gl::UniformMatrix4fv(gl::GetUniformLocation(shaderProgram_, "uView"), 1, GL_FALSE, view.data());
        gl::UniformMatrix4fv(gl::GetUniformLocation(shaderProgram_, "uProj"), 1, GL_FALSE, proj.data());
        gl::UniformMatrix3fv(gl::GetUniformLocation(shaderProgram_, "uNormalMatrix"), 1, GL_FALSE, normalMat.data());
        gl::Uniform3fv(gl::GetUniformLocation(shaderProgram_, "uCameraPos"), 1, camPos);
        gl::Uniform3fv(gl::GetUniformLocation(shaderProgram_, "uBoneColor"), 1, settings.boneColor);
        gl::Uniform1f(gl::GetUniformLocation(shaderProgram_, "uLightIntensity"), settings.lightIntensity);
        gl::Uniform1f(gl::GetUniformLocation(shaderProgram_, "uRoughness"), settings.roughness);
        gl::Uniform1f(gl::GetUniformLocation(shaderProgram_, "uAoStrength"), settings.aoStrength);

        gl::BindVertexArray(vao);

        if (settings.mode == RenderMode::Transparent) {
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_FALSE);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            gl::Uniform1f(gl::GetUniformLocation(shaderProgram_, "uAlpha"), std::clamp(settings.surfaceAlpha, 0.10f, 0.92f));
            gl::Uniform1i(gl::GetUniformLocation(shaderProgram_, "uWireframeTint"), 0);
            glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indexCount), GL_UNSIGNED_INT, nullptr);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
        } else {
            glDisable(GL_BLEND);
            gl::Uniform1f(gl::GetUniformLocation(shaderProgram_, "uAlpha"), 1.0f);

            if (settings.mode == RenderMode::Solid || settings.mode == RenderMode::SolidWireframe) {
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
                gl::Uniform1i(gl::GetUniformLocation(shaderProgram_, "uWireframeTint"), 0);
                glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indexCount), GL_UNSIGNED_INT, nullptr);
            }

            if (settings.mode == RenderMode::Wireframe || settings.mode == RenderMode::SolidWireframe) {
                glEnable(GL_POLYGON_OFFSET_LINE);
                glPolygonOffset(-1.0f, -1.0f);
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
                gl::Uniform1i(gl::GetUniformLocation(shaderProgram_, "uWireframeTint"),
                              settings.mode == RenderMode::SolidWireframe ? 1 : 0);
                glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indexCount), GL_UNSIGNED_INT, nullptr);
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
                glDisable(GL_POLYGON_OFFSET_LINE);
            }
        }

        gl::BindVertexArray(0);
        gl::UseProgram(0);
    }

    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    return tex;
}

unsigned int SkullRenderer::render3D(int width, int height,
                                     const CameraSettings& camera,
                                     const RenderSettings& settings) {
    return renderMeshIntoFbo(vao_, indexCount_, fbo_, fboColorTex_, fboDepthRbo_, fboW_, fboH_,
                             width, height, camera, settings);
}

unsigned int SkullRenderer::renderRaw3D(int width, int height,
                                        const CameraSettings& camera,
                                        const RenderSettings& settings) {
    RenderSettings rawSettings = settings;
    rawSettings.aoStrength = 0.0f; // Raw before-refinement baseline without AO
    return renderMeshIntoFbo(rawVao_, rawIndexCount_, rawFbo_, rawFboTex_, rawFboRbo_, rawFboW_, rawFboH_,
                             width, height, camera, rawSettings);
}

unsigned int SkullRenderer::renderVolumeRayCast(int width, int height,
                                                const Volume& volume,
                                                const CameraSettings& camera,
                                                VolumeRenderSettings& vrSettings) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    if (!ensureFramebuffer(volFbo_, volFboTex_, volFboRbo_, volFboW_, volFboH_, width, height)) {
        return volFboTex_;
    }

    gl::BindFramebuffer(GL_FRAMEBUFFER, volFbo_);
    glViewport(0, 0, volFboW_, volFboH_);
    glDisable(GL_DEPTH_TEST);
    glClearColor(vrSettings.bgColor[0], vrSettings.bgColor[1], vrSettings.bgColor[2], 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    if (volumeProgram_ != 0 && hasVolume3D_ && volume.valid()) {
        const float sx = (volume.spacingX > 0.0f) ? volume.spacingX : 1.0f;
        const float sy = (volume.spacingY > 0.0f) ? volume.spacingY : 1.0f;
        const float sz = (volume.spacingZ > 0.0f) ? volume.spacingZ : 1.0f;
        const float ex = static_cast<float>(volume.width - 1) * sx;
        const float ey = static_cast<float>(volume.height - 1) * sy;
        const float ez = static_cast<float>(volume.depth - 1) * sz;
        const float maxE = std::max({ex, ey, ez, 1e-4f});
        const float boxHalf[3] = {ex / maxE, ey / maxE, ez / maxE};

        const Mat4 rot = mat4Multiply(mat4RotateX(camera.pitchDeg), mat4RotateY(camera.yawDeg));
        const auto invRot = transposeMat3(extractMat3(rot));
        const float camOrigin[3] = {-camera.panX, -camera.panY, camera.distance};
        const float aspect = static_cast<float>(volFboW_) / static_cast<float>(std::max(1, volFboH_));
        const float tanHalfFov = std::tan(42.0f * 0.5f * kPi / 180.0f);

        gl::UseProgram(volumeProgram_);
        gl::ActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_3D, volumeTex3D_);
        gl::Uniform1i(gl::GetUniformLocation(volumeProgram_, "uVolumeTex"), 0);

        gl::ActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_1D, transferTex1D_);
        gl::Uniform1i(gl::GetUniformLocation(volumeProgram_, "uTransferTex"), 1);

        gl::UniformMatrix3fv(gl::GetUniformLocation(volumeProgram_, "uInvRot"), 1, GL_FALSE, invRot.data());
        gl::Uniform3fv(gl::GetUniformLocation(volumeProgram_, "uCamOrigin"), 1, camOrigin);
        gl::Uniform3fv(gl::GetUniformLocation(volumeProgram_, "uBoxHalf"), 1, boxHalf);
        gl::Uniform3fv(gl::GetUniformLocation(volumeProgram_, "uBgColor"), 1, vrSettings.bgColor);
        gl::Uniform1f(gl::GetUniformLocation(volumeProgram_, "uAspect"), aspect);
        gl::Uniform1f(gl::GetUniformLocation(volumeProgram_, "uTanHalfFov"), tanHalfFov);
        gl::Uniform1f(gl::GetUniformLocation(volumeProgram_, "uStepSize"), vrSettings.stepSize);
        gl::Uniform1f(gl::GetUniformLocation(volumeProgram_, "uOpacityScale"), vrSettings.opacityScale);
        gl::Uniform1i(gl::GetUniformLocation(volumeProgram_, "uUseMip"), vrSettings.preset == TransferPreset::MIP ? 1 : 0);
        gl::Uniform1i(gl::GetUniformLocation(volumeProgram_, "uEnableShading"), vrSettings.enableShading ? 1 : 0);

        gl::BindVertexArray(emptyVao_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        gl::BindVertexArray(0);
        gl::UseProgram(0);
        gl::ActiveTexture(GL_TEXTURE0);
    }

    gl::BindFramebuffer(GL_FRAMEBUFFER, 0);
    const auto t1 = std::chrono::high_resolution_clock::now();
    vrSettings.lastRenderMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return volFboTex_;
}

void SkullRenderer::uploadRgbTexture(SliceTextureSlot& slot, int w, int h, const std::vector<std::uint8_t>& rgb) {
    if (slot.texId == 0 || w <= 0 || h <= 0) return;
    glBindTexture(GL_TEXTURE_2D, slot.texId);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (w != slot.width || h != slot.height) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
        slot.width = w;
        slot.height = h;
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

void SkullRenderer::updateMprTextures(const Volume& volume,
                                      const std::vector<std::uint8_t>& mask,
                                      int crossX, int crossY, int crossZ,
                                      bool showOverlay,
                                      bool showMaskOnly) {
    if (!volume.valid()) return;
    const int w = volume.width, h = volume.height, d = volume.depth;
    crossX = std::clamp(crossX, 0, w - 1);
    crossY = std::clamp(crossY, 0, h - 1);
    crossZ = std::clamp(crossZ, 0, d - 1);

    const bool hasMask = (mask.size() == volume.voxels.size());
    const std::size_t sliceStride = static_cast<std::size_t>(w) * h;

    // 1. Axial (XY at Z = crossZ)
    rgbScratch_.resize(sliceStride * 3u);
    const std::size_t zOff = static_cast<std::size_t>(crossZ) * sliceStride;
    for (std::size_t i = 0; i < sliceStride; ++i) {
        writePixelColor(rgbScratch_.data() + i * 3u, volume.voxels[zOff + i],
                        hasMask, hasMask && mask[zOff + i] != 0, showOverlay, showMaskOnly);
    }
    uploadRgbTexture(axialTex_, w, h, rgbScratch_);

    // 2. Coronal (XZ at Y = crossY) -> width = W, height = D
    rgbScratch_.resize(static_cast<std::size_t>(w) * d * 3u);
    for (int z = 0; z < d; ++z) {
        const std::size_t rowOff = static_cast<std::size_t>(z) * sliceStride + static_cast<std::size_t>(crossY) * w;
        const std::size_t dstRow = static_cast<std::size_t>(d - 1 - z) * w;
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = rowOff + x;
            writePixelColor(rgbScratch_.data() + (dstRow + x) * 3u, volume.voxels[idx],
                            hasMask, hasMask && mask[idx] != 0, showOverlay, showMaskOnly);
        }
    }
    uploadRgbTexture(coronalTex_, w, d, rgbScratch_);

    // 3. Sagittal (YZ at X = crossX) -> width = H, height = D
    rgbScratch_.resize(static_cast<std::size_t>(h) * d * 3u);
    for (int z = 0; z < d; ++z) {
        const std::size_t zBase = static_cast<std::size_t>(z) * sliceStride;
        const std::size_t dstRow = static_cast<std::size_t>(d - 1 - z) * h;
        for (int y = 0; y < h; ++y) {
            const std::size_t idx = zBase + static_cast<std::size_t>(y) * w + crossX;
            writePixelColor(rgbScratch_.data() + (dstRow + y) * 3u, volume.voxels[idx],
                            hasMask, hasMask && mask[idx] != 0, showOverlay, showMaskOnly);
        }
    }
    uploadRgbTexture(sagittalTex_, h, d, rgbScratch_);
}

unsigned int SkullRenderer::updateRawAxialTexture(const Volume& rawVolume, int sliceZ) {
    if (!rawVolume.valid()) return rawAxialTex_.texId;
    sliceZ = std::clamp(sliceZ, 0, rawVolume.depth - 1);
    const std::size_t pixels = rawVolume.slicePixelCount();
    const std::size_t off = static_cast<std::size_t>(sliceZ) * pixels;
    rgbScratch_.resize(pixels * 3u);
    for (std::size_t i = 0; i < pixels; ++i) {
        const std::uint8_t g = rawVolume.voxels[off + i];
        rgbScratch_[i * 3u + 0u] = g;
        rgbScratch_[i * 3u + 1u] = g;
        rgbScratch_[i * 3u + 2u] = g;
    }
    uploadRgbTexture(rawAxialTex_, rawVolume.width, rawVolume.height, rgbScratch_);
    return rawAxialTex_.texId;
}

bool SkullRenderer::saveFramebufferImage(int width, int height, const std::string& path, std::string& error) {
    if (width <= 0 || height <= 0) {
        error = "Invalid framebuffer dimensions for screenshot.";
        return false;
    }
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4u);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

    namespace fs = std::filesystem;
    fs::path outPath = fs::u8path(path);
    if (outPath.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(outPath.parent_path(), ec);
    }

#ifdef _WIN32
    Gdiplus::GdiplusStartupInput input;
    ULONG_PTR token = 0;
    if (Gdiplus::GdiplusStartup(&token, &input, nullptr) == Gdiplus::Ok) {
        CLSID pngClsid{};
        UINT num = 0, size = 0;
        Gdiplus::GetImageEncodersSize(&num, &size);
        bool foundPng = false;
        if (size > 0) {
            std::vector<std::uint8_t> encBuf(size);
            auto* codecs = reinterpret_cast<Gdiplus::ImageCodecInfo*>(encBuf.data());
            Gdiplus::GetImageEncoders(num, size, codecs);
            for (UINT i = 0; i < num; ++i) {
                if (std::wcscmp(codecs[i].MimeType, L"image/png") == 0) {
                    pngClsid = codecs[i].Clsid;
                    foundPng = true;
                    break;
                }
            }
        }

        bool savedOk = false;
        if (foundPng) {
            {
                Gdiplus::Bitmap bmp(width, height, PixelFormat32bppARGB);
                Gdiplus::Rect rect(0, 0, width, height);
                Gdiplus::BitmapData data{};
                if (bmp.LockBits(&rect, Gdiplus::ImageLockModeWrite, PixelFormat32bppARGB, &data) == Gdiplus::Ok) {
                    auto* dst = static_cast<std::uint8_t*>(data.Scan0);
                    for (int y = 0; y < height; ++y) {
                        const int srcY = height - 1 - y;
                        const std::uint8_t* srcRow = rgba.data() + static_cast<std::size_t>(srcY) * width * 4u;
                        std::uint8_t* dstRow = dst + static_cast<std::size_t>(y) * data.Stride;
                        for (int x = 0; x < width; ++x) {
                            dstRow[x * 4u + 0u] = srcRow[x * 4u + 2u];
                            dstRow[x * 4u + 1u] = srcRow[x * 4u + 1u];
                            dstRow[x * 4u + 2u] = srcRow[x * 4u + 0u];
                            dstRow[x * 4u + 3u] = 255u;
                        }
                    }
                    bmp.UnlockBits(&data);
                    savedOk = (bmp.Save(outPath.wstring().c_str(), &pngClsid, nullptr) == Gdiplus::Ok);
                }
            }
        }
        Gdiplus::GdiplusShutdown(token);
        if (savedOk) return true;
        error = "GDI+ failed to write PNG screenshot: " + path;
        return false;
    }
#endif
    error = "Failed to save screenshot to: " + path;
    return false;
}

} // namespace skullview
