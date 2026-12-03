#include "gl_loader.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace skullview::gl {

PFNGLCREATESHADERPROC CreateShader = nullptr;
PFNGLSHADERSOURCEPROC ShaderSource = nullptr;
PFNGLCOMPILESHADERPROC CompileShader = nullptr;
PFNGLGETSHADERIVPROC GetShaderiv = nullptr;
PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog = nullptr;
PFNGLDELETESHADERPROC DeleteShader = nullptr;
PFNGLCREATEPROGRAMPROC CreateProgram = nullptr;
PFNGLATTACHSHADERPROC AttachShader = nullptr;
PFNGLLINKPROGRAMPROC LinkProgram = nullptr;
PFNGLGETPROGRAMIVPROC GetProgramiv = nullptr;
PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog = nullptr;
PFNGLUSEPROGRAMPROC UseProgram = nullptr;
PFNGLDELETEPROGRAMPROC DeleteProgram = nullptr;
PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation = nullptr;
PFNGLUNIFORM1IPROC Uniform1i = nullptr;
PFNGLUNIFORM1FPROC Uniform1f = nullptr;
PFNGLUNIFORM3FVPROC Uniform3fv = nullptr;
PFNGLUNIFORMMATRIX3FVPROC UniformMatrix3fv = nullptr;
PFNGLUNIFORMMATRIX4FVPROC UniformMatrix4fv = nullptr;

PFNGLGENVERTEXARRAYSPROC GenVertexArrays = nullptr;
PFNGLBINDVERTEXARRAYPROC BindVertexArray = nullptr;
PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays = nullptr;
PFNGLGENBUFFERSPROC GenBuffers = nullptr;
PFNGLBINDBUFFERPROC BindBuffer = nullptr;
PFNGLBUFFERDATAPROC BufferData = nullptr;
PFNGLDELETEBUFFERSPROC DeleteBuffers = nullptr;
PFNGLENABLEVERTEXATTRIBARRAYPROC EnableVertexAttribArray = nullptr;
PFNGLVERTEXATTRIBPOINTERPROC VertexAttribPointer = nullptr;

PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
PFNGLGENRENDERBUFFERSPROC GenRenderbuffers = nullptr;
PFNGLBINDRENDERBUFFERPROC BindRenderbuffer = nullptr;
PFNGLDELETERENDERBUFFERSPROC DeleteRenderbuffers = nullptr;
PFNGLRENDERBUFFERSTORAGEPROC RenderbufferStorage = nullptr;
PFNGLFRAMEBUFFERRENDERBUFFERPROC FramebufferRenderbuffer = nullptr;
PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;

PFNGLACTIVETEXTUREPROC ActiveTexture = nullptr;
PFNGLTEXIMAGE3DPROC TexImage3D = nullptr;

template <typename T>
static bool loadProc(T& fn, const char* name) {
    fn = reinterpret_cast<T>(glfwGetProcAddress(name));
    return fn != nullptr;
}

bool loadOpenGLFunctions() {
    bool ok = true;
    ok &= loadProc(CreateShader, "glCreateShader");
    ok &= loadProc(ShaderSource, "glShaderSource");
    ok &= loadProc(CompileShader, "glCompileShader");
    ok &= loadProc(GetShaderiv, "glGetShaderiv");
    ok &= loadProc(GetShaderInfoLog, "glGetShaderInfoLog");
    ok &= loadProc(DeleteShader, "glDeleteShader");
    ok &= loadProc(CreateProgram, "glCreateProgram");
    ok &= loadProc(AttachShader, "glAttachShader");
    ok &= loadProc(LinkProgram, "glLinkProgram");
    ok &= loadProc(GetProgramiv, "glGetProgramiv");
    ok &= loadProc(GetProgramInfoLog, "glGetProgramInfoLog");
    ok &= loadProc(UseProgram, "glUseProgram");
    ok &= loadProc(DeleteProgram, "glDeleteProgram");
    ok &= loadProc(GetUniformLocation, "glGetUniformLocation");
    ok &= loadProc(Uniform1i, "glUniform1i");
    ok &= loadProc(Uniform1f, "glUniform1f");
    ok &= loadProc(Uniform3fv, "glUniform3fv");
    ok &= loadProc(UniformMatrix3fv, "glUniformMatrix3fv");
    ok &= loadProc(UniformMatrix4fv, "glUniformMatrix4fv");

    ok &= loadProc(GenVertexArrays, "glGenVertexArrays");
    ok &= loadProc(BindVertexArray, "glBindVertexArray");
    ok &= loadProc(DeleteVertexArrays, "glDeleteVertexArrays");
    ok &= loadProc(GenBuffers, "glGenBuffers");
    ok &= loadProc(BindBuffer, "glBindBuffer");
    ok &= loadProc(BufferData, "glBufferData");
    ok &= loadProc(DeleteBuffers, "glDeleteBuffers");
    ok &= loadProc(EnableVertexAttribArray, "glEnableVertexAttribArray");
    ok &= loadProc(VertexAttribPointer, "glVertexAttribPointer");

    ok &= loadProc(GenFramebuffers, "glGenFramebuffers");
    ok &= loadProc(BindFramebuffer, "glBindFramebuffer");
    ok &= loadProc(DeleteFramebuffers, "glDeleteFramebuffers");
    ok &= loadProc(FramebufferTexture2D, "glFramebufferTexture2D");
    ok &= loadProc(GenRenderbuffers, "glGenRenderbuffers");
    ok &= loadProc(BindRenderbuffer, "glBindRenderbuffer");
    ok &= loadProc(DeleteRenderbuffers, "glDeleteRenderbuffers");
    ok &= loadProc(RenderbufferStorage, "glRenderbufferStorage");
    ok &= loadProc(FramebufferRenderbuffer, "glFramebufferRenderbuffer");
    ok &= loadProc(CheckFramebufferStatus, "glCheckFramebufferStatus");

    ok &= loadProc(ActiveTexture, "glActiveTexture");
    ok &= loadProc(TexImage3D, "glTexImage3D");
    return ok;
}

} // namespace skullview::gl
