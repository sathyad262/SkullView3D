#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <GL/gl.h>
#include <cstddef>
#include <cstdint>

#ifndef APIENTRYP
#define APIENTRYP APIENTRY *
#endif

// Core OpenGL 3.3 constants needed on Windows (gl.h only defines GL 1.1).
#ifndef GL_ARRAY_BUFFER
#define GL_ARRAY_BUFFER                   0x8892
#define GL_ELEMENT_ARRAY_BUFFER           0x8893
#define GL_STATIC_DRAW                    0x88E4
#define GL_FRAGMENT_SHADER                0x8B30
#define GL_VERTEX_SHADER                  0x8B31
#define GL_COMPILE_STATUS                 0x8B81
#define GL_LINK_STATUS                    0x8B82
#define GL_INFO_LOG_LENGTH                0x8B84
#define GL_FRAMEBUFFER                    0x8D40
#define GL_RENDERBUFFER                   0x8D41
#define GL_COLOR_ATTACHMENT0              0x8CE0
#define GL_DEPTH_ATTACHMENT               0x8D00
#define GL_DEPTH_COMPONENT24              0x81A6
#define GL_FRAMEBUFFER_COMPLETE           0x8CD5
#define GL_CLAMP_TO_EDGE                  0x812F
#define GL_TEXTURE0                       0x84C0
#define GL_TEXTURE1                       0x84C1
#define GL_POLYGON_OFFSET_LINE            0x2A02
#endif
#ifndef GL_TEXTURE_3D
#define GL_TEXTURE_3D                     0x806F
#define GL_TEXTURE_WRAP_R                 0x8072
#define GL_R8                             0x8229
#endif

using GLchar = char;
using GLsizeiptr = std::ptrdiff_t;

using PFNGLCREATESHADERPROC = GLuint(APIENTRYP)(GLenum);
using PFNGLSHADERSOURCEPROC = void(APIENTRYP)(GLuint, GLsizei, const GLchar* const*, const GLint*);
using PFNGLCOMPILESHADERPROC = void(APIENTRYP)(GLuint);
using PFNGLGETSHADERIVPROC = void(APIENTRYP)(GLuint, GLenum, GLint*);
using PFNGLGETSHADERINFOLOGPROC = void(APIENTRYP)(GLuint, GLsizei, GLsizei*, GLchar*);
using PFNGLDELETESHADERPROC = void(APIENTRYP)(GLuint);
using PFNGLCREATEPROGRAMPROC = GLuint(APIENTRYP)(void);
using PFNGLATTACHSHADERPROC = void(APIENTRYP)(GLuint, GLuint);
using PFNGLLINKPROGRAMPROC = void(APIENTRYP)(GLuint);
using PFNGLGETPROGRAMIVPROC = void(APIENTRYP)(GLuint, GLenum, GLint*);
using PFNGLGETPROGRAMINFOLOGPROC = void(APIENTRYP)(GLuint, GLsizei, GLsizei*, GLchar*);
using PFNGLUSEPROGRAMPROC = void(APIENTRYP)(GLuint);
using PFNGLDELETEPROGRAMPROC = void(APIENTRYP)(GLuint);
using PFNGLGETUNIFORMLOCATIONPROC = GLint(APIENTRYP)(GLuint, const GLchar*);
using PFNGLUNIFORM1IPROC = void(APIENTRYP)(GLint, GLint);
using PFNGLUNIFORM1FPROC = void(APIENTRYP)(GLint, GLfloat);
using PFNGLUNIFORM3FVPROC = void(APIENTRYP)(GLint, GLsizei, const GLfloat*);
using PFNGLUNIFORMMATRIX3FVPROC = void(APIENTRYP)(GLint, GLsizei, GLboolean, const GLfloat*);
using PFNGLUNIFORMMATRIX4FVPROC = void(APIENTRYP)(GLint, GLsizei, GLboolean, const GLfloat*);

using PFNGLGENVERTEXARRAYSPROC = void(APIENTRYP)(GLsizei, GLuint*);
using PFNGLBINDVERTEXARRAYPROC = void(APIENTRYP)(GLuint);
using PFNGLDELETEVERTEXARRAYSPROC = void(APIENTRYP)(GLsizei, const GLuint*);
using PFNGLGENBUFFERSPROC = void(APIENTRYP)(GLsizei, GLuint*);
using PFNGLBINDBUFFERPROC = void(APIENTRYP)(GLenum, GLuint);
using PFNGLBUFFERDATAPROC = void(APIENTRYP)(GLenum, GLsizeiptr, const void*, GLenum);
using PFNGLDELETEBUFFERSPROC = void(APIENTRYP)(GLsizei, const GLuint*);
using PFNGLENABLEVERTEXATTRIBARRAYPROC = void(APIENTRYP)(GLuint);
using PFNGLVERTEXATTRIBPOINTERPROC = void(APIENTRYP)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*);

using PFNGLGENFRAMEBUFFERSPROC = void(APIENTRYP)(GLsizei, GLuint*);
using PFNGLBINDFRAMEBUFFERPROC = void(APIENTRYP)(GLenum, GLuint);
using PFNGLDELETEFRAMEBUFFERSPROC = void(APIENTRYP)(GLsizei, const GLuint*);
using PFNGLFRAMEBUFFERTEXTURE2DPROC = void(APIENTRYP)(GLenum, GLenum, GLenum, GLuint, GLint);
using PFNGLGENRENDERBUFFERSPROC = void(APIENTRYP)(GLsizei, GLuint*);
using PFNGLBINDRENDERBUFFERPROC = void(APIENTRYP)(GLenum, GLuint);
using PFNGLDELETERENDERBUFFERSPROC = void(APIENTRYP)(GLsizei, const GLuint*);
using PFNGLRENDERBUFFERSTORAGEPROC = void(APIENTRYP)(GLenum, GLenum, GLsizei, GLsizei);
using PFNGLFRAMEBUFFERRENDERBUFFERPROC = void(APIENTRYP)(GLenum, GLenum, GLenum, GLuint);
using PFNGLCHECKFRAMEBUFFERSTATUSPROC = GLenum(APIENTRYP)(GLenum);

using PFNGLACTIVETEXTUREPROC = void(APIENTRYP)(GLenum);
using PFNGLTEXIMAGE3DPROC = void(APIENTRYP)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*);

namespace skullview::gl {

extern PFNGLCREATESHADERPROC CreateShader;
extern PFNGLSHADERSOURCEPROC ShaderSource;
extern PFNGLCOMPILESHADERPROC CompileShader;
extern PFNGLGETSHADERIVPROC GetShaderiv;
extern PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog;
extern PFNGLDELETESHADERPROC DeleteShader;
extern PFNGLCREATEPROGRAMPROC CreateProgram;
extern PFNGLATTACHSHADERPROC AttachShader;
extern PFNGLLINKPROGRAMPROC LinkProgram;
extern PFNGLGETPROGRAMIVPROC GetProgramiv;
extern PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog;
extern PFNGLUSEPROGRAMPROC UseProgram;
extern PFNGLDELETEPROGRAMPROC DeleteProgram;
extern PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation;
extern PFNGLUNIFORM1IPROC Uniform1i;
extern PFNGLUNIFORM1FPROC Uniform1f;
extern PFNGLUNIFORM3FVPROC Uniform3fv;
extern PFNGLUNIFORMMATRIX3FVPROC UniformMatrix3fv;
extern PFNGLUNIFORMMATRIX4FVPROC UniformMatrix4fv;

extern PFNGLGENVERTEXARRAYSPROC GenVertexArrays;
extern PFNGLBINDVERTEXARRAYPROC BindVertexArray;
extern PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays;
extern PFNGLGENBUFFERSPROC GenBuffers;
extern PFNGLBINDBUFFERPROC BindBuffer;
extern PFNGLBUFFERDATAPROC BufferData;
extern PFNGLDELETEBUFFERSPROC DeleteBuffers;
extern PFNGLENABLEVERTEXATTRIBARRAYPROC EnableVertexAttribArray;
extern PFNGLVERTEXATTRIBPOINTERPROC VertexAttribPointer;

extern PFNGLGENFRAMEBUFFERSPROC GenFramebuffers;
extern PFNGLBINDFRAMEBUFFERPROC BindFramebuffer;
extern PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers;
extern PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D;
extern PFNGLGENRENDERBUFFERSPROC GenRenderbuffers;
extern PFNGLBINDRENDERBUFFERPROC BindRenderbuffer;
extern PFNGLDELETERENDERBUFFERSPROC DeleteRenderbuffers;
extern PFNGLRENDERBUFFERSTORAGEPROC RenderbufferStorage;
extern PFNGLFRAMEBUFFERRENDERBUFFERPROC FramebufferRenderbuffer;
extern PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus;

extern PFNGLACTIVETEXTUREPROC ActiveTexture;
extern PFNGLTEXIMAGE3DPROC TexImage3D;

bool loadOpenGLFunctions();

} // namespace skullview::gl
