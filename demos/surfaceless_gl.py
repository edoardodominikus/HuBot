"""Software (Mesa llvmpipe) surfaceless EGL context for MuJoCo, used when the GPUs are reserved."""
import os

os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import ctypes

from OpenGL import EGL

EGL_PLATFORM_SURFACELESS_MESA = 0x31DD


class SurfacelessContext:
    def __init__(self, width, height):
        from OpenGL.EGL.EXT.platform_base import eglGetPlatformDisplayEXT
        self.display = eglGetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA, EGL.EGL_DEFAULT_DISPLAY, None)
        major, minor = EGL.EGLint(), EGL.EGLint()
        if not EGL.eglInitialize(self.display, ctypes.pointer(major), ctypes.pointer(minor)):
            raise RuntimeError("eglInitialize failed")
        attribs = (EGL.EGLint * 13)(EGL.EGL_RED_SIZE, 8, EGL.EGL_GREEN_SIZE, 8, EGL.EGL_BLUE_SIZE, 8,
                                    EGL.EGL_DEPTH_SIZE, 24, EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT,
                                    EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT, EGL.EGL_NONE)
        cfg, n = EGL.EGLConfig(), EGL.EGLint()
        if not EGL.eglChooseConfig(self.display, attribs, ctypes.pointer(cfg), 1, ctypes.pointer(n)) or n.value < 1:
            # surfaceless displays may expose configs without PBUFFER
            attribs[10] = EGL.EGL_NONE
            EGL.eglChooseConfig(self.display, attribs, ctypes.pointer(cfg), 1, ctypes.pointer(n))
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        self.context = EGL.eglCreateContext(self.display, cfg, EGL.EGL_NO_CONTEXT, None)
        if not self.context:
            raise RuntimeError("eglCreateContext failed")
        self.make_current()

    def make_current(self):
        if not EGL.eglMakeCurrent(self.display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, self.context):
            raise RuntimeError("eglMakeCurrent failed")

    def free(self):
        EGL.eglMakeCurrent(self.display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
        EGL.eglDestroyContext(self.display, self.context)

    def __del__(self):
        pass


def install():
    """Make mujoco.Renderer use the software context (call before creating any Renderer)."""
    import mujoco
    import mujoco.gl_context as glc
    glc.GLContext = SurfacelessContext
    mujoco.gl_context.GLContext = SurfacelessContext
    import mujoco.renderer as mr
    if hasattr(mr, "gl_context"):
        mr.gl_context.GLContext = SurfacelessContext
