"""Builds the Lattigo bridge with ``go build -buildmode=c-shared`` and packs it into a platform wheel.

Needs Go (the version of go.mod) and a C compiler for cgo (gcc or clang; MinGW-w64 on Windows). ``GO`` overrides the
go executable. The library does not use the Python C API, so the wheel is tagged py3-none-<platform>.
"""

import os
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

try:
    from wheel.bdist_wheel import bdist_wheel
except ImportError:  # wheel >= 0.44 moved it into setuptools
    from setuptools.command.bdist_wheel import bdist_wheel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ckksml_lattigo import library_name  # noqa: E402


class BuildGo(build_py):
    def run(self):
        super().run()
        go = os.environ.get("GO") or shutil.which("go")
        if not go:
            raise RuntimeError("building ckksml-lattigo needs Go (https://go.dev/dl/) on PATH or in $GO")
        target = os.path.join(self.build_lib, "ckksml_lattigo", library_name())
        os.makedirs(os.path.dirname(target), exist_ok=True)
        env = dict(os.environ, CGO_ENABLED="1")
        flags = ["-mod=vendor"] if os.path.isdir(os.path.join(HERE, "vendor")) else []
        # -buildvcs=false: no git metadata in the library (reproducible, and git may refuse a checkout owned by
        # another user, as in build containers)
        subprocess.run([go, "build", *flags, "-trimpath", "-buildvcs=false", "-ldflags=-s -w", "-buildmode=c-shared",
                        "-o", target, "."], cwd=HERE, env=env, check=True)
        header = os.path.splitext(target)[0] + ".h"
        if os.path.exists(header):
            os.remove(header)


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": BuildGo, "bdist_wheel": PlatformWheel}, distclass=BinaryDistribution)
