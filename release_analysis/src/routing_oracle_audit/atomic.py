"""OS-level no-replace publication primitives for canonical directories."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
from pathlib import Path

from .errors import InputValidationError


_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_DARWIN_RENAME_EXCL = 0x00000004


def publish_directory_noreplace(staging: Path, destination: Path) -> None:
    """Atomically rename a staged directory and refuse an existing destination."""

    if (
        staging.is_symlink()
        or not staging.is_dir()
        or staging.parent.resolve(strict=True) != destination.parent.resolve(strict=True)
    ):
        raise InputValidationError(
            "ATOMIC_PUBLISH_LAYOUT_INVALID",
            "Staging and destination must be sibling directories on one filesystem.",
        )
    source_bytes = os.fsencode(staging)
    destination_bytes = os.fsencode(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    ctypes.set_errno(0)
    if sys.platform.startswith("linux"):
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise InputValidationError(
                "ATOMIC_NOREPLACE_UNAVAILABLE",
                "The formal Linux runtime lacks renameat2(RENAME_NOREPLACE).",
            )
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        result = renameat2(
            _AT_FDCWD,
            source_bytes,
            _AT_FDCWD,
            destination_bytes,
            _RENAME_NOREPLACE,
        )
    elif sys.platform == "darwin":
        renamex_np = getattr(libc, "renamex_np", None)
        if renamex_np is None:
            raise InputValidationError(
                "ATOMIC_NOREPLACE_UNAVAILABLE",
                "The local runtime lacks renamex_np(RENAME_EXCL).",
            )
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        result = renamex_np(source_bytes, destination_bytes, _DARWIN_RENAME_EXCL)
    else:
        raise InputValidationError(
            "ATOMIC_NOREPLACE_UNAVAILABLE",
            "This platform has no approved atomic no-replace directory primitive.",
        )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
            raise InputValidationError(
                "ATOMIC_PUBLISH_DESTINATION_EXISTS",
                "The publication destination must remain absent.",
            )
        raise InputValidationError(
            "ATOMIC_PUBLISH_FAILED",
            "The operating system rejected no-replace directory publication.",
        )
