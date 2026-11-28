"""POSIX process ownership; the lock inode must never be removed."""
import errno
import fcntl
import os
import stat
from pathlib import Path
from types import TracebackType
from typing import Self


class CoordinatorAlreadyRunning(RuntimeError):
    pass


def private_state_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Coordinator state directory must be private and owned by this user")
    return path


class SharedProcessLock:
    def __init__(self, state_dir: Path) -> None:
        self._path = state_dir
        self._fd: int | None = None

    def __enter__(self) -> Self:
        if self._fd is not None:
            raise RuntimeError("Lock is already acquired")
        directory = private_state_dir(self._path)
        fd = os.open(directory / "coordinator.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                raise PermissionError("Unsafe lock file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN):
                    raise CoordinatorAlreadyRunning("Coordinator already owns this directory") from exc
                raise
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
