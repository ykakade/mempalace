"""Optional Linux startup hook for a dedicated MemPalace environment.

See docs/single-owner-guard.md. Keep startup independent of Chroma and MemPalace
so proxy clients do not pay the cost of importing either package.
"""

import fcntl
import os
import sys
import threading
from importlib.machinery import PathFinder
from pathlib import Path
from types import ModuleType

_CHROMA = "chromadb.api.shared_system_client"
_BACKEND = "mempalace.backends.chroma"
_palace: Path
_fd: int | None = None
_mutex = threading.Lock()


class PalaceOwnedByHub(RuntimeError):
    """A direct open would bypass the designated hub."""


class GuardOutdated(ImportError):
    """The installed packages no longer expose the expected open boundaries."""


def _after_fork() -> None:
    global _fd
    # Never unlock the parent's shared open file description.
    if _fd is not None:
        os.close(_fd)
        _fd = None
    _mutex.release()


def require_ownership(path: str) -> None:
    """Hold one nonblocking lock for the life of the owning process."""
    global _fd
    if Path(path).resolve() != _palace:
        return
    refused = f"{_palace} is reserved for the MemPalace hub. Check the hub and retry through it."
    with _mutex:
        if _fd is not None:
            return
        if os.environ.get("MEMPALACE_GUARD_OWNER") != "1":
            raise PalaceOwnedByHub(refused)
        try:
            fd = os.open(
                f"{_palace}.guard-owner.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
            )
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                os.close(fd)
                raise
        except OSError as exc:
            raise PalaceOwnedByHub(f"{refused} Cannot lock palace: {exc}") from exc
        _fd = fd


def _patch(module: ModuleType) -> None:
    from functools import wraps
    from inspect import signature

    try:
        if module.__name__ == _BACKEND:
            backend = module.ChromaBackend
            prepare = backend._prepare_palace_for_open
            if not isinstance(vars(backend)["_prepare_palace_for_open"], staticmethod):
                raise TypeError("expected static pre-open check")

            @wraps(prepare)
            def guarded_prepare(palace_path):
                require_ownership(palace_path)
                return prepare(palace_path)

            backend._prepare_palace_for_open = staticmethod(guarded_prepare)
        else:
            client = module.SharedSystemClient
            init = client.__init__
            params = signature(init)
            if tuple(params.parameters) != ("self", "settings"):
                raise TypeError("unexpected SharedSystemClient constructor")

            @wraps(init)
            def guarded_init(self, *args, **kwargs):
                bound = params.bind(self, *args, **kwargs)
                bound.apply_defaults()
                settings = bound.arguments["settings"]
                if settings.is_persistent:
                    require_ownership(settings.persist_directory)
                init(self, *args, **kwargs)

            client.__init__ = guarded_init
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise GuardOutdated(f"Check the single-owner guard against {module.__name__}") from exc


class _GuardFinder:
    """Wrap only the two source modules, before import returns to the caller."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (_CHROMA, _BACKEND):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            raise GuardOutdated(f"Cannot guard {fullname}")
        original = spec.loader.exec_module

        def execute(module):
            original(module)
            _patch(module)

        spec.loader.exec_module = execute
        return spec


_finder = _GuardFinder()


def install() -> None:
    """Install once at interpreter startup, before either client is imported."""
    global _palace
    if _finder in sys.meta_path:
        return
    if _CHROMA in sys.modules or _BACKEND in sys.modules:
        # Python's site module swallows ordinary exceptions from .pth files.
        raise SystemExit("Install the single-owner guard before importing Chroma or MemPalace")
    try:
        path = Path(os.environ.get("MEMPALACE_GUARD_PALACE", "~/.mempalace/palace")).expanduser()
        if not path.is_absolute():
            raise SystemExit("MEMPALACE_GUARD_PALACE must be an absolute path")
        _palace = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"Cannot resolve protected palace: {exc}") from exc
    # A fork during acquisition must not leak an unpublished fd to the child.
    os.register_at_fork(
        before=_mutex.acquire, after_in_parent=_mutex.release, after_in_child=_after_fork
    )
    sys.meta_path.insert(0, _finder)
