"""Check a guard installation against a disposable palace in fresh interpreters."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def _probe(mode: str) -> None:
    if "mempalace_guard" not in sys.modules:
        raise SystemExit("Missing startup hook. Check the active environment and .pth file.")

    import chromadb
    from mempalace_guard import PalaceOwnedByHub

    from mempalace.backends.chroma import ChromaBackend

    path = os.environ["MEMPALACE_GUARD_PALACE"]
    if mode == "owner":
        ChromaBackend.make_client(path)
        _run(path, "contender")
        return

    for attempt in (ChromaBackend._prepare_palace_for_open, chromadb.PersistentClient):
        try:
            attempt(path)
        except PalaceOwnedByHub:
            continue
        raise SystemExit(f"{mode} bypassed the guard through {attempt.__name__}")


def _run(path: str, mode: str) -> None:
    env = dict(
        os.environ,
        MEMPALACE_GUARD_PALACE=path,
        MEMPALACE_GUARD_OWNER="0" if mode == "peer" else "1",
    )
    subprocess.run([sys.executable, __file__, mode], env=env, check=True, timeout=60)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory(prefix="guard-check-") as root:
            palace = str(Path(root).resolve() / "palace")
            _run(palace, "peer")
            _run(palace, "owner")
        print("The owner opened the scratch palace. Both direct opens failed for each peer.")
    elif sys.argv[1:] in (["peer"], ["owner"], ["contender"]):
        _probe(sys.argv[1])
    else:
        raise SystemExit("Run check_single_owner.py without arguments")
