"""Exercise the optional startup hook in isolated interpreters."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux deployment guard")
GUARD = Path(__file__).resolve().parents[1] / "scripts" / "single_owner"


def _run(palace: Path, code: str, *, owner: bool = False) -> None:
    env = dict(
        os.environ, MEMPALACE_GUARD_PALACE=str(palace), MEMPALACE_GUARD_OWNER=str(int(owner))
    )
    startup = f"""
import os, site, sys
from pathlib import Path
palace = Path(os.environ["MEMPALACE_GUARD_PALACE"])
site.addsitedir({str(GUARD)!r})
assert "chromadb" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", startup + dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_non_owner_refused_before_repairs_and_raw_open(tmp_path):
    palace = tmp_path / "palace"
    palace.mkdir()
    (tmp_path / "alias").symlink_to(palace)
    _run(
        palace,
        """
        from mempalace.backends import chroma
        import chromadb

        def unexpected(*args):
            raise AssertionError("ran quarantine without ownership")

        chroma._quarantine_hnsw_under_palace_lock = unexpected
        for attempt in (
            lambda: chroma.ChromaBackend.make_client(str(palace)),
            lambda: chromadb.PersistentClient(path=str(palace.parent / "alias")),
        ):
            try:
                attempt()
            except RuntimeError as exc:
                assert type(exc).__name__ == "PalaceOwnedByHub", exc
            else:
                raise AssertionError("non-owner opened the palace")
        assert not list(palace.iterdir())
        chromadb.PersistentClient(path=str(palace.parent / "unrelated"))
        chromadb.EphemeralClient()
    """,
    )


def test_owner_keeps_lock_until_exit(tmp_path):
    palace = tmp_path / "palace"
    _run(
        palace,
        """
        import chromadb
        from mempalace.backends.chroma import ChromaBackend
        client = chromadb.PersistentClient(path=str(palace))
        client.close()
        ChromaBackend.make_client(str(palace)).close()
        import fcntl
        with open(str(palace) + ".guard-owner.lock", "a") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AssertionError("owner lost the lock after close")
    """,
        owner=True,
    )
    _run(
        palace,
        """
        import chromadb
        chromadb.PersistentClient(path=str(palace))
    """,
        owner=True,
    )


def test_second_owner_cannot_open(tmp_path):
    import fcntl

    palace = tmp_path / "palace"
    with (tmp_path / "palace.guard-owner.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        _run(
            palace,
            """
            import chromadb
            try:
                chromadb.PersistentClient(path=str(palace))
            except RuntimeError as exc:
                assert type(exc).__name__ == "PalaceOwnedByHub", exc
            else:
                raise AssertionError("second owner opened the palace")
            assert not palace.exists()
        """,
            owner=True,
        )


def test_fork_does_not_inherit_ownership(tmp_path):
    _run(
        tmp_path / "palace",
        """
        import mempalace_guard as guard
        guard.install()
        guard.require_ownership(palace)
        child = os.fork()
        if not child:
            try:
                guard.require_ownership(palace)
            except guard.PalaceOwnedByHub:
                os._exit(0)
            os._exit(1)
        assert os.waitpid(child, 0)[1] == 0
        guard.require_ownership(palace)
        """,
        owner=True,
    )


def test_lock_file_symlink_fails_closed(tmp_path):
    (tmp_path / "palace.guard-owner.lock").symlink_to(tmp_path / "other")
    _run(
        tmp_path / "palace",
        """
        import mempalace_guard as guard
        try:
            guard.require_ownership(palace)
        except guard.PalaceOwnedByHub as exc:
            assert isinstance(exc.__cause__, OSError)
        else:
            raise AssertionError("followed lock symlink")
        """,
        owner=True,
    )
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize("name", ["chromadb.api.shared_system_client", "mempalace.backends.chroma"])
def test_missing_hook_target_aborts_import(tmp_path, name):
    (tmp_path / (name.split(".")[-1] + ".py")).write_text("", encoding="utf-8")
    _run(
        tmp_path / "palace",
        f"""
        import mempalace_guard as guard
        from importlib.util import module_from_spec
        spec = guard._finder.find_spec({name!r}, [str(palace.parent)])
        try:
            spec.loader.exec_module(module_from_spec(spec))
        except guard.GuardOutdated:
            pass
        else:
            raise AssertionError("loaded incompatible module without a guard")
        """,
    )
