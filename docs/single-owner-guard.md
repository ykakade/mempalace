# Reserve a Chroma palace for one hub on Linux

Use this optional guard when every client runs in a dedicated Python environment
on one host. It blocks direct opens of one palace, including reads, even when the
hub is down. Configure hub forwarding and test your proxies first. The guard
does not forward requests or start a hub.

## Install and check

Stop all processes that use the palace. Activate the dedicated virtual environment.
From the source checkout, copy both files into that environment. This affects
every Python process in it. A normal MemPalace install leaves the guard off.

```sh
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cp scripts/single_owner/mempalace_guard.py "$site/"
cp scripts/single_owner/mempalace_guard.pth "$site/"
python scripts/check_single_owner.py
```

Run the check after each upgrade and before starting the hub. It uses a temporary
palace and fresh interpreters. It checks that an ordinary peer cannot open the
palace even before the owner starts. Then it starts an owner and tries a second
owner while the first one holds the lock. Both checks exercise MemPalace's
pre-open pass and a direct Chroma client. A failed check should stop deployment.

## Run

Set `MEMPALACE_GUARD_PALACE` to the same absolute path for **all** processes
before Python starts. It defaults to `~/.mempalace/palace`. This setting selects
the protected path. Configure MemPalace to use that same palace separately.
The parent directory must exist and the hub must be able to write there.

```sh
export MEMPALACE_GUARD_PALACE="$HOME/.mempalace/palace"
MEMPALACE_GUARD_OWNER=1 mempalace serve
```

Set the owner flag only for the hub. Leave it unset for CLI commands, hooks and
stdio proxies. If a client reports `PalaceOwnedByHub`, check the hub and its
routing settings. For direct maintenance, stop the hub, run one command with
the owner flag, then restart the hub.

## What the guard covers

The startup hook waits for each package to load. It checks ownership before
MemPalace can quarantine segments or update SQLite and before Chroma constructs
a persistent shared system. It resolves symlinks and leaves unrelated palaces
and ephemeral clients alone. An incompatible hook target raises `GuardOutdated`.

The first authorized open takes a nonblocking exclusive `flock` on
`<resolved-palace>.guard-owner.lock`. The process keeps the lock after clients
close. Process exit releases it. Never delete or replace the lock file while
the hub runs. A forked child must acquire its own lock for a new open.
Do not use inherited Chroma handles in a child.

This protects cooperating processes on a local filesystem. Other environments,
Python with site initialization disabled, direct file access and a missing
startup hook can bypass it. Keep the path and its symlinks stable. The guard
cannot repair existing damage or prevent an interrupted write. It depends on
internal package methods, so repeat the check when either package changes.

To remove the guard, stop all clients and the hub. Remove the two copied files
from the dedicated environment and restart the processes.
