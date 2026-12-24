# benchmark-ready

Prepares the machine before a benchmark, supervises it during the run and restores it
exactly afterwards, whatever happens to the run. It is the one machine-wide tool for
benchmarking on the machine; each project runs its own benchmark and asks this tool for a
quiet, known and recorded machine. Standard-library Python (3.11+), no dependencies.
Everything machine-specific lives in a host profile outside the repository;
[hosts/example.toml](hosts/example.toml) shows every key with invented names, and
[benchmark_ready/profile.py](benchmark_ready/profile.py) holds the defaults.

## Who it is for

Any project that benchmarks on the machine: assistant and agent evaluations,
`llama-server` sweeps, voice and media benches, and work not yet planned. Nothing in the
code or the defaults belongs to one project. A project's own services, containers and
locks appear only as entries in the machine's host profile (for example as `[live]`
services that must stay idle, or `[containers]` projects to stop).

## Setting up for your workload

[docs/workloads.md](docs/workloads.md) is the practical guide: first steps on a new
machine, then, for each kind of benchmark (a single command, a server you send requests
to, a model in a live Ollama, work in Docker containers, a CPU-only benchmark, GPU work
outside a lease), the profile settings and `bench with` options to use, how to start its
processes so they count as the benchmark's own, what most often contaminates a window and
a minimal script. The rest of this README is the reference.

## Interface (the contract)

Other projects and scripts depend on what this section lists. It changes only compatibly:
nothing listed is removed or renamed, new options and profile keys are optional with a
default that keeps the old behaviour, and JSON output only gains keys.
[tests/test_interface.py](tests/test_interface.py) fails if any of it breaks.

### Entry point

```
bin/bench <command> [options]
```

Run it from the clone, or by its full path from anywhere; the examples below write that
path as `$BENCH` (for example `BENCH=/path/to/benchmark-ready/bin/bench`). `bin/bench`
reads the host profile from `$BENCH_PROFILE`, else
`~/.config/benchmark-ready/<short hostname>.toml`, and runs `bench.py --profile PROFILE`
with `/usr/bin/python3 -I`; without a profile it exits 2. (`bench.py` alone takes
`--profile`, else `$BENCH_HOST_PROFILE`.) Call `bin/bench` rather than
importing the `benchmark_ready` package, whose modules are not an interface. A project may
keep a thin wrapper that calls it (for example to pin `BENCH_PROFILE`). `bench.py` stays at
the top of the repository: a running session's ExecStopPost, its dead-man timer and a
manual bench mode's timer call it by path, through the hidden subcommands `drive`,
`deadman`, `deadman-manual`, `lease-run`, `lease-baseline`, `lease-sample` and
`lease-exec`, whose arguments are part of the contract too.

### Leases: the main commands

```
bench with --max DUR [--owner-approved TEXT] [--idle DUR] [--wait-lease DUR]
           [--toggle K=V]... [--keep-project NAME]... [--harness DIR]
           [--subject ollama --ollama-model NAME...] [--follow] -- CMD...
bench ready  --token T --duration S [--wait DUR] [--swap-reset-above MIB]
bench window open  --token T [--duration S]      # -> {"window": ID}
bench window close --token T --window ID         # verdict
bench exec   --token T [--name N] -- CMD...
bench record --token T [--public] [--out PATH]
bench status | probe | identity | recover | swap-reset
bench prepare --max DUR (--owner-pid PID | --idle DUR) [--owner-approved TEXT]
              [--wait-lease DUR] [--toggle K=V]... [--keep-project NAME]...
              [--harness DIR] [--subject ollama --ollama-model NAME...]
bench restore --token T                          # prepare and restore: manual use only
```

- **`with`** is the everyday entry point for scripts and agents. It starts the lease as its
  own transient systemd unit and returns within about a minute (`--follow` waits for the
  end, and for the unit's restore to finish, up to 10 minutes, so its `restored` is final) with the lease's `token`, `session`, `unit` and `phase`. Inside the unit the
  machine is prepared (dead-man timer armed, GPU lock taken, bench mode on, toggles
  applied, prepare record written, the lease's own idle baseline measured, cool-down,
  first gate), then `CMD` runs in the same unit with `BENCH_TOKEN`, `BENCH_SESSION` and
  `BENCH_LEASE_DIR` exported (see "Environment" below). Preparation's gate stops only
  for faults that need a person, drift of the quiet state, values that cannot be read,
  an unknown nvidia-powerd state and a live service that restarted, and waits for Ollama
  to have nothing loaded; transient conditions (timers, swap, busy processes, a busy
  GPU) are left to `ready` ("First gate" under "A lease"). The lease holds the GPU lock
  for its whole life, so `CMD` must not take it again. When `CMD` ends, crashes or
  reaches `--max`, the machine is restored; `CMD` and everything it started (its
  process group) are stopped first. Its output is in the lease folder's `command.log`
  and the unit's journal. An agent launches `with` and polls `bench status`.
- **`ready`**, between iterations: optional swap reset through the root helper (when more
  than `--swap-reset-above` MiB is in use), the baseline's life-cycle, cool-down and the
  gate for an iteration of `--duration` seconds. It is the full quiet check, so call it
  before the first window too: the lease's preparation did not wait for a quiet machine.
  It returns within 3 minutes (or `--wait`); 75 means call it again.
- **`window open`** re-runs the instant checks (lease, drift of the quiet state, timers due
  within `--duration`, other benchmark processes) and refuses with 75 if any fails;
  otherwise it reads the opening counters and starts the 1 Hz sampler. **`window close`**
  reads the closing counters and judges the window with the session's contamination rule;
  exit 0 clean, 1 contaminated (with the reasons).
- **`exec`** runs an extra process of the benchmark's own (a model server, for example) as
  a transient unit bound to the lease: it is counted as own, and stops when the lease
  ends.
- **`record`** prints the machine-state record (below); `--public` only its public part.
- **`prepare`** holds a lease without a command, for manual work. It needs an owner:
  `--owner-pid PID` (the lease ends once that process has gone) or `--idle DUR` (the lease
  ends when no token call comes within that long; every token call renews it). There is no
  parent-pid default, which would be an agent's short-lived shell. **`restore`** ends a
  lease now.
- **`status`** prints bench mode and the current lease (phase, progress, time left, idle
  time, end reason, `baseline_gate`, `first_gate`), or the last lease; never the token. A lease that has
  not ended but whose unit is not running (its front end died, or the unit never started)
  is not taken as current and is shown with `"stale": true`.

`--max` (1 s to 24 h) is always a hard cap. Above 2 hours it needs the owner's approval
(item 5 under "Recommended practice on a shared machine"): without
`--owner-approved "<who and when>"` the lease is refused with exit 3. The text is kept in
the lease state and the private record. Only one lease starts at a time: the front end
claims `leases/claim.json` with `O_EXCL` before it starts the unit, and the claim is
released when the lease ends (one whose lease ended, or whose unit never started within 5
minutes, is stale and taken over). `--idle` applies to `with` too. `--wait-lease` waits
for another lease or session to end instead of refusing. `--toggle` takes
`gpu_clock_lock=MIN,MAX` (MHz; one value locks both), `cpu_turbo=on|off` or `swappiness=N`
(0 to 100); toggles need the root helper and are restored per item. `gpu_clock_lock` on a
machine whose profile has no GPU exits 2.

Options of `with` and `prepare` that describe the benchmark (all optional; without them a
lease behaves as before). They are checked before anything starts: a bad value exits 2,
and `--keep-project` exits 3 when Docker cannot list containers, as that is no usage
error (and 2 when the profile says the machine has no Docker).

- `--keep-project NAME` (repeatable) keeps a compose project running for this lease only,
  on top of the profile's `containers.keep_projects`; the next lease follows the profile
  again. NAME must be a compose project with a running container when the lease starts.
  One that the profile stops (`stop_projects`, `ci_projects`) is allowed and logged. The
  names are kept in the lease and in the quiet state, so the gate, `quiet check`,
  reconcile and every restore path see the same set.
- `--harness DIR` names the caller's git repository. Its commit and dirty state at lease
  start are recorded (`public.harness.caller`; the path only in the private part), and a
  tree dirty at lease start or at `record`, or a different commit at `record`, makes the
  run not publishable (below). Dirty means anywhere in that repository, as the commit is
  the whole repository's HEAD. DIR must be a git repository with a commit.
- `--subject ollama` with `--ollama-model NAME` (repeatable, at least one; only with
  `--subject ollama`) makes the profile's live Ollama (`live.ollama_unit`,
  `live.ollama_url`, both needed) what the lease measures. See "Subject: Ollama" under "A
  lease".

A Docker container started with `--label benchmark-ready.session=$BENCH_SESSION` is the
lease's own (see "Labelled containers" under "A lease").

**Environment.** A lease's units get only `PATH`, `HOME`, `LANG`, `TZ`,
`XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS` from the caller, passed by name. The token
and the variables named in the profile's `lease.pass_env` (API keys a project's benchmark
needs, for example) are written to `env.json` (mode 0600) in the lease folder and read at
start by the command's unit (`lease-run`) and by exec units (`lease-exec`). No value is ever
on a command line or in a unit's properties.

**The token.** Units name only the lease's session and read the token from the mode-700
lease folder; the token is printed once, to the caller of `with` or `prepare`. Agents and
scripts running under the same user account are trusted: any of them can read the lease
folder. The token only prevents mistakes, such as one benchmark's commands acting on
another's lease; it is not a security boundary.

**Output contract.** Every lease command prints one JSON object on stdout; logs go to
stderr. Exit codes:

| Exit | Meaning |
|---|---|
| 0 | ok (`with`, `prepare`: the lease started; check `phase`) |
| 1 | not clean (window), incomplete restore, or `with --follow` whose command failed |
| 2 | usage or profile error |
| 3 | refused: another lease or session, the GPU lock held elsewhere, no root helper |
| 4 | needs a person: gate abort (not on mains, wrong power profile...), sensors missing, no valid baseline, warmer baseline for too long, failed swap reset |
| 5 | lease lost: no lease with this token, or it ended, expired, went idle or lost its unit |
| 75 | not yet: still preparing, cooling, re-baselining or gating; call again |

Once a lease is lost, every `--token` call exits 5.

### How a project uses it

```sh
#!/bin/sh
# my-bench.sh, run as: "$BENCH" with --max 2h -- ./my-bench.sh
set -eu
BENCH=/path/to/benchmark-ready/bin/bench   # the lease's command gets few variables
"$BENCH" exec --token "$BENCH_TOKEN" --name server -- ./my-server --port 8080
i=0
while [ "$i" -lt 5 ]; do
  rc=0; "$BENCH" ready --token "$BENCH_TOKEN" --duration 120 >/dev/null || rc=$?
  case $rc in
    0) ;;
    75) sleep 30; continue ;;       # not yet: cooling down or waiting for the gate
    *) exit "$rc" ;;                # 4 needs a person, 5 lease lost
  esac
  out=$("$BENCH" window open --token "$BENCH_TOKEN" --duration 120) || continue  # 75
  w=$(printf '%s' "$out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["window"])')
  ./measure-once > "result-$i.json"
  if "$BENCH" window close --token "$BENCH_TOKEN" --window "$w" > "window-$i.json"; then
    i=$((i + 1))                    # clean: keep it
  fi                                # contaminated: measure again
done
```

The script keeps its own results; the window verdicts (`window-$i.json`) and the records
in the lease folder say whether each measurement may be counted. For each kind of
benchmark, see [docs/workloads.md](docs/workloads.md).

### Other commands and exit codes

Every command exits 2 when the profile cannot be read or has an unknown key (argparse also
exits 2 on a usage error) and 3 when it is refused: bench mode held by another live
session, the root helper missing, or a public summary that would leak a path. These
commands keep their earlier exit codes.

| Command | What it does | Exit |
|---|---|---|
| `probe` | Read-only snapshot: sensors, GPU, memory, containers, platform, nvidia-powerd | 0 |
| `identity` | Read-only software, platform, GPU and GPU power identity (`gpu_power`) | 0 |
| `quiet on --max DURATION [--owner-pid PID] [--reason R]` | Bench mode by hand. Prints the lease token that `off` needs; a dead-man timer restores after `--max` (1 s to 24 h, as `90m`, `2h`, `1h30m`) or once the owner has gone. The owner is the calling shell unless `--owner-pid` names a longer-lived process | 0; 2 without `--max`; 3 refused |
| `quiet off [--token T] [--session S] [--force] [--waive NAME...] [--reason R]` | Restore. Needs the token, a provably dead owner or `--force` (never on another live session). `--session S` ends lease S and is accepted only from inside that lease's own units (its ExecStopPost), so another agent cannot end a lease by mistake; from anywhere else use the token or `restore` | 0 restored; 1 incomplete; 3 refused |
| `quiet status`, `quiet reconcile [--token T]` | State and deviations; bring drifted items back | 0 |
| `quiet check` | Deviations from the recorded quiet state | 0 none; 1 some |
| `baseline [--seconds N]` | Idle baseline (see thermal below). `--seconds` lengthens it: in mode `fixed` the whole measurement (at least `thermal.baseline_min_s`, 600 s), in mode `settle` the reference after settling (at least `thermal.reference_s`) | 0 valid; 1 invalid; 2 bench mode off |
| `cooldown` | Wait until cool against the baseline; fails closed on missing sensors | 0 cool; 1 not; 2 no usable baseline |
| `gate [--token T] [--session S] [--duration S] [--vram-ref MIB] [--wait S]` | Quiet-state check | 0 pass; 75 wait; 2 abort |
| `run PLAN [--follow]`, `resume SESSION [--follow]` | Deprecated (use `with`). Start or resume a session under systemd (below); prints the session, folder and unit | 0 started; 1 not started (bench mode on, no such session, bad plan); with `--follow`, 130 when stopped by Ctrl-C or a closed terminal |
| `stop SESSION` | Deprecated. Stop a running session; restore follows | 0; 1 |
| `aggregate SESSION` | Deprecated. Private and sanitised public summaries; prints their folder | 0; 3 leak found |
| `sessions` | Deprecated. List sessions in the results folder | 0 |
| `recover` | Boot-time recovery (see [systemd/](systemd/)) | 0; 1 restore incomplete |
| `swap-reset` | Empty swap through the root helper (`sudo -n`) | 0 done; 1 failed or refused; 3 no helper |

### Host profile

TOML, one per machine, outside the repository. The schema and defaults are `DEFAULTS` in
[benchmark_ready/profile.py](benchmark_ready/profile.py);
[hosts/example.toml](hosts/example.toml) shows the keys with invented names. Unknown keys are an error, so a typo cannot silently
disable a check. A new key always has a default that keeps the earlier behaviour, so an
existing profile loads unchanged. A key is never removed or renamed; if one ever must be,
the old name stays accepted as an alias. Plans (`run PLAN`) follow the same rule; their
keys are in [benchmark_ready/plan.py](benchmark_ready/plan.py) and the
[examples/](examples/).

## Recommended practice on a shared machine

When several people, agents or scripts benchmark on one machine, each should follow these
every time. The tools enforce some of them (the GPU lock is taken by every lease, and a
lease over two hours is refused without approval); the rest depend on each user.

1. **Check bench mode and the GPU lock before using the GPU.** `bin/bench quiet status`
   must say `"bench_mode": "off"` unless you hold the lease yourself. The GPU lock is the
   file in the profile's `paths.gpu_lock`; a session holds it with `flock` for its whole
   run. `flock -n LOCK true` fails whilst someone holds it. A lease (`bench with`) holds it
   for you; a benchmark outside a lease holds the same lock for its whole run (`flock LOCK
   command`). An accuracy-only run (one that reports no timing, energy or throughput
   figures) needs only that lock, not a lease, and may make no timing claims at all: its
   machine was not quiet, gated or recorded.
2. **Wait whilst a lease is held before any heavy CPU work** (`bin/bench status` shows the
   current lease). That covers any Docker build (`docker build`, `docker compose build`,
   buildx or a build inside a container) and equally test suites run with `docker run`,
   compiles and other long CPU-bound jobs. They load CPU, memory and disk for long
   stretches and would make the gate wait or iterations re-queue.
3. **Run `bin/bench ready`** (under a lease; 0 ready, 75 not yet) or `bin/bench gate`
   (exit 0 pass, 75 wait, 2 abort) before measuring, the first window included: a
   lease's preparation does not wait for a quiet machine. Measure only on a pass, inside
   a `window open` / `window close` pair when the figures are to count.
4. **Never stop another session's benchmark.** Another session's processes, units and
   lease are never killed or released; wait for them instead. Never use `quiet off --force`
   on another session's lease (a provably dead owner needs no `--force`).
5. **Two hours unattended at most.** An agent may start a benchmark (`with` or `prepare`)
   without asking the owner as long as `--max` is 2 hours or less. Anything longer needs
   the owner's approval first; pass it as `--owner-approved "<who and when>"`, which is
   recorded. Without it a longer lease is refused (exit 3). The limit is the owner's
   policy, fixed in code (`MAX_UNATTENDED_S` in
   [benchmark_ready/leases.py](benchmark_ready/leases.py)), not a profile setting.

## Setup

1. Copy [hosts/example.toml](hosts/example.toml) to
   `~/.config/benchmark-ready/<short hostname>.toml` (`hostname -s`) and describe the
   machine. Real profiles never go into the repository; `.gitignore` keeps `hosts/` to the
   example.
2. Check it: `bin/bench probe` (read-only).
3. Optional: install the root helper (below) and the boot recovery unit
   ([systemd/](systemd/)).

```
bin/bench <command>                                    # profile from the default path
BENCH_PROFILE=/path/to/profile.toml bin/bench <command>
python3 -I bench.py --profile PROFILE <command>        # what bin/bench runs
```

Defaults when the profile does not set them: state in `~/.local/state/benchmark-ready`,
results in `~/bench-results` and transient systemd units named `bench-*`.

By default the profile describes a machine with Docker and an NVIDIA GPU read through
`nvidia-smi`. A machine without them says so, and the tools then never run `docker` or
`nvidia-smi`, in a lease, its restore, boot recovery or the read-only commands (except
that a GPU clock lock recorded before the profile was changed is still reset on restore):

- `containers.docker = false`: no container is listed, stopped or removed, boot recovery
  does not wait for Docker, and `probe` shows `containers_running` as null. Every project
  list (`containers.stop_projects`, `ci_projects`, `keep_projects` and `live.projects`)
  must then be empty, or the profile is refused; so is `--keep-project`.
- `sensors.gpu = "none"`: no GPU value is read and every GPU field (in `probe`,
  `identity`, the gate, baselines, samples and the machine-state record) is null, never
  zero. The baseline and the cool-down judge the CPU package (and the fans) only; the
  gate's GPU checks (foreign or busy GPU process, free VRAM, GPU temperature) and a
  window's GPU checks are skipped, and a window sampler that did not start does not
  contaminate a window. `gate.nvidia_powerd` must then be `"any"`. The GPU lock is still
  taken, so a lease still excludes other benchmarks that honour it.

## Components

Modules of the `benchmark_ready` package, by what they own:

| Module | Owns |
|---|---|
| `cli` | The commands above |
| `leases`, `leasefile`, `record` | Leases: `with`, `prepare` and the token commands; a lease's files; the machine-state record |
| `profile`, `plan` | Host profile schema and defaults; plan schema, checks and slot order |
| `quiet` | Bench mode: the state file, lease, user units, toggle records, reconcile, restore, status |
| `containers`, `display`, `roothelper` | The items bench mode changes: Docker containers; panel and sound; the root helper (toggles, swap reset, CPU energy) |
| `lease` | Ownership of bench mode and the GPU benchmark lock |
| `probe` | Every read of machine state (sensors, GPU, CPU, memory, processes, containers, units, timers, power, nvidia-powerd) |
| `identity`, `modelfiles` | What code ran (software, live services, GPU power); model and binary file identity |
| `cgroups` | Whose processes are whose: the session's own units, live services, kernel threads, foreign |
| `gate`, `thermal` | Is the machine quiet and in the expected state; is it cool |
| `supervise` | Launch under systemd (sessions, leases and their units), the dead-man timers, ending a lease, boot recovery |
| `driver` | One session: order, journal and resume, retries, the slot loop, the manifest |
| `swap`, `contamination`, `sampler`, `energy` | Swap resets in a session; the measured window and the contamination rule; 1 Hz samples; CPU and GPU energy |
| `workloads/` | What is measured, one module per kind (see "Adding a workload") |
| `aggregate` | Private and public summaries |
| `hostio`, `store`, `journal`, `errors` | The machine boundary (tests replace it), durable files, the session journal, shared errors |

- **quiet** (with `containers`, `display` and `roothelper`): machine state only. Takes the
  lease, records each item before changing it (containers by id with compose project,
  service, dependencies and health; runtime-masked user units; panel brightness and volume;
  root toggles), stops CI runners only when idle (re-checked immediately before each stop),
  and restores per item, best effort, in dependency order, waiting for each container to be
  at least as healthy as recorded (healthy > starting > unhealthy; one not healthy when
  stopped passes). The state is cleared only when every item is back or waived (`off --waive
  NAME`). Brightness and volume that cannot be set (no graphical session, for example after
  a reboot before login) stay pending in `display-pending.json` and are applied by boot
  recovery once someone logs in, or by the next `quiet off` or `quiet on`; after 24 h they
  are dropped and kept as a note in the history. Other benchmark processes are never killed:
  bench mode is refused whilst one runs and the driver waits. Root toggles are recorded as
  pending before the helper runs, and restore resets every recorded toggle. A runtime mask
  has no effect on a unit whose file is in the user's config directory (that directory
  outranks `/run`); such a unit is stopped instead, recorded as `stopped_only`, and kept
  stopped by reconcile and the gate.
- **lease**: an owner record (session token plus the driver's unit or a pid with its start
  time) in the state file. `off` needs the token, a provably dead owner (including a
  different boot) or `--force`. A flock serialises every state change, and the driver holds
  the shared GPU benchmark lock for the whole session.
- **probe**: every read; a value that cannot be read is null, never zero and never a crash.
  Temperatures come from hwmon, processes from `/proc`. Each snapshot records
  nvidia-powerd's state (`active_state`, and `load_state`, which is `not-found` when it is
  not installed).
- **gate**: lease and recorded state still in force, permanently masked units still masked,
  no timer due within the iteration, live services idle (cgroup CPU), no busy or forbidden
  process (exact `comm`; the session's own processes recognised by cgroup), no swapping, no
  foreign GPU process, free VRAM within tolerance of the session reference, Ollama with
  nothing loaded (when the profile names one; inside a lease whose subject is Ollama, only
  its declared models), mains power, the expected power profile and,
  when `gate.nvidia_powerd` is not `any`, nvidia-powerd in the expected state (see "GPU
  power"). Each reason has a kind; a caller may pass `defer`, a subset of
  `gate.DEFERRABLE` (timers, swap, busy and forbidden processes, CPU idle, a busy live
  service, a busy or foreign GPU process, VRAM), to list those under `deferred` instead
  of counting them. Only a lease's first gate does; the session driver, `bench gate` and
  `ready` count every reason. An abort, drift, a value that cannot be read and Ollama's
  loaded models are never deferred.
- **thermal**: the only definition of "cool". Rolling median of the CPU package, GPU within
  margin and not still falling fast (no GPU rule when `sensors.gpu = "none"`), fans within
  margin, K consecutive passes and a minimum
  gap. A missing value is never cool; a timeout re-baselines and re-queues the iteration.
  The late-rise allowance of a baseline (the last sixth against the rest) widens with sensor
  noise: on a sensor with +-3 C of noise a +3 C rise in the last 100-150 s can pass, which
  shifts the reference by about 1-2 C, within `margin_c`. A baseline that passes its maximum
  age is replaced before the next slot; `thermal.rebaseline_each_round` starts every round
  with a fresh one. Every baseline (start, resume, age, per round, cool-down timeout) takes
  one path: a re-baseline first cools down against the current baseline (with the minimum
  gap), and a baseline warmer than the session's first (from the journal) by more than the
  margin is not adopted. It is measured again every `thermal.warmer_retry_s` (default 1 h)
  for up to `thermal.warmer_max_s` (4 h); then the session ends with the reason. A session
  uses only baselines it measured itself: one stored by an earlier session or by `bench
  baseline` is never adopted, and only the session's own first baseline is the reference for
  "warmer". Each baseline's provenance (session and time) is in the journal, in every
  iteration's `result.json` and in both summaries; a baseline from another session blocks
  publishing.
  `thermal.baseline_mode` chooses how a baseline is measured. `fixed` (the default):
  `baseline_min_s` (at least 600 s) of samples, valid when the last two thirds are flat
  (Theil-Sen slope of CPU package and GPU within `baseline_slope_max`), the last sixth sits
  with the rest (`baseline_step_max_c`, widened to three standard errors) and no sample is
  missing. `settle`: sample until the slopes over the last `settle_window_s` (120 s) are
  within `baseline_slope_max` for `settle_consecutive` (3) checks in a row, with no sample
  missing in the window, then take `reference_s` (60 s) of samples; the baseline is the
  reference's median. The reference is invalid if a sample is missing or its level sits
  off the settle window's (the same step test); its 60 s are too short for a slope test.
  A sensor missing for `missing_max_s` ends it invalid at once, and so does not settling
  within `settle_max_s` (1800 s). Between samples, a process that is not the benchmark's
  own (its units and labelled containers; live services excluded; kernel threads judged,
  as in the gate) using more than `settle_proc_cpu_pct_max` (5%, the default of
  `gate.max_proc_cpu_pct`) of one core starts settling again from scratch, also during
  the reference. On a quiet machine the first reference ends about 3-4 minutes after the
  start (120 + 10 s to settle, then 60 s). The baseline record adds `mode`, `settle_s`,
  `restarts` (time and reason), `reference` (start, end, span, samples) and
  `foreign_top`, the five foreign processes with the most CPU over the whole measurement
  (comm, pid, kind, CPU-s, highest % of a core; never a command line or path). Only
  `mode` reaches the public record.
- **energy**: CPU package energy (RAPL, through the root helper's read-only `cpu-energy`
  verb, as the counters are root-only) and GPU energy (NVML total energy, where `nvidia-smi
  --query-gpu=total_energy_consumption` exists), read at the start and end of each measured
  window only, never at 1 Hz. Counter wraparound is handled with `max_energy_range_uj`. Each
  iteration records package and subzone joules and mean watts (with `cpu_warning` if a
  package's subzones add up to more than the package). Where the driver lacks the NVML field
  (for example the 550 series), `gpu_j_sampled` estimates GPU energy from the 1 Hz power
  samples, integrated over exactly the window between the two readings (both on the
  monotonic clock; each power sample is timed when `nvidia-smi` delivered it, not when the
  record was written; power is interpolated at the edges and the last reading held to the
  end). The aggregate and public summary give joules per request (`cpu_j_per_request`,
  `gpu_j_per_request`, `gpu_sampled_j_per_request`) beside the tokens each request covers
  (`prompt_tokens_per_request`, `generated_tokens_per_request`): the window is mostly prompt
  processing, so it is never divided by generated tokens alone. Only the sampled GPU power
  can be split by phase, using each request's `prompt_ms` and `predicted_ms` ending at its
  reply: `gpu_sampled_j_per_prompt_token` and `gpu_sampled_j_per_generated_token` (estimates
  at 1 Hz). The two phases add up to less than the window's `gpu_j_sampled`: the window also
  holds the gaps between phases (HTTP round trips, tokenising, the server's bookkeeping
  between one request's reply and the next one's prompt processing), which belong to
  neither. RAPL gives one CPU total per window, so CPU energy is per request only. An
  unavailable reading is null, unless the plan sets `require_cpu_energy = true`: then the
  session will not start without it and an iteration that loses it fails.
- **sampler**: 1 Hz series per iteration, including throttle reasons, the enforced GPU
  power limit (`gpu.enforced_power_limit`, which nvidia-powerd moves), system CPU idle and
  the CPU seconds of every live-service cgroup. Fans are read through the SMM interface,
  which stalls the CPU, so only every `sensors.fan_sample_s`.
- **workloads** (`workloads/`): `dry-sleep`, `dry-cpu`, `command` (any external measurement
  printing JSON) and `llama-server` (flags must contain `--fit off`, `-ngl`, `-c`, `-np 1`
  and any MoE override in full, as `-x V` or `--x=V`; transient unit bound to the driver;
  refuses a port already in use and checks `/props` reports the planned model and context;
  uncounted warm-up; every request's `prompt_n` and `predicted_n` must match the plan;
  reload figure with page-cache residency, optional cold start; full argv, build options and
  the llama-fit-params output recorded). `params.env` (a table) sets the server's
  environment, passed to the unit as `--setenv` and to the `--version` and `ldd` identity
  calls, for example `LD_LIBRARY_PATH` for a build that bundles its CUDA runtime in `lib/`.
  Every CUDA library `ldd` lists, for the binary and for any `libggml-cuda*.so` backend
  beside it or in the build's `lib/` (loaded at run time in `GGML_BACKEND_DL` builds), must
  resolve (`=> not found` fails the configuration before the first slot). `cuda_build` is
  true when anything CUDA is linked or the CMake cache says `GGML_CUDA`, false when the
  cache says otherwise, and unknown (which blocks publishing) when neither tells; the
  binary's sha256 and each library's resolved file are recorded.
- **driver**, **supervise**, **swap**, **contamination**: the plan's order, journal, retries
  and manifest; launch, dead-man and recovery; the plan's swap resets; the measured window
  and the contamination rule. **aggregate**: per-launch medians, then mean, SD, min-max and
  every value across launches; exclusions counted by reason.

## A lease

The design behind `with` (and `prepare`), for anyone changing it.

- **Its own unit.** The front end writes the lease file and starts
  `<prefix>-<session>.service` (session `lease-<UTC time>-<4 hex>`) with
  `RuntimeMaxSec=<--max>` and `ExecStopPost=bench.py quiet off --session S`, so the machine
  is restored after any end of the unit, a SIGKILL of its main process included. A kill of
  the whole unit (`systemctl kill -s KILL`, whose default `--kill-whom=all` also kills
  the ExecStopPost process) is restored by the dead-man timer instead, within about 65 s
  (the next "second line" bullet). The unit runs the hidden
  `lease-run`, which arms the every-minute dead-man timer before anything can wait, so a
  killed preparation is still restored. The caller's shell is not the owner: an agent's
  tool call can end and its shell exit without effect.
- **Own processes.** Everything in a unit named under the marker `<prefix>-<session>`
  (`.service`, or `-*.service` / `-*.scope`) is the benchmark's own: the command, `exec`
  units, the window sampler and the baseline unit; so are the lease's labelled containers
  and, in a window, its subject's unit (both below). Anything else, an agent's own shell
  included, is foreign to the gate and the contamination rule. `exec` units are bound to
  the lease unit (`BindsTo=`) and are also stopped explicitly before the restore.
- **The second line.** The dead-man timer ends a lease once `--max` has passed, its unit
  has gone, no token call came within `--idle`, or the owner process of a manual lease
  has gone. Boot recovery ends any lease whose unit did not survive the reboot.
  Restore paths by how a lease ends: a normal end, `--max` or `systemctl stop` restores
  at once (in `lease-run`, then ExecStopPost); a whole-unit kill, or an ExecStopPost that
  fails or passes `TimeoutStopSec`, is restored by the dead-man within about 65 s of the
  unit going (whilst ExecStopPost runs, the dead-man's own stop waits for it); a reboot
  by boot recovery. One case has no automatic restore before a reboot: the lease unit
  killed whole and its dead-man timer stopped as well. Then run `bench restore --token T`
  or `bench quiet off`.
- **First gate.** After its cool-down, before `CMD` starts (or the lease is held),
  `lease-run` gates with the transient kinds deferred (`leases.FIRST_GATE_DEFER`): a
  timer due soon, swap pages, a busy process or live service, low CPU idle or a busy GPU
  do not hold the start, because `ready`, which the benchmark calls before every window,
  judges them with the real `--duration` (and can reset swap). An abort still ends the
  lease with exit 4. Drift of the quiet state, a value that cannot be read, an unknown
  nvidia-powerd state, a live service that restarted and Ollama with any model loaded are
  still waited for, up to `gate.wait_max_s` capped by the lease's deadline (less one
  gate sample, so the wait ends first), then the lease ends with 75. The result is kept
  as `first_gate` (`verdict`, `reasons`, `deferred`, `waited_s`, `at`) in `lease.json`,
  shown by `bench status` and logged; a wait stopped part-way (`bench restore`, the
  dead-man) is kept with `verdict` null and `interrupted: true`. The same gate also runs
  once before the lease's baseline, kept as `baseline_gate`, so an abort or a wait is
  found before the baseline and cool-down rather than after them. A window opened without `ready` on a machine that is busy
  or swapping is judged contaminated at `window close`.
- **Baselines.** A lease uses only baselines it measured itself (in its folder), replaces
  one past `thermal.baseline_max_age_s`, and never adopts one warmer than its first by more
  than `thermal.margin_c`: that is measured again after `thermal.warmer_retry_s`, for up
  to `thermal.warmer_max_s`, after which `ready` exits 4. A re-baseline takes minutes
  (over ten in mode `fixed`; in mode `settle` about three on a quiet machine, up to
  `thermal.settle_max_s` plus `thermal.reference_s`), so `ready` runs it as a unit under
  the lease (`lease-baseline`) and returns 75 meanwhile. A cool-down that has lasted `thermal.timeout_s` over several `ready` calls
  re-baselines, as in a session.
- **Windows.** `window open` and `window close` use the session's `Window`, sampler,
  energy reading and `judge` unchanged, in the same order (timers, live-service CPU,
  counters, sampler, energy; then energy, counters, sampler stop, live-service CPU,
  timers). The opening counters are kept in the window's `open.json`; the sampler runs in
  its own unit under the lease. Run from outside the lease (an agent's shell), the
  `window` commands are in the caller's cgroup, so their own CPU inside the window is
  recorded like the dead-man's (`deadman-cpu.json`, updated under a lock) and taken off
  the foreign CPU; run from the lease's command they are already own and nothing is
  recorded (`/proc/self/cgroup` tells which). The systemd manager's work to start and stop
  the sampler counts as foreign (milliseconds).
- **Labelled containers.** A running Docker container with the label
  `benchmark-ready.session=<S>`, S being the session of the lease that holds bench mode
  (`$BENCH_SESSION` in its command), is the lease's own: it is exempt from
  `containers.unknown = "refuse"` and never stopped as unknown by `quiet on` or reconcile,
  and its cgroup counts as own CPU, I/O and GPU in windows and in the gate, as do
  `other_bench` processes inside it. The cgroup is taken to be `docker-<id>.scope`, which
  assumes Docker's systemd cgroup driver (the default with cgroup v2). A running container
  labelled with any other session, ended or not, is another benchmark's: `quiet on` is
  refused whilst it runs, naming it and its session, whatever `containers.unknown` says
  (it is never stopped and started again); once that session has ended, clear it with
  `docker rm -f <id>`, as the message says. Inside a lease it is a new container (drift).
  Windows count a labelled container as own only whilst it runs: one that exits or is
  removed inside a window (`docker run --rm`, say) takes its cgroup with it and its CPU
  counts as foreign. Keep a labelled container running until `window close`, stop or
  remove it after, and do not use `--rm` for one that ends inside a window. A labelled
  container found only at `window close` is own if Docker says it started after the
  window opened (`State.StartedAt`, read after the closing counters); one already running
  at the open but missed by its listing has no opening reading, so its CPU stays foreign
  and the window is contaminated (`own labelled container not measured at window open`).
  The first time the gate, `window open` or `close`, `quiet check` or reconcile finds one
  of the lease's labelled containers running, the quiet state's lease part records
  `labelled_seen`. When bench
  mode belongs to the lease (its quiet state names the lease's session), every restore of
  it (the lease unit, ExecStopPost, the dead-man, `recover`, `quiet off`) first runs
  `docker rm -f` on each container `docker ps -a --filter
  label=benchmark-ready.session=<S>` lists, recording each attempt before it is made;
  then the quiet state is restored. A container already gone counts as removed. Only a
  running container that will not go leaves the restore incomplete (`quiet off --waive`
  with its first 12 id characters waives it); an exited one that will not go is recorded
  and the restore goes on. A Docker that cannot list containers also leaves the restore
  incomplete once `labelled_seen` is set (with live-restore, containers run whilst dockerd
  is down, and a busy dockerd can fail a listing; `--waive labelled-containers` waives
  it); for a lease that never ran a labelled container it is recorded and the restore
  goes on.
- **Subject: Ollama.** Every lease's first gate, with or without `--subject`, waits for
  Ollama with nothing loaded, the declared models included: restore unloads declared
  models on the ground that they are the lease's own, and a caller's `ready` swap reset
  is refused whilst a model is loaded. From then on, `ready`'s gate allows the
  declared models and waits for any other; `window open` and `window close` record what
  `/api/ps` shows (`ollama: {open, close}` in the window's result), and any undeclared
  model at either end, or an Ollama that cannot be asked, contaminates the window. In a
  window Ollama's unit is the benchmark's own: its CPU is not judged against
  `live_cpu_s_max` or `ollama_cpu_s_max` (it leaves `live_cpu_s`), and its GPU processes
  are not foreign. Names match with Ollama's default tag (`m1` is `m1:latest`). Every
  restore path unloads the declared models that are loaded, and only those, with a POST of
  `{"model": NAME, "keep_alive": 0}` to `<ollama_url>/api/generate`, recorded before each
  request; it never restarts `ollama.service`, changes its environment or unloads an
  undeclared model. After a reboot no loaded model can be the lease's, so none is
  unloaded (recorded as `after reboot: not the lease's`). An unload that fails, or an
  Ollama that cannot be reached, is recorded but does not hold bench mode: the next lease's
  first gate waits for a model still loaded. A declared model left loaded between windows
  keeps GPU memory and may keep the GPU's idle warmer than the lease's baseline, which
  slows cool-down; if `ready` cools down slowly, unload the model between arms (and load it
  again in the warm-up).
- **Files.** `<paths.state_dir>/leases/<session>/` (mode 700; with the default state
  directory, `~/.local/state/benchmark-ready/leases/<session>/`): `lease.json` (with
  `first_gate`),
  `env.json`, `heartbeat.json`, `units.jsonl`, `ready.json`, `baseline.json`,
  `baseline-state.json`, `command.log`, `deadman-cpu.json`,
  `record-prepare.json`, `record-restore.json` and `windows/<id>/` (`open.json`,
  `samples.jsonl`, `result.json`); beside them, `leases/claim.json` while a lease holds
  the machine.

### The machine-state record

Written when a lease is prepared and when it is restored, and printed by `bench record`.
JSON with `schema_version` (1), `kind`, `public` and `private` parts and a comparability
key:

- `public.gpu`: name, VBIOS, driver, CUDA, power limits (current, enforced, default,
  minimum, maximum), nvidia-powerd state, persistence mode, clock lock, clock-event
  reasons. All null when the profile has no GPU (`sensors.gpu = "none"`).
- `public.cpu`: model, microcode, governor, EPP, intel_pstate status, `no_turbo`, minimum
  and maximum frequencies (hardware and scaling).
- `public.platform`: product, BIOS, platform profile, power profile, mains power, battery
  charge limit.
- `public.kernel`: release, sha256 of the command line, transparent huge pages, swappiness.
- `public.bench_mode`: toggles with their originals, counts of stopped containers and
  masked or stopped units, `kept_projects_extra` (projects kept by `--keep-project`),
  `labelled_containers_removed` (by the restore) and `subject` (`null`, or the kind with
  the numbers of declared and unloaded models); `public.baseline`; `public.lease` (mode,
  limits, times, and `end_category`, one of a fixed set such as `command-ok`,
  `max-duration`, `idle` or `prepare-failed`); `public.harness`: this repository's commit
  and dirty state, the profile's sha256 and `caller` (`--harness`: the caller's commit and
  dirty state at lease start, else `null`).
- `private`: the kernel command line, the profile's path, container and unit names, the
  lease folder, the command, the end reason in full, the owner's approval
  (`--owner-approved`), the extra kept projects, the caller's repository path
  (`harness_dir`), the names of the labelled containers removed, the subject (kind, models,
  unit) and the models unloaded.
- `publishable` and `not_publishable_because`: whether the figures may be published.
  Not when this repository had uncommitted changes (or its revision is unknown), the rule
  sessions follow, at lease start or when the record is made; nor, with `--harness`, when
  the caller's tree was dirty at lease start, is dirty when the record is made or is at
  another commit than at lease start.

`comparability_key` is the sha256 of the canonical JSON of `[[field, value], ...]` over the
fixed list `comparability_fields` (`KEY_FIELDS` in
[benchmark_ready/record.py](benchmark_ready/record.py)): hardware, firmware, driver,
kernel, power and CPU settings. Values that move on their own (temperatures, the enforced
power limit under Dynamic Boost, clock-event reasons) and the harness are recorded but not
in the key. Two runs compare only when their keys match. The public part never names the
home directory or the user.

## Adding a workload

Deprecated with plans and sessions: a project now runs its own benchmark under `with`.
Plans, sessions and workloads keep working.

A workload owns starting its subject, the uncounted warm-up and the measurement; it never
touches machine state or gates. Two ways to add one:

- **Without Python here**: the `command` workload runs any program (`params.argv`) whose
  last line of output is JSON with a `"metrics"` object (`{"metrics": {"rtf": [0.21,
  0.22]}}`); `warmup_argv` runs uncounted first and `params.identity` (a table) is recorded
  and published as the program's identity. Use this for a script in another project.
- **As a module**: add `benchmark_ready/workloads/<name>.py` with a subclass of
  `workloads.base.Workload` that sets `kind` and is decorated with `@register`, and add one
  import line for it in `workloads/__init__.py`; no other module changes. Modules are listed
  rather than discovered, so a stray file there cannot break anything, and the restore paths
  (`quiet`, the dead-man, `recover`) never import workloads at all. The interface
  (`check_params`, `prepare`, `prehash`, `identity`, `start`, `warmup`, `measure`, `stop`,
  `pid`, and the class methods `fingerprint`, `public_identity` and `publish_blockers` for
  the summaries) is described in
  [benchmark_ready/workloads/base.py](benchmark_ready/workloads/base.py);
  [llama.py](benchmark_ready/workloads/llama.py) is the full example. Name any transient
  unit `<unit_base>-srv-<slot>` and bind it to the driver unit (both in `ctx`), so the gate
  and contamination rule count it as the session's own. Public identity is an allow-list:
  never a path or an environment.

Workloads live in this repository on purpose: results count as publishable only from a
committed harness (`git status` clean at the start), which out-of-tree code would escape.

## A session (deprecated)

Plans and sessions (`run`, `resume`, `stop`, `aggregate`, `sessions`) keep working but are
deprecated: a project now runs its own benchmark under `with`. `run` starts the driver as `systemd-run --user --unit=<prefix>-<session>.service` with
`ExecStopPost=… quiet off --token …`, so the machine is restored after any exit of the
driver, a SIGKILL of the driver included (a kill of the whole unit is left to the
dead-man, as for a lease). The driver also arms `<prefix>-<session>-deadman.timer`, which
every minute restores if the driver is gone and stops it if it misses its per-iteration
deadline. A reboot is covered by the recovery user unit. A manual `quiet on` needs
`--max DURATION` and arms the same kind of timer, which restores once the duration passes or
the owning process has gone.

For each slot of the plan (randomised complete blocks, seed recorded; `design = "abba"` for
two-arm infrastructure toggles): reconcile the quiet state, apply the configuration's root
toggles, cool down, gate, launch, warm up (uncounted), snapshot, sample, measure, snapshot,
then judge contamination: live-service CPU above the limit, any Ollama activity or loaded
model, drift of the quiet state, a timer that fired, a foreign GPU process, and over the
measured window foreign CPU-s per second of window from cgroup v2 usage (system, user and
init cgroups minus the session's own unit cgroups and the live services, so processes that
exited within the window count and kernel threads do not; the dead-man's runs, which exit
within the window with their cgroups, are taken off through the CPU time each run records
for itself in `deadman-cpu.json`; per-process ticks and `/proc/stat`
disagree on NO_HZ_FULL kernels and are not used for totals), any one foreign process above
the per-process limit (named, including one started during the window), any swap page, physical-disk traffic beyond the session's own processes' I/O
(`/proc/PID/io`; user units have no io controller), or GPU HW slowdown, SW or HW thermal
slowdown or HW power brake (NVML 0x8, 0x20, 0x40, 0x80). The SW power cap (0x4), normal at
full load on a laptop, is recorded and its share of samples published, not judged. So is
any reason listed in the profile's `contamination.throttle_recorded`, for a GPU whose
normal state under load includes it (a laptop GPU held at its software thermal target,
for example); every reason's share of samples is recorded in the window's
`throttle_fractions` and published as `<reason>_fraction`. The
session's own page-in is published as `own_read_mib`. Kernel threads are recorded but not
judged, as the workload drives them. The session's own processes are recognised by exact
unit name. A contaminated or failed iteration is kept on disk, excluded from figures and re-queued at the end of its round,
up to the retry cap.

Session purposes: `measure` (3 to 5 rounds; mean and spread), `one-off` (exactly one round,
for example a cold start after evicting the model from the page cache) and `test` (not
publishable; may set `thermal = false` to exercise the loop on a busy machine). The gate
ignores the session's own dead-man timer; interactive tools, builds and other
sessions' containers are not exempt, so a shared machine will often make the gate wait.

Results go to `<results_dir>/<session>/`: `plan.toml`, `journal.jsonl` (append-only, fsync per
record; resume replays it), `iterations/slotNNN-NNNN/` (never reused; `result.json`,
`samples.jsonl`; for `llama-server` also `server.cmd` and `server.log`, the server's journal
saved after it stops, more detailed with `params.log_verbosity`), `frozen-<config>.json`, `driver.log` and `aggregates/<time>/`.
`public.*` is built from an allow-list (counts instead of container names, no paths, model
identity from the Hugging Face cache layout) and checked for the home directory. A model's
sha256 comes from its snapshot entry's own link, read one step, to `models--*/blobs/<sha256>`
(the blob may itself link into a shared store under another name, so the fully resolved
path is not used); any other file is hashed. `sha256_method` says which: `hf-cache-link`
(the name the Hugging Face cache gave the blob, not checked against the bytes) or `hashed`;
both are accepted as identity, and the public summary carries the method. Hashing
(models and the server binary) happens once per session at start or resume, before the first
cool-down, and is kept in `file-sha256.json` by path, size and mtime, so a resume hashes
only what changed; inside a slot nothing is hashed, and a file changed since then has an
unknown sha256 (which blocks publishing). It is marked
publishable only for a complete `measure` or `one-off` session whose every planned repeat is
clean, run from a committed harness, and, for `llama-server`, whose identity is complete and
the same in every launch (each model file's sha256 with its method, the server binary's
sha256 and, for a CUDA build, every CUDA library resolved); otherwise it lists why not. The
public summary also gives each configuration's `prompt_n` and `foreign_cpu_rate` (CPU-s
per second of the measured window, as judged) per launch, the request seed with the
sampling settings, and the GPU's `enforced_power_limit` (`power.limit` is N/A on some
laptops). The public identity carries the binary's sha256, the CUDA libraries' resolved file names (for
example `libcudart.so.12.4.127`) and the `GGML_*` and CUDA build options, never a path or
the server's environment.

### Before a published sweep (owner steps)

Pause other agent sessions and interactive work on the machine. Their CPU counts as foreign
(limit `foreign_cpu_rate_max`, 0.05 CPU-s per second of window), so a busy session next door
makes iterations re-queue or the gate wait.

Clear swap. The gate and the contamination rule allow no swap traffic
(`max_swap_pages = 0`), and pages swapped out earlier are swapped back in on touch. Once the
root helper is installed this is automatic: `swap_reset = true` in the plan's `[session]`
empties swap after bench mode is on (most memory free) and before the baseline, and records
swap in use before and after in the manifest. It fails closed: without the helper, without
password-less sudo, whilst the live Ollama (if the profile names its URL or unit) has a
model loaded or cannot be asked, or if the reset fails or is refused, the session ends
before measuring.
`bench swap-reset` does the same by hand. Without the helper, the owner step is
`sudo swapoff -a && sudo swapon -a`.

Swap grows back whilst a session runs (about 1 GiB in 2.5 h at the default swappiness of
60). Two plan options keep it out of later rounds, both through the root helper and both
failing closed: `swap_reset_round_mib = N` empties swap again before each new round once
more than N MiB are in use (same checks as above, Ollama included; a `swap-check` or
`swap-reset` record per round goes in the journal), and `swappiness = N` (0 to 100) lowers
`vm.swappiness` for the session. Swappiness is recorded with its original value before the
helper runs, like the other root toggles, so every restore path (`quiet off`, the driver's
ExecStopPost, the dead-man and boot recovery) puts it back, and `quiet status` lists it.

Swap also moves within a round: a large model's load pushes other processes' pages out,
and they trickle back in (a few to a hundred pages per window) during later slots, retries
included, until a slot reaches the retry cap. A reset pulls the pages back into RAM, so the
next launch can push them out again. `swap_reset_slot_mib = N` therefore checks swap before
every slot and empties it once more than N MiB are in use. The check and reset run before
the slot's cool-down, gate and any re-baseline, so the reset's I/O stays outside every
measured and idle-reference window. Each check is journalled (`swap-check` or `swap-reset`,
with the slot, round, floor and a trigger label saying why the slot was most at risk:
`first-slot`, `retry`, `swap-moved`, `after-first-launch` or `every-slot`) and kept as
`swap_check` in the slot's `result.json`, which also records the swap pages moved from just
before the launch (`window.swap_pages_since_launch`, not judged). The aggregate counts
checks, resets and failed resets. The plan fails closed without the root helper, before bench
mode. A reset refused before swap is touched (the helper's memory check, or Ollama holding a
model) is recorded and the session carries on, the contamination rule judging the slot as
usual. Any other failure (sudo refusing, swapoff or swapon failing) or swap left off after a
reset ends the session through the normal restore path; the resets at the start and between
rounds also end it if swap is left off.

## GPU power and nvidia-powerd

On laptops that support Dynamic Boost, NVIDIA's `nvidia-powerd` daemon balances power
between CPU and GPU, and can let the GPU draw above its default power limit, up to its
maximum, when the system's power and thermal budget allows (NVIDIA's Linux driver README,
"Dynamic Boost on Linux"). With it running, a GPU-bound figure also depends on CPU load and
temperatures; without it, the GPU stays at its default limit. Figures from the two states
do not compare.

Every probe snapshot records the daemon's state (`nvidia_powerd`: `active_state` and
`load_state`, `not-found` when it is not installed); `identity` and each session's
manifest record `gpu_power`, the power limits (`power_limit`, which is N/A on some laptops,
`enforced_power_limit`, the cap that applied, and the default, minimum and maximum) with
the daemon's state; the public summary carries `gpu_power` too. The profile key
`gate.nvidia_powerd` sets the expected state:

| Value | Gate |
|---|---|
| `any` (default) | Not checked; recorded only |
| `active` | Abort (exit 2) unless the unit is active |
| `inactive` | Abort (exit 2) if the unit is active; not installed counts as inactive |

Only exactly `active` or `inactive` counts; whilst the state cannot be read or is anything
else (failed, starting, stopping), a checking gate waits. Choose the value that matches the runs you want to compare with, and keep it.

## Root toggles

GPU clock lock, CPU turbo-off, the swap reset, swappiness and reading CPU energy need root.
[root/bench-root-helper](root/bench-root-helper) accepts seven verbs and validates their
arguments (`swappiness N` takes one whole number from 0 to 200, no leading zero); [root/sudoers.example](root/sudoers.example) allows exactly those. Without the
helper, a plan that asks for a toggle, a swap reset or required CPU energy fails closed.
`swap-reset` takes no arguments, refuses unless `MemAvailable` is at least the swap in use plus the largest of
4 GiB, 10% of `MemTotal` and 25% of the swap in use, runs `timeout 600 swapoff -a` and then
always `swapon -a`, exits non-zero if either failed, and prints one line. Meanwhile it
ignores HUP, INT, TERM, QUIT, TSTP, TTIN and TTOU (a signal passed on by sudo cannot end
or stop it between the two; SIGSTOP cannot be ignored; `timeout` resets the terminating
signals for `swapoff`, so its limit still holds) and an exit trap runs `swapon -a`, so swap
is never left off. The tests source the helper with fake
`timeout`, `swapoff`, `swapon` and `/proc/meminfo`; they never run it as root.

`cpu-energy` is rate-limited because fine-grained RAPL readings are a side-channel (power
analysis can leak what other processes compute, such as key material; this is why the
kernel makes `energy_uj` root-only by default). The helper takes an exclusive `flock` on
`/run/bench-root-helper.energy.lock` (created 0600 by root), which also records the time of
the previous read; a read less than a second after it waits until a second has passed. It
prints energy rounded down to whole millijoules. The harness reads it twice per measured
window, so neither limit affects the figures. The tests override the lock path, `date` and
`sleep`.

### Installing the root helper

sudo must only ever run a root-owned copy, never a file in a user-writable directory.
Review [root/bench-root-helper](root/bench-root-helper) first, then from this repository:

```
sudo install -o root -g root -m 0755 root/bench-root-helper /usr/local/sbin/bench-root-helper
sed "s/^USER /$USER /" root/sudoers.example > /tmp/bench-root-helper.sudoers
sudo install -o root -g root -m 0440 /tmp/bench-root-helper.sudoers /etc/sudoers.d/zz-bench-root-helper
rm /tmp/bench-root-helper.sudoers
sudo visudo -cf /etc/sudoers.d/zz-bench-root-helper
sudo -k
sudo -n /usr/local/sbin/bench-root-helper status
```

sudo reads `/etc/sudoers.d/` in name order and the last matching rule wins, so the
rule's file must sort after any file that gives the same user a rule needing a password
(such as `/etc/sudoers.d/<user>` with `ALL=(ALL) ALL`); hence `zz-`. `sudo -k` drops the
cached password first, which would otherwise hide a rule that is overridden.

Then set `helper = "/usr/local/sbin/bench-root-helper"` under `[root]` in the host profile.
After changing the helper in the repository, install it again with the first command.
Undo: `sudo rm /etc/sudoers.d/zz-bench-root-helper /usr/local/sbin/bench-root-helper` and
clear `[root] helper`.

### Replacing a helper installed under another name

A profile whose `[root] helper` names a helper installed elsewhere keeps working. To move
to the names above:

1. Check that nothing holds bench mode: `bin/bench quiet status` must report it off. A
   session records root toggles and restores them through the profile's helper, so do not
   switch helpers whilst one is active.
2. Install the helper and rule under the new names (the commands in the previous section)
   and check that `sudo -n /usr/local/sbin/bench-root-helper status` works.
3. In the host profile, change `[root] helper` to `/usr/local/sbin/bench-root-helper`.
4. Remove the old helper and its sudoers rule, and its `cpu-energy` lock file under
   `/run` if it made one (it would otherwise go at the next reboot). The new helper uses
   `/run/bench-root-helper.energy.lock`.

## Tests

```
uv run --no-project --with pytest python -I -m pytest tests
```

The tests run against a fake machine (`tests/fakes.py`: docker, systemctl, nvidia-smi,
hwmon, logind, wpctl, timers, Ollama and a virtual clock) and never touch the real one.
