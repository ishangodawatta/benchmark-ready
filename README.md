# benchmark-ready

Puts a machine into a quiet, known state for local-model benchmarks, measures under gates,
and restores the machine exactly, whatever happens to the run. Standard-library Python
(3.11+), no dependencies. Everything machine-specific lives in a host profile outside the
repository; [hosts/example.toml](hosts/example.toml) shows every key with invented names,
and [benchmark_ready/profile.py](benchmark_ready/profile.py) holds the defaults.

## Who it is for

Any project that benchmarks on the machine: assistant and agent evaluations,
`llama-server` sweeps, voice and media benches, and work not yet planned. Nothing in the
code or the defaults belongs to one project. A project's own services, containers and
locks appear only as entries in the machine's host profile (for example as `[live]`
services that must stay idle, or `[containers]` projects to stop).

## Interface (the contract)

Other projects and scripts depend on what this section lists. It changes only compatibly:
nothing listed is removed or renamed, new options and profile keys are optional with a
default that keeps the old behaviour, and JSON output only gains keys.
[tests/test_interface.py](tests/test_interface.py) fails if any of it breaks.

### Entry point

```
~/src/benchmark-ready/bin/bench <command> [options]
```

`bin/bench` reads the host profile from `$BENCH_PROFILE`, else
`~/.config/benchmark-ready/<short hostname>.toml`, and runs `bench.py --profile PROFILE`
with `/usr/bin/python3 -I`; without a profile it exits 2. (`bench.py` alone takes
`--profile`, else `$BENCH_HOST_PROFILE`.) Call `bin/bench` rather than
importing the `benchmark_ready` package, whose modules are not an interface. A project may
keep a thin wrapper that calls it (for example to pin `BENCH_PROFILE`). `bench.py` stays at
the top of the repository: a running session's ExecStopPost, its dead-man timer and a
manual bench mode's timer call it by path, through the hidden subcommands `drive`,
`deadman` and `deadman-manual`, whose arguments are part of the contract too.

### Commands and exit codes

Every command exits 2 when the profile cannot be read or has an unknown key (argparse also
exits 2 on a usage error) and 3 when it is refused: bench mode held by another live
session, the root helper missing, or a public summary that would leak a path.

| Command | What it does | Exit |
|---|---|---|
| `probe` | Read-only snapshot: sensors, GPU, memory, containers, platform, nvidia-powerd | 0 |
| `identity` | Read-only software, platform, GPU and GPU power identity (`gpu_power`) | 0 |
| `quiet on --max DURATION [--owner-pid PID] [--reason R]` | Bench mode by hand. Prints the lease token that `off` needs; a dead-man timer restores after `--max` (1 s to 24 h, as `90m`, `2h`, `1h30m`) or once the owner has gone. The owner is the calling shell unless `--owner-pid` names a longer-lived process | 0; 2 without `--max`; 3 refused |
| `quiet off [--token T] [--force] [--waive NAME...] [--reason R]` | Restore. Needs the token, a provably dead owner or `--force` (never on another live session) | 0 restored; 1 incomplete; 3 refused |
| `quiet status`, `quiet reconcile [--token T]` | State and deviations; bring drifted items back | 0 |
| `quiet check` | Deviations from the recorded quiet state | 0 none; 1 some |
| `baseline [--seconds N]` | Idle baseline (at least 600 s; see thermal below) | 0 valid; 1 invalid; 2 bench mode off |
| `cooldown` | Wait until cool against the baseline; fails closed on missing sensors | 0 cool; 1 not; 2 no usable baseline |
| `gate [--token T] [--session S] [--duration S] [--vram-ref MIB] [--wait S]` | Quiet-state check | 0 pass; 75 wait; 2 abort |
| `run PLAN [--follow]`, `resume SESSION [--follow]` | Start or resume a session under systemd (below); prints the session, folder and unit | 0 started; 1 not started (bench mode on, no such session, bad plan); with `--follow`, 130 when stopped by Ctrl-C or a closed terminal |
| `stop SESSION` | Stop a running session; restore follows | 0; 1 |
| `aggregate SESSION` | Private and sanitised public summaries; prints their folder | 0; 3 leak found |
| `sessions` | List sessions in the results folder | 0 |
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

## Rules for every user

Whoever benchmarks on the machine, person, agent or script, follows these every time:

1. **Check bench mode and the GPU lock before using the GPU.** `bin/bench quiet status`
   must say `"bench_mode": "off"` unless you hold the lease yourself. The GPU lock is the
   file in the profile's `paths.gpu_lock`; a session holds it with `flock` for its whole
   run. `flock -n LOCK true` fails whilst someone holds it. A benchmark outside
   `bin/bench run` holds the same lock for its whole run (`flock LOCK command`).
2. **Wait for any Docker build to finish** (`docker build`, `docker compose build`, buildx
   or a build inside a container). Builds load CPU, memory and disk for long stretches and
   would make the gate wait or iterations re-queue.
3. **Run `bin/bench gate`** (exit 0 pass, 75 wait, 2 abort) before measuring, or let
   `bin/bench run` do it before every slot. Measure only on a pass.
4. **Never stop another session's benchmark.** Another session's processes, units and
   lease are never killed or released; wait for them instead. Never use `quiet off --force`
   on another session's lease (a provably dead owner needs no `--force`).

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

## Components

Modules of the `benchmark_ready` package, by what they own:

| Module | Owns |
|---|---|
| `cli` | The commands above |
| `profile`, `plan` | Host profile schema and defaults; plan schema, checks and slot order |
| `quiet` | Bench mode: the state file, lease, user units, toggle records, reconcile, restore, status |
| `containers`, `display`, `roothelper` | The items bench mode changes: Docker containers; panel and sound; the root helper (toggles, swap reset, CPU energy) |
| `lease` | Ownership of bench mode and the GPU benchmark lock |
| `probe` | Every read of machine state (sensors, GPU, CPU, memory, processes, containers, units, timers, power, nvidia-powerd) |
| `identity`, `modelfiles` | What code ran (software, live services, GPU power); model and binary file identity |
| `cgroups` | Whose processes are whose: the session's own units, live services, kernel threads, foreign |
| `gate`, `thermal` | Is the machine quiet and in the expected state; is it cool |
| `supervise` | Launch under systemd, the dead-man timers, boot recovery |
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
  nothing loaded (when the profile names one), mains power, the expected power profile and,
  when `gate.nvidia_powerd` is not `any`, nvidia-powerd in the expected state (see "GPU
  power").
- **thermal**: the only definition of "cool". Rolling median of the CPU package, GPU within
  margin and not still falling fast, fans within margin, K consecutive passes and a minimum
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
- **sampler**: 1 Hz series per iteration, including throttle reasons, system CPU idle and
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

## Adding a workload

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

## A session

`run` starts the driver as `systemd-run --user --unit=<prefix>-<session>.service` with
`ExecStopPost=… quiet off --token …`, so the machine is restored after any exit of the
driver, SIGKILL included. The driver also arms `<prefix>-<session>-deadman.timer`, which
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
full load on a laptop, is recorded and its share of samples published, not judged; the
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
sudo install -o root -g root -m 0440 /tmp/bench-root-helper.sudoers /etc/sudoers.d/bench-root-helper
rm /tmp/bench-root-helper.sudoers
sudo visudo -cf /etc/sudoers.d/bench-root-helper
sudo -n /usr/local/sbin/bench-root-helper status
```

Then set `helper = "/usr/local/sbin/bench-root-helper"` under `[root]` in the host profile.
After changing the helper in the repository, install it again with the first command.
Undo: `sudo rm /etc/sudoers.d/bench-root-helper /usr/local/sbin/bench-root-helper` and
clear `[root] helper`.

### Moving from the older helper names

These tools began inside another repository, which installed the helper as
`/usr/local/sbin/lipa-bench-root` with the rule `/etc/sudoers.d/lipa-bench-root`. A profile
that names that helper keeps working unchanged. To move to the names above:

1. Check that nothing holds bench mode: `bin/bench quiet status` must report it off. A
   session records root toggles and restores them through the profile's helper, so do not
   switch helpers whilst one is active.
2. Install the helper and rule under the new names (the commands in the previous section)
   and check that `sudo -n /usr/local/sbin/bench-root-helper status` works.
3. In the host profile, change `[root] helper` to `/usr/local/sbin/bench-root-helper`.
4. Remove the old names:
   ```
   sudo rm /etc/sudoers.d/lipa-bench-root /usr/local/sbin/lipa-bench-root
   sudo rm -f /run/lipa-bench-root.energy.lock
   ```
   The old `cpu-energy` lock file would otherwise vanish at the next reboot; the new helper
   uses `/run/bench-root-helper.energy.lock`.

## Tests

```
uv run --no-project --with pytest python -I -m pytest tests
```

The tests run against a fake machine (`tests/fakes.py`: docker, systemctl, nvidia-smi,
hwmon, logind, wpctl, timers, Ollama and a virtual clock) and never touch the real one.
