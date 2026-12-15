# Benchmark host tools

Puts a machine into a quiet, known state for local-model benchmarks, measures under gates,
and restores the machine exactly, whatever happens to the run. Standard-library Python
(3.11+), no dependencies. Everything machine-specific lives in a host profile outside the
repository; [examples/host-profile.example.toml](examples/host-profile.example.toml) shows
every key with invented names.

```
python3 -I eval/host/bench.py --profile PROFILE <command>
```

| Command | What it does |
|---|---|
| `probe`, `identity` | Read-only snapshot of sensors, GPU, memory, containers; software and platform identity |
| `quiet on --max 2h`, `quiet off/status/check/reconcile` | Bench mode by hand. `on` needs `--max` and prints the lease token that `off` needs; a dead-man timer restores after `--max` or once the owning shell has gone |
| `baseline [--seconds N]` | Idle baseline, at least 600 s, accepted only when the last third is flat |
| `cooldown` | Wait until cool against the baseline; fails closed on missing sensors |
| `gate [--duration S] [--wait S]` | Quiet-state check: exit 0 pass, 75 wait, 2 abort |
| `run PLAN [--follow]`, `resume SESSION`, `stop SESSION` | A session under systemd (below) |
| `aggregate SESSION` | Private and sanitised public summaries |
| `recover` | Boot-time recovery (see [systemd/](systemd/)) |

## Components

- **quiet** (`benchhost/quiet.py`): machine state only. Takes the lease, records each item
  before changing it (containers by id with compose project, service, dependencies and
  health; runtime-masked user units; panel brightness and volume; root toggles), stops CI
  runners only when idle (re-checked immediately before each stop), and restores per item,
  best effort, in dependency order, waiting for each container's recorded health. The state
  is cleared only when every item is back or waived (`off --waive NAME`).
  A runtime mask has no effect on a unit whose file is in the user's config directory
  (that directory outranks `/run`); such a unit is stopped instead, recorded as
  `stopped_only`, and kept stopped by reconcile and the gate.
- **lease** (`benchhost/lease.py`): an owner record (session token plus the driver's unit or
  a pid with its start time) in the state file. `off` needs the token, a provably dead owner
  (including a different boot) or `--force`. A flock serialises every state change, and the
  driver holds the shared GPU benchmark lock for the whole session.
- **probe** (`benchhost/probe.py`): every read; a value that cannot be read is null, never
  zero and never a crash. Temperatures come from hwmon, processes from `/proc`.
- **gate** (`benchhost/gate.py`): lease and recorded state still in force, permanently masked
  units still masked, no timer due within the iteration, live services idle (cgroup CPU),
  no busy or forbidden process (exact `comm`; the session's own processes recognised by
  cgroup), no swapping, no foreign GPU process, free VRAM within tolerance of the session
  reference, Ollama with nothing loaded, mains power and the expected power profile.
- **thermal** (`benchhost/thermal.py`): the only definition of "cool". Rolling median of the
  CPU package, GPU within margin and not still falling fast, fans within margin, K
  consecutive passes and a minimum gap. A missing value is never cool; a timeout re-baselines
  and re-queues the iteration.
- **sampler** (`benchhost/sampler.py`): 1 Hz series per iteration, including throttle reasons
  and the CPU seconds of every live-service cgroup.
- **workloads** (`benchhost/workloads.py`): `dry-sleep`, `dry-cpu`, `command` (any external
  measurement printing JSON) and `llama-server` (frozen offload flags, transient unit bound to
  the driver, uncounted warm-up, reload figure with page-cache residency, optional cold start).
- **driver** (`benchhost/driver.py`): plan, order, journal, retries, contamination rule and
  manifest. **aggregate** (`benchhost/aggregate.py`): per-launch medians, then mean, SD,
  min-max and every value across launches; exclusions counted by reason.

## A session

`run` starts the driver as `systemd-run --user --unit=<prefix>-<session>.service` with
`ExecStopPost=… quiet off --token …`, so the machine is restored after any exit of the
driver, SIGKILL included. The driver also arms `<prefix>-<session>-deadman.timer`, which
every minute restores if the driver is gone and stops it if it misses its per-iteration
deadline. A reboot is covered by the recovery user unit.

For each slot of the plan (randomised complete blocks, seed recorded; `design = "abba"` for
two-arm infrastructure toggles): reconcile the quiet state, apply the configuration's root
toggles, cool down, gate, launch, warm up (uncounted), snapshot, sample, measure, snapshot,
then judge contamination: live-service CPU above the limit, any Ollama activity or loaded
model, drift of the quiet state, a timer that fired, a foreign GPU process. A contaminated or
failed iteration is kept on disk, excluded from figures and re-queued at the end of its round,
up to the retry cap.

Session purposes: `measure` (3 to 5 rounds; mean and spread), `one-off` (exactly one round,
for example a cold start after evicting the model from the page cache) and `test` (not
publishable; may set `thermal = false` to exercise the loop on a busy machine). The gate
ignores the session's own dead-man timer; interactive tools, builds and other
sessions' containers are not exempt, so a shared machine will often make the gate wait.

Results go to `<results_dir>/<session>/`: `plan.toml`, `journal.jsonl` (append-only, fsync per
record; resume replays it), `iterations/slotNNN-NNNN/` (never reused; `result.json`,
`samples.jsonl`), `frozen-<config>.json`, `driver.log` and `aggregates/<time>/`.
`public.*` is built from an allow-list (counts instead of container names, no paths, model
identity from the Hugging Face cache layout) and checked for the home directory.

## Root toggles

GPU clock lock and CPU turbo-off need root. [root/bench-root-helper](root/bench-root-helper)
accepts four verbs and validates its arguments; [root/sudoers.example](root/sudoers.example)
allows exactly those. Without the helper, a plan that asks for a toggle fails closed.

## Tests

```
uv run --no-project --with pytest python -m pytest eval/host/tests
```

The tests run against a fake machine (`tests/fakes.py`: docker, systemctl, nvidia-smi,
hwmon, logind, wpctl, timers, Ollama and a virtual clock) and never touch the real one.
