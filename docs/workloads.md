# Setting up for your workload

benchmark-ready does not know what you measure. It prepares a quiet, known machine, tells
your script when it may measure, judges each measurement window and restores the machine
afterwards. This guide says, for common kinds of benchmark, which host profile settings
matter, which `bench with` options to use, how to start your processes so they count as
the benchmark's own, and what most often spoils a window. The [README](../README.md) is
the reference; this guide links to it rather than repeating it.

Throughout, `$BENCH` is the full path to `bin/bench` in your clone, for example:

```sh
BENCH=/path/to/benchmark-ready/bin/bench
```

## First steps on a new machine

1. Write the host profile: copy [hosts/example.toml](../hosts/example.toml) to
   `~/.config/benchmark-ready/<short hostname>.toml` (`hostname -s`) and describe the
   machine (README, [Setup](../README.md#setup)). Unknown keys are an error. List every
   compose project that may be running under `containers.stop_projects`, `ci_projects`,
   `keep_projects` or `live.projects`: with the default `containers.unknown = "refuse"`
   any other running container stops a lease from starting.
2. Check it with the read-only commands: `"$BENCH" probe`, `"$BENCH" identity` and
   `"$BENCH" quiet status`. In the `probe` output, `cpu_package_c` and
   `gpu.temperature_gpu` must be numbers: a temperature that cannot be read is null, and
   a lease then ends with exit 4 (no valid baseline, or the gate aborts). Check that
   `platform.ac_online` and `platform.power_profile` match `gate.require_ac` and
   `gate.power_profile`.
3. Optional: install the root helper (README,
   [Installing the root helper](../README.md#installing-the-root-helper)). It is needed
   for `--toggle`, `ready --swap-reset-above` and CPU package energy; without it those
   fail closed and CPU energy is null.
4. Optional: install the boot recovery unit ([systemd/](../systemd/)), which restores the
   machine if it reboots during a lease.

## What are you measuring?

| You measure | Entry |
|---|---|
| A program's run time or its printed figures | [A single command](#a-single-command) |
| A server you start and send requests to (`llama-server`, any HTTP service) | [A server you start](#a-server-you-start) |
| A model served by an Ollama that runs on the machine anyway | [A model in the live Ollama](#a-model-in-the-live-ollama) |
| Work inside Docker containers | [Work in Docker containers](#work-in-docker-containers) |
| CPU-bound work, no GPU | [A CPU-only benchmark](#a-cpu-only-benchmark) |
| Accuracy only, or GPU work with no timing claims | [GPU work outside a lease](#gpu-work-outside-a-lease) |

## What every benchmark does

### The lease

`bench with` starts a lease as its own systemd unit and runs your command inside it. It
returns within about a minute with the lease's `token`, `session`, `unit`, `phase` and
`lease_dir`; add `--follow` to wait until the lease ends. Your command runs in the
directory `with` was called from and gets `BENCH_TOKEN`, `BENCH_SESSION` and
`BENCH_LEASE_DIR`. Its output goes to `command.log` in the lease folder and to the unit's
journal; `"$BENCH" status` shows the lease's phase (README,
[Leases: the main commands](../README.md#leases-the-main-commands)).

Before your command starts, the lease turns bench mode on, applies the toggles, measures
its own idle baseline, cools down and runs a first gate. Budget `--max` for that:

- `thermal.baseline_mode = "fixed"` (the default) measures for `thermal.baseline_min_s`,
  at least 600 s, so preparation takes over ten minutes.
- `thermal.baseline_mode = "settle"` (opt in, in the host profile) waits until the
  temperatures are flat, then takes a 60 s reference: about three to four minutes on a
  quiet machine, at most `thermal.settle_max_s` plus `thermal.reference_s`.

A lease's baseline is also measured again when it reaches `thermal.baseline_max_age_s`
(4 h by default) and after a cool-down that has lasted `thermal.timeout_s` over several
`ready` calls, so `ready` may return 75 for that long again during a run. `--max` above
2 hours needs the owner's approval, passed as `--owner-approved "<who and when>"` (exit 3
without it).

### `ready` before every window

The first gate does not wait for a quiet machine: transient conditions (a timer due soon,
swap activity, a busy process or live service, low CPU idle, a busy or foreign GPU
process) are left to `ready` (README, [A lease](../README.md#a-lease), "First gate").
Your script must therefore call `ready` before each window, the first one included.
`ready` exits 0 when the machine is ready, 75 when it is not yet (call it again), 4 when a
person is needed and 5 when the lease is lost. A window opened without `ready` on a busy
or swapping machine is judged contaminated.

### The measurement loop

Every script in this guide uses this loop; only the functions at the top change. Save it
as `bench-loop.sh` in your project's repository and run it as
`"$BENCH" with --max 2h --harness . -- ./bench-loop.sh`.

```sh
#!/bin/sh
set -eu
# The lease's command gets only a few environment variables: set these here.
BENCH=/path/to/benchmark-ready/bin/bench
OUT=/path/to/results/run-1   # outside the harness repository (see Publishing)
REPEATS=5
DURATION=120                 # the longest one measurement takes, in seconds

setup() { :; }                               # start servers or containers
warmup() { :; }                              # uncounted, after ready, before the window
measure_once() { ./measure-once > "$1"; }    # one measurement, written to $1
after_window() { :; }                        # after window close, before the next ready

mkdir -p "$OUT"
setup
i=0
while [ "$i" -lt "$REPEATS" ]; do
  rc=0
  "$BENCH" ready --token "$BENCH_TOKEN" --duration "$DURATION" > "$OUT/ready.json" || rc=$?
  case $rc in
    0) ;;
    75) continue ;;          # not yet: baseline, cool-down or gate
    *) exit "$rc" ;;         # 4 needs a person, 5 lease lost
  esac
  warmup
  out=$("$BENCH" window open --token "$BENCH_TOKEN" --duration "$DURATION") || continue
  w=$(printf '%s' "$out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["window"])')
  measure_once "$OUT/result-$i.json"
  if "$BENCH" window close --token "$BENCH_TOKEN" --window "$w" > "$OUT/window-$i.json"; then
    i=$((i + 1))             # clean: keep it
  fi                         # contaminated (exit 1): measure again
  after_window
done
"$BENCH" record --token "$BENCH_TOKEN" --public --out "$OUT/record-public.json"
```

`window open` exits 75 when an instant check fails (drift, a timer due within
`--duration`); the loop then calls `ready` again. `window close` exits 0 for a clean
window and 1 for a contaminated one, with `reasons`. A contaminated measurement is kept
on disk but must not be counted; cap the retries if your measurement is long.
`record --out` refuses an existing file (exit 2), so use a new `OUT` for each run.

### The benchmark's own processes

The gate and the contamination rule judge every process that is not the benchmark's own.
Own means (README, [A lease](../README.md#a-lease), "Own processes"):

- the lease's command and everything it starts, in the lease's unit;
- processes started with `"$BENCH" exec`, each in its own unit under the lease;
- Docker containers labelled `benchmark-ready.session=$BENCH_SESSION`, whilst they run;
- with `--subject ollama`, the live Ollama's unit inside a window.

Anything else, an agent's own shell included, is foreign. Start processes from the lease's
command or with `exec`, not from another terminal. Keep them in the command's process
group: when the command ends, the lease stops its process group before restoring the
machine. A process that leaves the group (`setsid`, a program that daemonises itself) is
still counted as own, but it is not stopped with the command and keeps running until the
lease's unit stops, after the machine has been restored. `exec` units are stopped before
the restore.

The lease's units get only `PATH`, `HOME`, `LANG`, `TZ`, `XDG_RUNTIME_DIR` and
`DBUS_SESSION_BUS_ADDRESS` from the caller, plus the names listed in the profile's
`lease.pass_env` (README, "Environment"). Set anything else in the script, or put it on
the command line with `env NAME=value`. If you choose the profile with `BENCH_PROFILE`
rather than the default path, list `BENCH_PROFILE` in `lease.pass_env`, or the script's
own `bench` calls will look for the default profile.

### Publishing

Figures count only from clean windows (`"clean": true` in `window-N.json`) of a run whose
record says `"publishable": true`. The record (`bench record`, README,
[The machine-state record](../README.md#the-machine-state-record)) is not publishable when
this repository has uncommitted changes, or, with `--harness DIR`, when your repository
was dirty at lease start, is dirty when the record is made, or is at another commit. So:

- commit your script and its inputs, and pass `--harness` with your repository;
- write results outside that repository, or to a path its `.gitignore` covers (the check
  uses `git status`, which lists untracked files but not ignored ones);
- call `record` at the end, after the results are written.

Two runs compare only when their records' `comparability_key` match.

## A single command

A program you run once per measurement and whose run time or printed figures you keep: a
compiler, a test suite, a transcription of a fixed file.

- **Profile.** The defaults are a reasonable start. `contamination.disk_mib_max` (64 MiB)
  limits physical-disk traffic beyond the benchmark's own processes, but only own
  processes still running at `window close` are subtracted (from `/proc/PID/io`): the disk
  I/O of a program that exits inside the window counts against the limit. Let the
  warm-up read the inputs into the page cache, and keep outputs small or write them to a
  tmpfs.
- **Options.** `--max`, `--harness`. Add `--toggle` settings if your comparison needs them.
- **Own processes.** The program runs as a child of the script, in the lease's unit.
- **Likely contamination.** Foreign CPU (`contamination.foreign_cpu_rate_max`, 0.05 CPU-s
  per second of window) from other terminals, agents or builds; disk I/O (above); swap
  activity; a timer that fires during the window (give `--duration` the real length).
- **Script.** In the loop above:

```sh
DURATION=300
warmup() { ./my-program --input sample.dat > /dev/null; }
measure_once() {
  ./my-program --input sample.dat --report-json > "$1"
}
```

Let the program report its own figures, or write timestamps before and after it inside
`measure_once`; the window's own `measure_s` covers the whole window, not only your
program.

## A server you start

A server that you start and measure through requests: `llama-server` or any HTTP service.

- **Profile.** List the server's process name in `other_bench.comm` (for example
  `llama-server`): a copy running outside the lease then shows as drift and blocks the
  window. Set `gate.nvidia_powerd` to the state your comparisons assume (README,
  [GPU power and nvidia-powerd](../README.md#gpu-power-and-nvidia-powerd)). Variables the
  server needs from the caller (API keys) go in `lease.pass_env`.
- **Options.** `--max`, `--harness`; `--toggle gpu_clock_lock=MIN,MAX` for repeatable GPU
  clocks (root helper). If the server's model load pushes other pages to swap, use
  `ready --swap-reset-above MIB` so swap is emptied before the next window.
- **Own processes.** Start the server with `"$BENCH" exec --token "$BENCH_TOKEN" --name
  NAME -- CMD...`. It runs as the unit `<prefix>-<session>-exec-NAME.service`, bound to
  the lease and stopped before the restore; `exec` exits 3 if that unit already runs.
  `exec` does not check that the port is free, so check it, and wait until the server
  answers before measuring. Run the request client from the script, so its CPU is own too.
- **Likely contamination.** GPU throttle reasons (HW slowdown, thermal slowdown, HW power
  brake; the SW power cap is only recorded), a foreign GPU process, swap pages brought
  back after the model load, and the server's first requests if the warm-up is skipped.
- **Script.** In the loop above:

```sh
DURATION=180
setup() {
  "$BENCH" exec --token "$BENCH_TOKEN" --name server -- \
    env LD_LIBRARY_PATH=/path/to/build/lib \
    /path/to/build/bin/llama-server -m /path/to/model.gguf --port 8080 -c 4096 -ngl 99
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; done
}
warmup() { ./client --url http://127.0.0.1:8080 --requests 2 > /dev/null; }
measure_once() { ./client --url http://127.0.0.1:8080 --requests 20 > "$1"; }
```

The deprecated `llama-server` workload (README, "workloads") records more of the server's
identity (binary and library hashes, build options); under a lease, record what you need
in your own results.

## A model in the live Ollama

A model served by an Ollama that is a live service on the machine, measured where it
runs rather than in a server you start.

- **Profile.** `live.ollama_unit` and `live.ollama_url` must both be set; `--subject
  ollama` exits 2 without them.
- **Options.** `--subject ollama --ollama-model NAME` (repeatable; names match with
  Ollama's default tag, so `m1` is `m1:latest`). See README, [A lease](../README.md#a-lease),
  "Subject: Ollama".
- **Own processes.** In a window, Ollama's unit is the benchmark's own: its CPU and GPU
  are not judged. That means requests from anything else to the same Ollama during a
  window are counted as yours; make sure nothing else uses it during the lease.
- **Before and after.** The first gate waits until Ollama has nothing loaded, the declared
  models included, so unload models before starting. Every restore unloads the declared
  models that are loaded, and only those.
- **Likely contamination.** An undeclared model loaded at either end of a window, or an
  Ollama that cannot be asked. A declared model left loaded between windows keeps the
  GPU's idle warmer than the baseline and slows cool-down: unload it after each window
  and load it again in the warm-up. A swap reset is refused whilst a model is loaded, so
  with `--swap-reset-above`, unload before `ready`.
- **Script.** In the loop above, run as
  `"$BENCH" with --max 2h --harness . --subject ollama --ollama-model m1 -- ./bench-loop.sh`:

```sh
URL=http://127.0.0.1:11434
warmup() {
  curl -sf "$URL/api/generate" -d '{"model": "m1", "prompt": "hello", "stream": false}' \
    > /dev/null
}
measure_once() { ./client --url "$URL" --model m1 --requests 20 > "$1"; }
after_window() {
  curl -sf "$URL/api/generate" -d '{"model": "m1", "keep_alive": 0}' > /dev/null
}
```

## Work in Docker containers

A benchmark whose work runs in containers you start for the lease.

- **Profile.** No change for your own containers: labelled ones are exempt from
  `containers.unknown = "refuse"`. Docker must use the systemd cgroup driver (the default
  with cgroup v2), as own containers are found by their `docker-<id>.scope` cgroup.
- **Options.** `--keep-project NAME` keeps a running compose project up for this lease
  only. Its containers are not the benchmark's own: their CPU in a window is foreign
  (unless the project is in `live.projects`, where `contamination.live_cpu_s_max` applies).
  Use it for something that must stay up and idle, not for a service your benchmark drives.
- **Own processes.** Start each container with
  `--label benchmark-ready.session=$BENCH_SESSION` (in a compose file, as a label on each
  service). Do not use `--rm`: a container that exits or is removed inside a window takes
  its cgroup with it and its CPU counts as foreign. Start containers before
  `window open`, keep them running until after `window close`, then stop or remove them.
  Every restore removes the lease's labelled containers (`docker rm -f`). An unlabelled
  container started during the lease (outside the kept and live projects) is drift:
  `ready` waits and windows are contaminated.
- **Likely contamination.** The Docker daemon's own work (starting containers, `docker
  exec`, pulling images) is foreign CPU and disk I/O: pull images before the lease and
  keep Docker calls inside a window few. A labelled container that was already running at
  `window open` but missed by its listing makes the window contaminated (`own labelled
  container not measured at window open`).
- **Script.** In the loop above:

```sh
setup() {
  docker run -d --name "bench-$BENCH_SESSION" \
    --label "benchmark-ready.session=$BENCH_SESSION" \
    my-image:1.0 sleep infinity > /dev/null
}
measure_once() {
  docker exec "bench-$BENCH_SESSION" /opt/bench/run --report-json > "$1"
}
```

## A CPU-only benchmark

A benchmark that uses only the CPU.

- **Profile.** `sensors.cpu_hwmon` and `sensors.cpu_label` must name the CPU package
  sensor; `gate.min_idle_pct`, `gate.max_proc_cpu_pct`, `gate.require_ac` and
  `gate.power_profile` matter most. Set `sensors.fan_hwmon` if the machine exposes fans.
- **Options.** `--toggle cpu_turbo=off` for steadier clocks and `--toggle swappiness=N`
  (both need the root helper; restored at the end). README,
  [Root toggles](../README.md#root-toggles).
- **The GPU checks still apply.** The tools need a readable NVIDIA GPU temperature: the
  gate aborts without one and a baseline with missing GPU samples is invalid. The GPU is
  part of the baseline and the cool-down, a foreign GPU process or a busy GPU makes
  `ready` wait, and a foreign GPU process or GPU throttling in a window contaminates it.
  The lease holds the GPU lock, so GPU users wait for it to end; on a laptop with shared
  cooling, that keeps their heat out of your figures.
- **Likely contamination.** Foreign CPU from anything else on the machine (other agents,
  editors, builds): `foreign_cpu_rate_max` is 0.05 CPU-s per second of window, and any one
  foreign process above `foreign_proc_cpu_pct_max` (5% of a core) contaminates the window
  and is named. Kernel threads
  are recorded but not judged in a window. Timers due within `--duration`.
- **Energy.** With the root helper, each window's `energy` gives `cpu_package_j` and
  `cpu_package_w` (README, "energy").
- **Script.** In the loop above, run as
  `"$BENCH" with --max 2h --harness . --toggle cpu_turbo=off -- ./bench-loop.sh`:

```sh
DURATION=600
measure_once() { ./cpu-bench --threads 8 --json > "$1"; }
```

## GPU work outside a lease

GPU work that makes no timing, energy or throughput claim, such as an accuracy-only
evaluation, does not need a lease; it needs only the GPU lock (README,
[Recommended practice on a shared machine](../README.md#recommended-practice-on-a-shared-machine)).
Its machine was not quiet, gated or recorded, so it may make no timing claims at all.

- Check that no lease holds the machine: `"$BENCH" quiet status` says
  `"bench_mode": "off"` and `"$BENCH" status` shows no current `lease`.
- Hold the lock in the profile's `paths.gpu_lock` with `flock` for the whole run. `flock`
  waits whilst someone holds it; `flock -n` fails at once instead. A lease that starts
  whilst you hold the lock waits for it, up to `gate.wait_max_s`, then ends refused.
- Do not use the lock and a lease together: a lease already holds it, so a script under
  `bench with` must not take it again.

```sh
BENCH=/path/to/benchmark-ready/bin/bench
LOCK=$HOME/.local/state/benchmark-ready/gpu-bench.lock   # paths.gpu_lock
"$BENCH" quiet status
"$BENCH" status
flock "$LOCK" ./eval-accuracy --model /path/to/model.gguf --out /path/to/accuracy.json
```

Heavy CPU work (builds, test suites in containers, long compiles) should also wait whilst
a lease is held, even when it does not use the GPU.
