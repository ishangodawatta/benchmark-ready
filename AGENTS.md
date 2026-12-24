# Agent instructions

What the tools do, setup, the interface, the module map and tests are in
[README.md](README.md); the host profile schema and defaults are in
[benchmark_ready/profile.py](benchmark_ready/profile.py). This file adds only what an agent
changing the code needs to know.

How to set the tools up for each kind of benchmark is in
[docs/workloads.md](docs/workloads.md); keep it in step with the commands it describes.

## Scope

These tools serve every project that benchmarks on the machine, not one product. Keep the
code, defaults, examples and tests free of any one project's names; a project's services
appear only as entries in a host profile. Other projects depend on `bin/bench` and its
commands, options, exit codes and output (README.md, "Interface"): change them only
compatibly, and keep `tests/test_interface.py` passing without weakening it. The Python
modules are not an interface; move code between them freely, but keep `bench.py` at the
top and the hidden `drive`, `deadman`, `deadman-manual`, `lease-run`, `lease-baseline`,
`lease-sample` and `lease-exec` subcommands, which armed systemd units call by path.
`bench with` and the lease token commands are the main interface; plans, sessions and
workloads are deprecated but must keep working. The practice every user follows before
touching the GPU is in README.md ("Recommended practice on a shared machine"); follow it
when running anything here on a real machine.

## Invariants

- Nothing machine-specific in the repository. Names of containers, units, sensors, paths
  and thresholds come from a host profile. Real profiles live in
  `~/.config/benchmark-ready/` and are never committed; only `hosts/example.toml` is
  tracked, with invented names.
- Unknown profile keys are an error. When adding a key, add it to `DEFAULTS` in
  `benchmark_ready/profile.py` with a default that keeps the earlier behaviour, and to
  `hosts/example.toml`. Never drop an existing key; a renamed key keeps its old name as an
  alias, because installed profiles depend on it (`LIVE_SCHEMA` in
  `tests/test_interface.py` lists the keys in use).
- A new workload is a module in `benchmark_ready/workloads/` registered with `@register`
  and imported in its `__init__.py` (README.md, "Adding a workload"); plan, driver and
  aggregate code never names a kind.
- The restore paths (`quiet`, `deadman`, `deadman-manual`, `recover`, and `quiet off`
  as a lease's ExecStopPost, which goes through `supervise.finish_lease`, `leasefile` and
  `record`) must not import `driver`, `aggregate`, `plan` or `workloads`; `cli` and
  `supervise` import those only inside the commands that need them (checked by
  `tests/test_interface.py`). `cli` imports `leases` only inside the lease commands.
- A lease is owned by its own unit, never by the calling process: agents' shells are
  short-lived. Everything under the unit marker `<prefix>-<session>` is the benchmark's
  own (`cgroups.is_own_cgroup`); give any new unit a lease starts a name under it and
  record it with `leasefile.add_unit`, so restore stops it first.
- No secret and no token on a command line or in a unit's properties: a lease's units take
  the lease's session and read the token and `lease.pass_env` values from the lease folder.
  The deprecated session path and the manual `quiet on` dead-man still pass the token on
  argv (the hidden `drive` and `deadman` subcommands must keep accepting `--token`); keep
  new code to the lease rule.
  Policy (such as the two-hour unattended limit) is code, not profile keys: the profile
  describes the machine only.
- `gate.check`'s default (`defer` empty) is the complete check used by the session
  driver, `bench gate` and `ready`; keep it complete. Only a lease's first gate defers,
  and only the transient kinds in `gate.DEFERRABLE`; never defer an abort, drift, a value
  that cannot be read or Ollama's loaded models (README.md, "First gate"). Ollama empty
  at lease start is what restore's unloading of declared models and callers' swap resets
  rely on.
- The window commands reuse `contamination.Window`, `sampler.Sampler`, `energy` and
  `judge` unchanged and in the driver's order; change them only together with the driver.
- Every change to the machine is recorded before it is made and restored per item. A value
  that cannot be read is null, never zero. Another session's processes are never killed.
- The root helper (`root/bench-root-helper`) is installed as a root-owned copy and allowed
  by a narrow sudoers rule. Any change to its verbs or their validation must be matched in
  `root/sudoers.example` and in `tests/test_root_helper.py`, and needs the owner to
  reinstall the helper.
- The public summary must never contain a path, the home directory or a service's
  environment.
- Results count as publishable only from a committed harness: `bench.py`'s repository
  must be clean (`git status`) when a session starts.

## Testing

- The tests run against a fake machine (`tests/fakes.py`) and must never touch the real
  one. Do not run `quiet on`, `with`, `prepare`, `ready`, `run`, `swap-reset` or `gate
  --wait` on a real machine to test a change; `probe`, `identity`, `status` and `quiet
  status` only read. Lease tests call the unit's main program (`leases.run`) directly and
  play the command through `FakeMachine.spawn_hook`.
- Run tests with `python3 -I`, as `bin/bench` does, so nothing from the working directory
  or the user site leaks in.

## Conventions

- Standard-library Python 3.11+ only; no dependencies.
- British English in prose, comments and docs. No emojis or decorative symbols.
- Conventional commit prefixes; subjects of 50 characters or fewer.
