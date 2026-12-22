# Agent instructions

What the tools do, setup, the interface, the module map and tests are in
[README.md](README.md); the host profile schema and defaults are in
[benchmark_ready/profile.py](benchmark_ready/profile.py). This file adds only what an agent
changing the code needs to know.

## Scope

These tools serve every project that benchmarks on the machine, not one product. Keep the
code, defaults, examples and tests free of any one project's names; a project's services
appear only as entries in a host profile. Other projects depend on `bin/bench` and its
commands, options, exit codes and output (README.md, "Interface"): change them only
compatibly, and keep `tests/test_interface.py` passing without weakening it. The Python
modules are not an interface; move code between them freely, but keep `bench.py` at the
top and the hidden `drive`, `deadman` and `deadman-manual` subcommands, which armed
systemd units call by path. The rules every
user follows before touching the GPU are in README.md ("Rules for every user"); follow
them when running anything here on a real machine.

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
- The restore paths (`quiet`, `deadman`, `deadman-manual`, `recover`) must not import
  `driver`, `aggregate`, `plan` or `workloads`; `cli` and `supervise` import those only
  inside the commands that need them (checked by `tests/test_interface.py`).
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
  one. Do not run `quiet on`, `run`, `swap-reset` or `gate --wait` on a real machine to
  test a change; `probe`, `identity` and `quiet status` only read.
- Run tests with `python3 -I`, as `bin/bench` does, so nothing from the working directory
  or the user site leaks in.

## Conventions

- Standard-library Python 3.11+ only; no dependencies.
- British English in prose, comments and docs. No emojis or decorative symbols.
- Conventional commit prefixes; subjects of 50 characters or fewer.
