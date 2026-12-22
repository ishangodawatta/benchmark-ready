# Agent instructions

What the tools do, setup, commands and tests are in [README.md](README.md); the host
profile schema and defaults are in [benchmark_ready/profile.py](benchmark_ready/profile.py). This file
adds only what an agent changing the code needs to know.

## Scope

These tools serve every project that benchmarks on the machine, not one product. Keep the
code, defaults, examples and tests free of any one project's names; a project's services
appear only as entries in a host profile. Other projects depend on `bin/bench` and its
commands, options, exit codes and output: change them only compatibly. The rules every
user follows before touching the GPU are in README.md ("Rules for every user"); follow
them when running anything here on a real machine.

## Invariants

- Nothing machine-specific in the repository. Names of containers, units, sensors, paths
  and thresholds come from a host profile. Real profiles live in
  `~/.config/benchmark-ready/` and are never committed; only `hosts/example.toml` is
  tracked, with invented names.
- Unknown profile keys are an error. When adding a key, add it to `DEFAULTS` in
  `benchmark_ready/profile.py` and to `hosts/example.toml`; never rename or drop an existing key
  without a migration, because installed profiles depend on it.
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
