"""The shell examples in the documentation: each `sh` block parses (`sh -n`), and every
`bench` subcommand and long option they and the inline code calling bin/bench use exists
in the command line parser."""
import argparse
import os
import re
import shutil
import subprocess

import pytest

from benchmark_ready import cli

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = ["README.md", os.path.join("docs", "workloads.md")]
BLOCK = re.compile(r"^```sh\n(.*?)^```", re.S | re.M)
INLINE = re.compile(r"(?<!`)`([^`\n]*(?:\n[^`\n]+)?)`(?!`)")
# A call of bin/bench: "$BENCH", $BENCH or a path ending in bin/bench, then the subcommand.
CALL = re.compile(r'(?:"\$BENCH"|\$BENCH\b|\S*bin/bench)\s+([a-z][a-z-]*)')
# Where the bench call's own arguments end: its command after --, a pipe, a redirection,
# a command substitution's end or another command.
END = re.compile(r"\s--(?:\s|$)|[|>;)]|&&|\|\|")


def blocks() -> list[tuple[str, str]]:
    out = []
    for name in DOCS:
        with open(os.path.join(TOP, name), encoding="utf-8") as f:
            out += [(name, b) for b in BLOCK.findall(f.read())]
    return out


def inline_code() -> list[tuple[str, str]]:
    """Inline code spans (one line break allowed) that call bin/bench."""
    out = []
    for name in DOCS:
        with open(os.path.join(TOP, name), encoding="utf-8") as f:
            text = BLOCK.sub("", f.read())
        out += [(name, m.replace("\n", " ")) for m in INLINE.findall(text)
                if CALL.search(m.replace("\n", " "))]
    return out


def calls(text: str) -> list[tuple[str, list[str]]]:
    """(subcommand, long options) for each bench call; continuation lines joined."""
    text = text.replace("\\\n", " ")
    found = []
    for line in text.splitlines():
        line = line.split(" #", 1)[0]
        for m in CALL.finditer(line):
            rest = line[m.end():]
            cut = END.search(rest)
            rest = rest[:cut.start()] if cut else rest
            found.append((m.group(1), re.findall(r"(?<!\S)(--[a-z][a-z-]*)", rest)))
    return found


def parsers() -> dict[str, argparse.ArgumentParser]:
    ap = cli.build()
    sub = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


def test_docs_have_shell_examples():
    names = {n for n, _ in blocks()}
    assert names == set(DOCS)


@pytest.mark.skipif(shutil.which("sh") is None, reason="no sh")
@pytest.mark.parametrize("name,block", blocks())
def test_shell_example_parses(name, block):
    r = subprocess.run(["sh", "-n"], input=block, text=True, capture_output=True)
    assert r.returncode == 0, f"{name}: {r.stderr}\n{block}"


def test_bench_calls_use_existing_commands_and_options():
    subs = parsers()
    seen = dict.fromkeys(DOCS, 0)
    for name, block in blocks() + inline_code():
        for cmd, opts in calls(block):
            seen[name] += 1
            assert cmd in subs, f"{name}: no bench subcommand {cmd!r}"
            known = {o for a in subs[cmd]._actions for o in a.option_strings}
            bad = [o for o in opts if o not in known]
            assert not bad, f"{name}: bench {cmd} has no option {bad}"
    assert all(n > 0 for n in seen.values()), seen  # each document does call bench


def anchor(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to dashes."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def test_links_to_readme_sections_exist():
    with open(os.path.join(TOP, "README.md"), encoding="utf-8") as f:
        readme = re.sub(r"^```.*?^```", "", f.read(), flags=re.S | re.M)
    anchors = {anchor(h) for h in re.findall(r"^#+ (.+)$", readme, re.M)}
    with open(os.path.join(TOP, DOCS[1]), encoding="utf-8") as f:
        links = re.findall(r"\]\(\.\./README\.md#([^)]+)\)", f.read())
    assert links
    missing = sorted(set(links) - anchors)
    assert not missing, f"no README heading for {missing}"


def test_calls_parser_reads_a_call():
    text = ('out=$("$BENCH" window open --token "$T" --duration 5) || continue\n'
            '"$BENCH" exec --token "$T" --name s -- \\\n  ./srv --port 8080\n')
    assert calls(text) == [("window", ["--token", "--duration"]),
                           ("exec", ["--token", "--name"])]
