"""Single shared declared-command classifier (v1.3 A3).

Both execution layers -- ``nova.compute.agent`` (proc.exec) and
``nova.coding.runners.Runners.run_declared`` (dashboard terminal /
coding tools) -- classify through this module and nowhere else, so
their strength cannot drift apart again.  Previously the runners'
copy allowlisted ``make``/``npm``/``npx``/``node`` and missed
``python3 -X dev -c`` spellings the agent caught (and vice versa).

Classification is a GATE, NOT A SANDBOX.  An allowed declared command
(e.g. ``python3 script.py``, ``pytest``) still runs workspace code as
the host user on non-VM tiers; it can read/write outside the jail.
Only a VM tier contains it.  Callers must label it that way and must
not present a classifier pass as isolation.

Fail-closed rules: unknown programs, unknown interpreter/git global
options, path-qualified programs, shell metacharacters in argv[0],
env-assignment tricks, inline-code flags in any spelling, installer
modules, git config-injection / repo-redirection / helper-executing
flags, and paths outside the workspace jail are all violations.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

# Programs that may be declared commands at all.  make/npm/npx/node
# are deliberately absent: each is a general code/install executor
# (Makefile recipes, package.json scripts, registry fetches, JS eval)
# with no declared-command subset that stays safe -- deny outright.
READ_PROGRAMS = frozenset({"echo", "true", "false", "pwd", "whoami"})
BUILD_PROGRAMS = frozenset({"python", "python3", "ruff", "flake8", "mypy"})
TEST_PROGRAMS = frozenset({"pytest"})
NETWORK_PROGRAMS = frozenset({"curl", "wget"})
ALLOWED_PROGRAMS = frozenset(
    READ_PROGRAMS | BUILD_PROGRAMS | TEST_PROGRAMS | NETWORK_PROGRAMS
    | {"git"})
# Named explicitly so the denial reason is unambiguous in audits.
EXPLICITLY_DENIED_PROGRAMS = frozenset({
    "make", "gmake", "npm", "npx", "node", "nodejs", "yarn", "pnpm",
    "bun", "deno", "sh", "bash", "zsh", "fish", "dash", "ksh",
    "powershell", "pwsh", "cmd", "env", "xargs", "find", "perl",
    "ruby", "php", "lua", "awk", "gawk", "sed", "rm", "cp", "mv",
    "chmod", "chown", "kill", "sudo", "su", "ssh", "scp", "rsync",
    "tar", "unzip", "zip", "dd", "mount", "nc", "netcat", "socat",
    "openssl", "base64", "xxd", "od", "tee", "install", "ln",
})

_PROGRAM_CATEGORIES = {}
for _name in READ_PROGRAMS:
    _PROGRAM_CATEGORIES[_name] = "read"
for _name in BUILD_PROGRAMS:
    _PROGRAM_CATEGORIES[_name] = "build"
for _name in TEST_PROGRAMS:
    _PROGRAM_CATEGORIES[_name] = "test"
for _name in NETWORK_PROGRAMS:
    _PROGRAM_CATEGORIES[_name] = "network"

_GIT_READ = {"status", "diff", "log", "blame", "show", "rev-parse",
             "ls-files", "ls-tree", "cat-file", "describe", "grep",
             "shortlog", "name-rev", "merge-base", "rev-list"}
_GIT_BUILD = {"add", "commit", "checkout", "switch", "restore",
              "stash", "merge", "rebase", "init", "rm", "mv",
              "branch", "tag", "cherry-pick", "revert", "am", "apply"}
# Declared git must not bypass GitOps guards / network / config.
_GIT_DECLARED_FORBIDDEN = frozenset({
    "push", "config", "clean", "reset", "checkout", "switch",
    "restore", "clone", "fetch", "pull", "remote", "submodule",
    "worktree", "bisect", "archive", "bundle", "daemon", "instaweb",
    "send-email", "credential", "filter-branch", "fast-import",
    "replace", "notes", "gc", "maintenance", "prune", "repack",
    "update-ref", "symbolic-ref", "hash-object", "mktree",
    "commit-tree", "read-tree", "update-index", "ls-remote",
    "fetch-pack", "send-pack", "upload-pack", "receive-pack",
    "checkout-index", "sparse-checkout", "backfill", "reflog",
})
_GIT_GLOBAL_REFUSED = frozenset({
    "-c", "--config-env", "--git-dir", "--work-tree", "-C",
    "--exec-path", "--namespace", "--super-prefix",
})
_GIT_GLOBAL_VALUE_OPTS = frozenset({
    "--git-dir", "--work-tree", "--namespace", "--exec-path",
    "--super-prefix", "--config-env", "-C", "-c",
})
_GIT_GLOBAL_FLAGS = frozenset({
    "-p", "--paginate", "-P", "--no-pager", "--bare",
    "--literal-pathspecs", "--glob-pathspecs", "--noglob-pathspecs",
    "--icase-pathspecs", "--no-optional-locks", "--no-replace-objects",
    "-v", "--version", "-h", "--help", "--html-path", "--man-path",
    "--info-path",
})
_GIT_READ_REFUSED_FLAGS = frozenset({
    "--output", "--ext-diff", "--textconv", "--no-index",
    "--open-files-in-pager", "-O", "--contents", "--delete", "-d",
    "-D", "--move", "--copy", "--edit-description",
    "--set-upstream-to", "--unset-upstream", "--track", "--no-track",
    "--force", "--create-reflog", "--recurse-submodules",
    "--upload-pack", "--receive-pack", "--exec", "--config",
    "--template", "--separate-git-dir", "--shared", "--edit", "-e",
    "--interactive", "--patch", "-i", "--gpg-sign", "-S",
    "--allow-empty", "--amend", "--no-verify", "--signoff",
})
# Flags that execute a helper / use an ext transport, anywhere in argv.
_GIT_EXEC_FLAGS = ("--upload-pack", "--receive-pack", "--exec")

_PYTHON_FORBIDDEN_MODULES = frozenset({
    "pip", "ensurepip", "venv", "virtualenv", "zipapp", "compileall",
    "http.server", "webbrowser", "antigravity", "setuptools", "wheel",
    "build", "twine", "poetry", "uv", "pdb", "profile", "cProfile",
    "trace", "timeit", "doctest", "idlelib", "runpy", "code",
    "codeop", "pydoc", "site", "usercustomize", "sitecustomize",
})
# Safe python short flags (no argument, no code injection).
_PYTHON_SAFE_FLAGS = frozenset("BEIOsSuqRbvP")
_PYTHON_LONG_OK = frozenset({"--help", "--version"})

_NETWORK_WRITE_FLAGS = frozenset({
    "-o", "-O", "--output", "--output-document", "-K", "--config",
    "-T", "--upload-file", "--post-file", "--post-data", "-d",
    "--data", "--data-binary", "--data-raw", "--data-urlencode",
    "-F", "--form", "--form-string", "-x", "--proxy", "--resolve",
    "--connect-to", "--interface", "--unix-socket", "--abstract-unix-socket",
    "--output-dir", "--create-dirs", "--remote-name", "--remote-name-all",
    "-J", "--remote-header-name", "--cookie-jar", "-c", "--dump-header",
    "-D", "--trace", "--trace-ascii", "--cert", "--key", "--cacert",
    "--capath", "--pinnedpubkey", "--netrc", "--netrc-file", "-n",
    "--ftp-create-dirs", "--upload-file", "--request", "-X",
    "--head", "-I", "--location", "-L",
})
# Note: -L/--location and -I are refused because redirects/HEAD change
# the egress target after the allowlist check (A2-adjacent); a plain
# GET of an allowlisted URL is the only declared network read.

_LINTER_REFUSED_FLAGS = frozenset({
    "--config", "--config-file", "--append-config", "--extend-select",
    "--cache-dir", "--html-report", "--xml-report", "--junit-xml",
    "--output", "--output-file", "--fix", "--unsafe-fixes",
    "--watch", "--server", "--daemon", "--plugins", "--plugin",
})


@dataclass(frozen=True)
class Classification:
    program: str
    category: Optional[str]        # read|build|test|network|sensitive|None
    violation: Optional[str]       # None = declared command (gate pass)

    @property
    def is_declared(self) -> bool:
        return self.violation is None and self.category in (
            "read", "build", "test", "network")


def normalize_program(raw: str) -> str:
    program = os.path.basename(raw).lower()
    if program.endswith(".exe"):
        program = program[:-4]
    if re.fullmatch(r"python3(\.\d+)?", program):
        program = "python3"
    if re.fullmatch(r"python(\d+(\.\d+)?)?", program):
        program = "python" if program == "python" else "python3"
    return program


def _outside_jail_arg(arg: str) -> bool:
    value = arg.split("=", 1)[-1] if "=" in arg else arg
    if os.path.isabs(value) or re.match(r"^[A-Za-z]:[\\/]", value) \
            or value.startswith("\\\\") or value.startswith("~/") \
            or value == "~":
        return True
    return ".." in re.split(r"[/\\]", value)


def _git_parse(args: list) -> tuple:
    """(subcommand, rest, violation) parsing global options first."""
    i = 0
    while i < len(args):
        arg = args[i]
        if not isinstance(arg, str):
            return None, [], "git arguments must be strings"
        if not arg.startswith("-"):
            return arg, args[i + 1:], None
        name = arg.split("=", 1)[0]
        if name in _GIT_GLOBAL_REFUSED or \
                (arg.startswith(("-c", "-C")) and len(arg) > 2):
            return None, [], (
                f"git global option {name} is config injection / "
                "jail redirection")
        if name in _GIT_GLOBAL_VALUE_OPTS:
            i += 1 if "=" in arg else 2
            continue
        if name in _GIT_GLOBAL_FLAGS:
            i += 1
            continue
        return None, [], f"unrecognised git global option {arg!r}"
    return None, [], None


def _classify_git(args: list) -> tuple:
    """(category, violation) for git argv after ``git``."""
    sub, rest, violation = _git_parse(args)
    if violation:
        # push stays sensitive (approval-gated) rather than plain
        # unclassified, matching the historical category contract.
        non_flags = [a for a in args if isinstance(a, str)
                     and not a.startswith("-")]
        category = "sensitive" if non_flags and non_flags[-1] == "push" \
            else None
        return category, violation
    if sub is None:
        return None, "git requires a subcommand"
    if sub == "push":
        return "sensitive", "git push must go through GitOps, not declared exec"
    if sub == "branch":
        # Bare/list branch is a read; creating is build; deleting,
        # moving, copying or upstream edits are violations.
        category = "read"
        for arg in rest:
            name = arg.split("=", 1)[0]
            if name in _GIT_READ_REFUSED_FLAGS or \
                    arg.startswith(("--delete", "--move", "--copy",
                                    "--set-upstream", "--edit-description")) \
                    or (re.fullmatch(r"-[A-Za-z]+", arg)
                        and any(f in arg[1:] for f in "dDmMcCfu")):
                return None, f"git branch flag {name} mutates refs"
            if not arg.startswith("-"):
                category = "build"
        return category, None
    if sub == "tag":
        for arg in rest:
            if arg.startswith("-") and arg not in ("-l", "--list", "-n",
                                                   "--contains"):
                return None, f"git tag flag {arg} is not a declared read"
            if not arg.startswith("-") and "-l" not in rest \
                    and "--list" not in rest:
                return None, "git tag creation is not a declared command"
        return "read", None
    if sub in _GIT_READ:
        category = "read"
    elif sub in _GIT_BUILD:
        category = "build"
    else:
        return None, f"git subcommand {sub!r} is not a declared command"
    if sub in _GIT_DECLARED_FORBIDDEN:
        return category, f"git {sub} must go through GitOps, not declared exec"
    # Per-subcommand flag/path screening (both read and build).
    skip_next = False
    for idx, arg in enumerate(rest):
        if skip_next:
            skip_next = False
            continue
        if not isinstance(arg, str):
            return None, "git arguments must be strings"
        name = arg.split("=", 1)[0]
        if name in _GIT_EXEC_FLAGS or arg.startswith("ext::") \
                or arg.startswith("fd::"):
            return None, f"git {name} executes a helper command"
        if sub in ("add",) and name in ("-i", "--interactive", "-p",
                                        "--patch", "-e", "--edit"):
            return None, f"git add {name} is interactive/editor execution"
        if sub in ("commit", "merge", "rebase", "cherry-pick", "revert",
                   "am") and name in ("--edit", "-e", "--no-verify",
                                      "--gpg-sign", "-S", "--exec",
                                      "--interactive", "-i", "--autosquash"):
            return None, f"git {sub} {name} executes hooks/editor/helpers"
        if category == "read" and (
                name in _GIT_READ_REFUSED_FLAGS
                or arg.startswith(("--output", "--delete",
                                   "--set-upstream"))
                or (arg.startswith("-O") and len(arg) > 1)):
            return None, f"git {sub} flag {name} writes/executes/reads outside"
        if name in ("-m", "--message", "-F", "--file", "--author",
                    "--date", "-n", "--max-count", "--since", "--until",
                    "--format", "--pretty", "--grep", "--author-date-order"):
            # Message/format values are data, not paths.  -F/--file
            # reads a file: it must stay in the jail (checked below
            # via its value), the rest are skipped as values.
            if name in ("-F", "--file"):
                value = arg.split("=", 1)[1] if "=" in arg else \
                    (rest[idx + 1] if idx + 1 < len(rest) else "")
                if _outside_jail_arg(value):
                    return None, "git message file is outside the jail"
            skip_next = "=" not in arg
            continue
        # Pathspec magic / rev:absolute-path reads outside the repo.
        if re.match(r"^[^:\s]+:/", arg) or arg.startswith(":/") \
                or arg.startswith(":(") or arg.startswith(":!"):
            return None, "git pathspec/rev path escapes the repo"
        if _outside_jail_arg(arg) and not arg.startswith("-"):
            return None, f"git argument {arg!r} is outside the workspace jail"
        if "=" in arg and arg.startswith("-") and \
                _outside_jail_arg(arg) and name in (
                    "--output", "--contents", "--file", "-F",
                    "--pathspec-from-file", "--git-dir", "--work-tree"):
            return None, f"git flag {name} points outside the jail"
    return category, None


def _pytest_violation(args: list) -> Optional[str]:
    for idx, arg in enumerate(args):
        if not isinstance(arg, str):
            return "pytest arguments must be strings"
        name = arg.split("=", 1)[0]
        if name in ("-o", "--override-ini", "--pythonpath", "-c",
                    "--config-file", "--rootdir", "--basetemp",
                    "--junitxml", "--junit-xml", "--cache-clear",
                    "--setup-plan", "--collect-only") \
                or (arg.startswith("-o") and len(arg) > 2) \
                or (arg.startswith("-c") and len(arg) > 2
                    and not arg.startswith("--")):
            return f"pytest {name} can inject code/config or write outside"
        if arg.startswith("-p") and len(arg) > 2 \
                and not arg[2:].startswith("no:"):
            return "pytest -p loads an arbitrary plugin module"
        if arg == "-p" and not (idx + 1 < len(args)
                                and args[idx + 1].startswith("no:")):
            return "pytest -p loads an arbitrary plugin module"
        if _outside_jail_arg(arg):
            return "pytest path is outside the workspace jail"
    return None


def _python_violation(args: list) -> Optional[str]:
    i = 0
    while i < len(args):
        arg = args[i]
        if not isinstance(arg, str):
            return "python arguments must be strings"
        if arg == "--":
            if i + 1 < len(args) and _outside_jail_arg(args[i + 1]):
                return "python script path is outside the workspace jail"
            if i + 1 >= len(args):
                return "python -- requires a script path"
            return None
        if arg == "-":
            return "python reading a script from stdin is inline code"
        if not arg.startswith("-"):
            if _outside_jail_arg(arg):
                return "python script path is outside the workspace jail"
            return None  # script inside jail; rest is script argv
        if arg.startswith("--"):
            if arg in ("--version", "--help"):
                return None
            if arg.split("=", 1)[0] in _PYTHON_LONG_OK:
                i += 1
                continue
            return f"python long flag {arg.split('=', 1)[0]} is not declared"
        cluster = arg[1:]
        if not cluster:
            return "python - is inline code"
        j = 0
        while j < len(cluster):
            flag = cluster[j]
            if flag == "c":
                return "python -c inline code is not a declared command"
            if flag == "i":
                return "python -i interactive mode is not a declared command"
            if flag == "m":
                module = cluster[j + 1:]
                consumed = 0
                if not module and i + 1 < len(args):
                    module = args[i + 1]
                    consumed = 1
                if not module or not re.fullmatch(
                        r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*",
                        module):
                    return f"python -m {module!r} is not a valid module name"
                root = module.split(".")[0]
                if root in _PYTHON_FORBIDDEN_MODULES \
                        or module in _PYTHON_FORBIDDEN_MODULES:
                    return (f"python -m {module} must go through the "
                            "dependency/sensitive gate, not declared exec")
                rest = args[i + 1 + consumed:]
                if root == "pytest":
                    return _pytest_violation(rest)
                if root in ("ruff", "flake8", "mypy"):
                    return _linter_violation(root, rest)
                for extra in rest:
                    if _outside_jail_arg(extra):
                        return "python -m argument is outside the jail"
                return None
            if flag in "WX":
                # -W/-X consume the rest of the cluster, or the next
                # argv element -- otherwise ``-X dev -c code`` hides
                # the -c behind the -X value.
                if j == len(cluster) - 1:
                    i += 1
                j = len(cluster)
                break
            if flag in "Vh":
                return None
            if flag not in _PYTHON_SAFE_FLAGS:
                return f"python flag -{flag} is not a declared command"
            j += 1
        i += 1
    # No script/module: bare python is a REPL reading stdin.
    return "bare python (interactive/stdin) is not a declared command"


def _linter_violation(program: str, args: list) -> Optional[str]:
    if program == "ruff" and args and not args[0].startswith("-") \
            and args[0] != "check":
        return f"ruff {args[0]} is not a declared command (check only)"
    for arg in args:
        name = arg.split("=", 1)[0]
        if name in _LINTER_REFUSED_FLAGS:
            return f"{program} {name} can inject config/plugins or write"
        if _outside_jail_arg(arg):
            return f"{program} path is outside the workspace jail"
    return None


def _network_violation(program: str, args: list) -> Optional[str]:
    urls = 0
    for arg in args:
        name = arg.split("=", 1)[0]
        if name in _NETWORK_WRITE_FLAGS or (
                len(arg) > 2 and arg[:2] in ("-o", "-O", "-K", "-T",
                                             "-d", "-F", "-x", "-c", "-D")):
            return f"{program} {name} writes/uploads/redirects; not a declared read"
        if arg.startswith("-") and arg != "-":
            # Unknown network flags fail closed (combined short flags
            # included); only plain verbosity/silence are declared.
            if arg in ("-s", "--silent", "-S", "--show-error", "-v",
                       "--verbose", "-q", "--quiet", "--fail", "-f",
                       "--ipv4", "-4", "--ipv6", "-6"):
                continue
            return f"{program} flag {name} is not a declared network read"
        urls += 1
        if urls > 1:
            return f"{program} with multiple URLs is not a declared read"
        if not re.match(r"^https?://", arg, re.IGNORECASE):
            return f"{program} URL must be http(s)"
        authority = re.split(r"[/?#]", arg.split("://", 1)[1], maxsplit=1)[0]
        if "@" in authority:
            return f"{program} URL userinfo can spoof the egress host"
    if urls == 0:
        return f"{program} requires exactly one URL"
    return None


def classify_declared(argv: list) -> Classification:
    """Classify *argv* once, for every execution layer.

    ``violation is None`` means declared-command gate pass (NOT a
    sandbox -- see module docstring).  Network passes still need the
    caller's egress allowlist check; runners deny network outright.
    """
    if not argv or not isinstance(argv[0], str) or not argv[0]:
        return Classification("", None, "argv must be a non-empty list")
    if not all(isinstance(a, str) for a in argv):
        return Classification(normalize_program(argv[0]), None,
                              "argv entries must be strings")
    raw = argv[0]
    if re.search(r"[;&|<>$`\\\n\r*?~(){}!#]", raw) or "=" in raw:
        return Classification(
            normalize_program(raw), None,
            f"program {raw!r} contains shell metacharacters or an "
            "env-assignment")
    if "/" in raw:
        # Category still derives from the program name (VM tiers use
        # it; e.g. sys.executable -c inside a real VM), but it is
        # never a declared command on non-VM tiers.
        program = normalize_program(raw)
        if program == "git":
            category, _ = _classify_git(list(argv[1:]))
        else:
            category = _PROGRAM_CATEGORIES.get(program)
        return Classification(
            program, category,
            f"path-qualified program {raw!r} is not a declared command")
    program = normalize_program(raw)
    args = list(argv[1:])
    if program in EXPLICITLY_DENIED_PROGRAMS:
        return Classification(
            program, None,
            f"program {program!r} is explicitly denied in declared "
            "commands (general code/install executor; gate, not sandbox)")
    if program == "git":
        category, violation = _classify_git(args)
        return Classification(program, category, violation)
    if program not in ALLOWED_PROGRAMS:
        return Classification(
            program, None,
            f"program {program!r} is not in the declared-command "
            f"allowlist {sorted(ALLOWED_PROGRAMS)}")
    category = _PROGRAM_CATEGORIES[program]
    if args and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", args[0]) \
            and program in ("python", "python3", "pytest"):
        return Classification(program, category,
                              f"env-assignment style argument {args[0]!r}")
    if program in ("python", "python3"):
        violation = _python_violation(args)
    elif program == "pytest":
        violation = _pytest_violation(args)
    elif program in ("ruff", "flake8", "mypy"):
        violation = _linter_violation(program, args)
    elif program in NETWORK_PROGRAMS:
        violation = _network_violation(program, args)
    else:
        violation = None
    return Classification(program, category, violation)


def classify_program(argv: list) -> tuple:
    """(program, category); category None = unclassified."""
    result = classify_declared(argv)
    return result.program, result.category


def declared_command_violation(argv: list) -> Optional[str]:
    """Reason *argv* is not a declared command, or None if it is."""
    return classify_declared(argv).violation


__all__ = [
    "ALLOWED_PROGRAMS", "EXPLICITLY_DENIED_PROGRAMS", "NETWORK_PROGRAMS",
    "Classification", "classify_declared", "classify_program",
    "declared_command_violation", "normalize_program",
]
