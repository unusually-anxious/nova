"""Tests for nova.coding edit/gitops/runners (v1.2 Phase 2).

Fixture: a real temp git repo.  Dependency installs are never run for
real -- refusal paths and a monkeypatched ``Runners._run`` cover them.
"""
import subprocess

import pytest

from nova.coding.edit import Editor
from nova.coding.gitops import GitOps
from nova.coding.runners import Runners
from nova.coding.workspace import CodingError, CodingWorkspace
from nova.compute.evidence import EvidenceLedger, FailureStore


def _git(root, *args):
    subprocess.run(["git"] + list(args), cwd=str(root), check=True,
                   capture_output=True, text=True)


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "config", "user.email", "fixture@example.com")
    (root / "app.py").write_text(
        "def greet():\n    return 'hello'\n\n\nVALUE = 1\n", encoding="utf-8")
    (root / "README.md").write_text("# proj\nline two\nline three\n",
                                    encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "initial commit")
    return root


@pytest.fixture()
def env(repo, tmp_path):
    ws = CodingWorkspace(repo)
    ledger = EvidenceLedger(tmp_path / "evidence.jsonl")
    failures = FailureStore(tmp_path / "failures.jsonl")
    return {
        "root": repo, "ws": ws, "ledger": ledger, "failures": failures,
        "editor": Editor(ws, ledger, failures),
        "git": GitOps(ws, ledger, failures),
        "runners": Runners(ws, ledger, failures),
    }


# ----------------------------------------------------------------------
# Editor
# ----------------------------------------------------------------------

def test_create_and_replace(env):
    ed, root = env["editor"], env["root"]
    result = ed.create_file("pkg/mod.py", "x = 1\n")
    assert result["path"] == "pkg/mod.py"
    assert "+x = 1" in result["diff"]
    assert result["evidence_id"]
    assert (root / "pkg/mod.py").read_text() == "x = 1\n"
    with pytest.raises(CodingError):
        ed.create_file("pkg/mod.py", "y = 2\n")
    ed.create_file("pkg/mod.py", "y = 2\n", overwrite=True)
    assert (root / "pkg/mod.py").read_text() == "y = 2\n"

    result = ed.replace_block("app.py", "return 'hello'", "return 'hi'")
    assert "-    return 'hello'" in result["diff"]
    assert "return 'hi'" in (root / "app.py").read_text()


def test_replace_unique_enforcement_and_failure_record(env):
    ed, root = env["editor"], env["root"]
    (root / "dup.txt").write_text("same\nsame\n", encoding="utf-8")
    with pytest.raises(CodingError, match="unique"):
        ed.replace_block("dup.txt", "same", "other")
    with pytest.raises(CodingError, match="not found"):
        ed.replace_block("dup.txt", "absent", "other")
    assert (root / "dup.txt").read_text() == "same\nsame\n"
    records = env["failures"].all()
    assert len(records) == 2
    assert all("replace_block" in r.attempt for r in records)


def test_insert_and_delete_lines(env):
    ed, root = env["editor"], env["root"]
    ed.insert_lines("README.md", 2, "inserted")
    assert (root / "README.md").read_text() == \
        "# proj\ninserted\nline two\nline three\n"
    ed.insert_lines("README.md", 5, "appended")
    assert (root / "README.md").read_text().endswith("line three\nappended\n")
    with pytest.raises(CodingError):
        ed.insert_lines("README.md", 99, "nope")
    ed.delete_lines("README.md", 2, 3)
    assert (root / "README.md").read_text() == \
        "# proj\nline three\nappended\n"
    with pytest.raises(CodingError):
        ed.delete_lines("README.md", 3, 2)


def test_delete_file_and_undo(env):
    ed, root = env["editor"], env["root"]
    ed.create_file("gone.txt", "bye\n")
    ed.delete_file("gone.txt")
    assert not (root / "gone.txt").exists()
    backups = ed.list_backups()
    assert len(backups) == 2
    assert backups[0]["paths"] == ["gone.txt"]
    result = ed.undo_last()
    assert result["restored"] == ["gone.txt"]
    assert (root / "gone.txt").read_text() == "bye\n"
    ed.undo_last()  # undoes the create
    assert not (root / "gone.txt").exists()
    with pytest.raises(CodingError):
        ed.undo_last()


def test_undo_restores_modified(env):
    ed, root = env["editor"], env["root"]
    ed.replace_block("app.py", "VALUE = 1", "VALUE = 2")
    assert "VALUE = 2" in (root / "app.py").read_text()
    ed.undo_last()
    assert "VALUE = 1" in (root / "app.py").read_text()


def test_apply_unified_diff_and_dry_run(env):
    ed, root = env["editor"], env["root"]
    diff = (
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,3 +1,3 @@\n"
        " # proj\n"
        "-line two\n"
        "+line 2\n"
        " line three\n"
    )
    dry = ed.apply_unified_diff(diff, dry_run=True)
    assert dry["dry_run"] is True and dry["applied"] is False
    assert (root / "README.md").read_text() == "# proj\nline two\nline three\n"
    result = ed.apply_unified_diff(diff)
    assert result["applied"] is True
    assert (root / "README.md").read_text() == "# proj\nline 2\nline three\n"


def test_apply_diff_create_delete_and_invalid(env):
    ed, root = env["editor"], env["root"]
    create = ("--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n"
              "+one\n+two\n")
    ed.apply_unified_diff(create)
    assert (root / "new.txt").read_text() == "one\ntwo\n"
    delete = ("--- a/new.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n"
              "-one\n-two\n")
    ed.apply_unified_diff(delete)
    assert not (root / "new.txt").exists()
    # Context mismatch.
    bad = ("--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,1 @@\n"
           "-not the content\n+whatever\n")
    with pytest.raises(CodingError, match="context mismatch"):
        ed.apply_unified_diff(bad)
    # Binary + escaping path + garbage.
    with pytest.raises(CodingError, match="binary"):
        ed.apply_unified_diff("Binary files a/x and b/x differ\n")
    with pytest.raises(CodingError):
        ed.apply_unified_diff(
            "--- a/../evil.txt\n+++ b/../evil.txt\n@@ -1 +1 @@\n-a\n+b\n")
    with pytest.raises(CodingError):
        ed.apply_unified_diff("this is not a diff\n")
    assert env["failures"].all()


def test_multi_edit_success_and_rollback(env):
    ed, root = env["editor"], env["root"]
    result = ed.multi_edit([
        {"op": "create", "path": "a.txt", "content": "a\n"},
        {"op": "replace", "path": "README.md",
         "old": "line two", "new": "LINE TWO"},
        {"op": "insert", "path": "a.txt", "line": 2, "text": "b"},
    ])
    assert set(result["paths"]) == {"a.txt", "README.md"}
    assert (root / "a.txt").read_text() == "a\nb\n"
    assert "LINE TWO" in (root / "README.md").read_text()

    # Second edit fails -> first (a create) must not land.
    with pytest.raises(CodingError):
        ed.multi_edit([
            {"op": "create", "path": "should_not_exist.txt",
             "content": "x\n"},
            {"op": "replace", "path": "README.md",
             "old": "absent block", "new": "y"},
        ])
    assert not (root / "should_not_exist.txt").exists()
    assert "LINE TWO" in (root / "README.md").read_text()


def test_editor_jail_and_size_cap(env):
    ed = env["editor"]
    with pytest.raises(CodingError):
        ed.create_file("../escape.txt", "x\n")
    with pytest.raises(CodingError):
        ed.create_file(".nova-coding/evil.txt", "x\n")
    with pytest.raises(CodingError, match="cap"):
        ed.create_file("big.txt", "x" * (2 * 1024 * 1024 + 1))


def test_evidence_ledger_entries(env):
    env["editor"].create_file("ev.txt", "data\n")
    entries = env["ledger"].entries()
    assert entries and entries[-1]["kind"] == "edit"
    assert "ev.txt" in entries[-1]["claim"]
    assert env["ledger"].verify_chain().ok


# ----------------------------------------------------------------------
# GitOps
# ----------------------------------------------------------------------

def test_git_status_diff_log_branch(env):
    git, root = env["git"], env["root"]
    status = git.status()
    assert status["branch"] == "main"
    assert status["dirty"] is False

    (root / "app.py").write_text(
        (root / "app.py").read_text().replace("VALUE = 1", "VALUE = 9"))
    (root / "untracked.txt").write_text("new\n", encoding="utf-8")
    status = git.status()
    assert status["dirty"] is True
    paths = {e["path"] for e in status["entries"]}
    assert {"app.py", "untracked.txt"} <= paths

    diff = git.diff(path="app.py")
    assert "VALUE = 9" in diff["diff"] and diff["truncated"] is False

    log = git.log(limit=5)
    assert len(log) == 1
    assert log[0]["subject"] == "initial commit"
    assert log[0]["author"] == "Fixture"
    assert len(log[0]["hash"]) == 40

    branches = git.branch_list()
    assert branches[0]["name"] == "main"
    assert branches[0]["current"] is True
    assert branches[0]["protected"] is True
    git.branch_create("feature/work")
    names = {b["name"] for b in git.branch_list()}
    assert "feature/work" in names
    # Create only: still on main.
    assert git.status()["branch"] == "main"
    with pytest.raises(CodingError):
        git.branch_create("bad..name")
    with pytest.raises(CodingError):
        git.branch_create("-leading-dash")


def test_git_add_commit_identity(env):
    git, root = env["git"], env["root"]
    with pytest.raises(CodingError, match="nothing staged"):
        git.commit("empty commit")
    (root / "feature.py").write_text("FEATURE = True\n", encoding="utf-8")
    with pytest.raises(CodingError):
        git.add([".nova-coding/evidence.jsonl"])
    added = git.add(["feature.py"])
    assert added["added"] == ["feature.py"]
    staged = git.diff(staged=True)
    assert "FEATURE = True" in staged["diff"]
    with pytest.raises(CodingError):
        git.commit("   ")
    with pytest.raises(CodingError):
        git.commit("x" * 201)
    result = git.commit("add feature flag")
    assert len(result["hash"]) == 40
    log = git.log(limit=1)
    assert log[0]["subject"] == "add feature flag"
    assert log[0]["author"] == "NOVA"  # default identity via -c
    assert git.status()["dirty"] is False
    kinds = [e["kind"] for e in env["ledger"].entries()]
    assert "git" in kinds


def test_git_stash(env):
    git, root = env["git"], env["root"]
    (root / "README.md").write_text("# changed\n", encoding="utf-8")
    result = git.stash_push("wip")
    assert result["stashed"] is True
    assert (root / "README.md").read_text().startswith("# proj")
    git.stash_pop()
    assert (root / "README.md").read_text() == "# changed\n"


def test_push_refusals(env):
    git = env["git"]
    # Disabled by default, even with confirm.
    with pytest.raises(CodingError, match="disabled"):
        git.push(branch="feature/work", confirm=True)
    enabled = GitOps(env["ws"], env["ledger"], env["failures"],
                     push_enabled=True)
    # No explicit confirm.
    with pytest.raises(CodingError, match="confirm"):
        enabled.push(branch="feature/work")
    # Protected branch, even enabled + confirmed.
    with pytest.raises(CodingError, match="protected"):
        enabled.push(branch="main", confirm=True)
    with pytest.raises(CodingError, match="protected"):
        enabled.push(confirm=True)  # current branch is main
    assert env["failures"].all()


# ----------------------------------------------------------------------
# Runners
# ----------------------------------------------------------------------

def test_detect(env):
    detected = env["runners"].detect()
    assert detected["python"] is True
    assert detected["pytest"] is True
    assert detected["project_files"]["requirements.txt"] is False
    assert "tools" in detected


def test_run_tests_pass_and_fail(env):
    root, runners = env["root"], env["runners"]
    (root / "test_sample.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    result = runners.run_tests(path="test_sample.py", timeout=120)
    assert result["kind"] == "test"
    assert result["exit_code"] == 0
    assert result["passed"] == 1 and result["failed"] == 0

    (root / "test_sample.py").write_text(
        "def test_ok():\n    assert True\n\n"
        "def test_bad():\n    assert 1 == 2\n", encoding="utf-8")
    result = runners.run_tests(path="test_sample.py", timeout=120)
    assert result["exit_code"] != 0
    assert result["passed"] == 1 and result["failed"] == 1
    assert any("test_bad" in name for name in result["failing"])
    records = env["failures"].all()
    assert records and "hypothesis" in records[-1].root_cause
    assert records[-1].status == "hypothesis"


def test_compile_check(env):
    root, runners = env["root"], env["runners"]
    result = runners.compile_check()
    assert result["exit_code"] == 0 and result["checked"] >= 1
    (root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    result = runners.compile_check()
    assert result["exit_code"] == 1
    assert result["errors"][0]["path"] == "broken.py"


def test_lint_typecheck_unavailable_or_run(env):
    runners = env["runners"]
    for result in (runners.lint(timeout=60), runners.typecheck(timeout=60)):
        assert "available" in result
        if not result["available"]:
            assert result["exit_code"] is None


def test_run_declared_classification(env):
    runners, root = env["runners"], env["root"]
    (root / "script.py").write_text("print('declared-ok')\n",
                                    encoding="utf-8")
    result = runners.run_declared(["python", "script.py"], timeout=60)
    assert result["exit_code"] == 0
    assert "declared-ok" in result["stdout_excerpt"]
    for argv in (["sh", "-c", "echo hi"],
                 ["python;rm", "script.py"],
                 ["FOO=bar", "python", "script.py"],
                 ["python", "-c", "print(1)"],
                 ["node", "-e", "console.log(1)"],
                 ["git", "push", "origin", "main"],
                 ["curl", "https://example.com"],
                 []):
        with pytest.raises(CodingError):
            runners.run_declared(argv, timeout=10)


def test_deps_install_refusals(env):
    runners, root = env["runners"], env["root"]
    # No manifest at all.
    with pytest.raises(CodingError, match="no dependency"):
        runners.deps_install()
    # Bare manifest + lockfile_only -> refusal, nothing executed.
    (root / "requirements.txt").write_text("requests==2.0\n",
                                           encoding="utf-8")
    calls = []
    runners._run = lambda argv, timeout=300, cwd=None: calls.append(argv) \
        or {"argv": argv, "exit_code": 0, "stdout": "", "stderr": "",
            "duration": 0.0, "timed_out": False}
    with pytest.raises(CodingError, match="lockfile_only"):
        runners.deps_install(lockfile_only=True)
    assert calls == []


def test_deps_install_fake_pip_with_hashes(env):
    runners, root = env["runners"], env["root"]
    (root / "requirements.lock").write_text(
        "requests==2.0 --hash=sha256:abc123\n", encoding="utf-8")
    calls = []

    def fake_run(argv, timeout=300, cwd=None):
        calls.append(list(argv))
        return {"argv": list(argv), "exit_code": 0,
                "stdout": "pip==24.0\n", "stderr": "",
                "duration": 0.0, "timed_out": False}

    runners._run = fake_run
    result = runners.deps_install(lockfile_only=True)
    assert result["installed"] is True
    assert "egress" in result["egress_note"]
    assert result["snapshot"]
    install_calls = [c for c in calls if "install" in c]
    assert install_calls and "--require-hashes" in install_calls[0]
    assert any(".venv" in c[0] for c in install_calls)
    assert any("freeze" in c for c in calls)


def test_deps_install_fake_npm_ci(env):
    runners, root = env["runners"], env["root"]
    (root / "package.json").write_text('{"name": "x"}\n', encoding="utf-8")
    (root / "package-lock.json").write_text('{"lockfileVersion": 3}\n',
                                            encoding="utf-8")
    calls = []

    def fake_run(argv, timeout=300, cwd=None):
        calls.append(list(argv))
        return {"argv": list(argv), "exit_code": 0, "stdout": "",
                "stderr": "", "duration": 0.0, "timed_out": False}

    runners._run = fake_run
    if not __import__("shutil").which("npm"):
        with pytest.raises(CodingError, match="npm"):
            runners.deps_install()
    else:
        result = runners.deps_install()
        assert result["actions"][0]["tool"] == "npm"
        assert calls[0][1] == "ci"


def test_venv_create_skip_existing(env):
    runners, root = env["runners"], env["root"]
    venv = root / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    result = runners.venv_create()
    assert result == {"created": False, "exists": True, "path": ".venv",
                      "evidence_id": None}
