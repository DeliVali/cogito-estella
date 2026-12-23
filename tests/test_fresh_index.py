"""The index follows the files: edits, new and deleted files, .gitignore, line numbers and
two folders that hold the same relative name."""
import os
import shutil
import subprocess

import pytest

from cogito_estella import Estella
from cogito_estella.mcp.readers import source_names
from cogito_estella.mcp.server import Tools
from cogito_estella.mcp.store import GraphStore, TextOnlyExtractor

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _write(path, text):
    """Write with a modification time of its own: two writes can share a clock tick."""
    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text, encoding="utf-8")
    if path.stat().st_mtime_ns <= before:
        os.utime(path, ns=(before + 1_000_000, before + 1_000_000))


def _project(tmp_path):
    root = tmp_path / "app"
    _write(root / "config.py", "import os\n\nTIMEOUT_SECONDS = 5\n" + "x = 1  # filler\n" * 200)
    _write(root / "notes.md", "# Notes\n\nThe release is on Friday.\n\n" + "Filler text. " * 300)
    return root


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_an_edit_reaches_the_next_answer(tmp_path):
    root = _project(tmp_path)
    docs = Estella(root)
    assert "TIMEOUT_SECONDS = 5" in docs.ask("timeout seconds")
    _write(root / "config.py", (root / "config.py").read_text().replace("= 5\n", "= 30\n"))
    reply = docs.ask("timeout seconds")
    assert "TIMEOUT_SECONDS = 30" in reply and "TIMEOUT_SECONDS = 5" not in reply


def test_new_and_deleted_files_reach_the_next_answer(tmp_path):
    root = _project(tmp_path)
    docs = Estella(root)
    _write(root / "retry.py", "MAX_RETRIES = 7\n")
    assert "MAX_RETRIES = 7" in docs.ask("max retries")
    (root / "retry.py").unlink()
    assert "MAX_RETRIES" not in docs.ask("max retries")
    assert "retry.py" not in docs.store.docs


def test_a_file_deleted_between_sessions_leaves_the_saved_index(tmp_path):
    root = _project(tmp_path)
    _write(root / "retry.py", "MAX_RETRIES = 7\n")
    Estella(root, save_to=tmp_path / "index")
    (root / "retry.py").unlink()
    docs = Estella(root, save_to=tmp_path / "index")
    assert "MAX_RETRIES" not in docs.ask("max retries")


def test_the_server_tool_refreshes_too(tmp_path):
    root = _project(tmp_path)
    tools = Tools(GraphStore(extractor_factory=TextOnlyExtractor), "compact")
    tools.ingest(str(root))
    _write(root / "config.py", "TIMEOUT_SECONDS = 99\n")
    assert "TIMEOUT_SECONDS = 99" in tools.ask("timeout seconds")


def test_an_unchanged_tree_reads_no_file_again(tmp_path, monkeypatch):
    root = _project(tmp_path)
    (root / "logo.bin").write_bytes(b"\0\1\2" * 100)
    docs = Estella(root)
    docs.store.refresh()                           # the binary file is looked at once
    from cogito_estella.mcp import store
    monkeypatch.setattr(store, "read_file", lambda *a: pytest.fail("read again"))
    monkeypatch.setattr(store, "worth_reading", lambda *a: pytest.fail("opened again"))
    assert docs.store.refresh() == 0


def test_a_missing_folder_does_not_empty_the_index(tmp_path):
    root = _project(tmp_path)
    docs = Estella(root)
    root.rename(tmp_path / "elsewhere")
    assert docs.store.refresh() == 0
    assert "TIMEOUT_SECONDS = 5" in docs.ask("timeout seconds")


def test_raw_text_survives_a_refresh(tmp_path):
    docs = Estella(_project(tmp_path))
    docs.add("The embargo ended in March 1974.", name="memo")
    docs.store.refresh()
    assert "memo" in docs.store.docs


def test_two_folders_with_the_same_file_name_keep_both(tmp_path):
    _write(tmp_path / "api" / "README.md", "The api listens on port 8080.")
    _write(tmp_path / "web" / "README.md", "The web app listens on port 3000.")
    docs = Estella(tmp_path / "api", tmp_path / "web")
    assert set(docs.store.docs) == {"README.md", "web/README.md"}
    reply = docs.ask("which port")
    assert "8080" in reply and "3000" in reply
    assert docs.store.refresh() == 0


def test_code_lines_carry_the_line_of_the_file(tmp_path):
    root = _project(tmp_path)
    reply = Estella(root).ask("timeout seconds")
    assert "  3: TIMEOUT_SECONDS = 5" in reply


def test_converted_formats_carry_no_line_numbers(tmp_path):
    from cogito_estella.mcp.store import _line_numbers
    assert _line_numbers("a.py", "x\n\ny\n", [0, 3]) == [1, 3]
    assert _line_numbers("a.md", "x\n\ny\n", [0, 3]) == []
    assert _line_numbers("a.ipynb", "x\n\ny\n", [0, 3]) == []


@needs_git
def test_gitignored_files_stay_out(tmp_path):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    _write(root / ".gitignore", "secrets.json\ngenerated/\n")
    _write(root / "secrets.json", '{"api_key": "do-not-index"}')
    _write(root / "generated" / "client.py", "GENERATED = True\n")
    names = source_names(root)
    assert "config.py" in names and "secrets.json" not in names
    assert "generated/client.py" not in names
    assert "do-not-index" not in Estella(root).ask("api key")
    assert "secrets.json" in source_names(root, gitignore=False)
    assert "secrets.json" in Estella(root, gitignore=False).store.docs


@needs_git
def test_an_ignored_folder_named_on_purpose_is_indexed(tmp_path):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    _write(root / ".gitignore", "docs/\n")
    _write(root / "docs" / "guide.md", "The guide.")
    assert source_names(root / "docs") == ["guide.md"]


@needs_git
def test_a_nested_repository_is_walked(tmp_path):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    _write(root / "vendor" / "lib.py", "LIB = 1\n")
    _git(root / "vendor", "init", "-q")
    assert "vendor/lib.py" in source_names(root)


@needs_git
def test_a_submodule_that_was_never_checked_out(tmp_path):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    (root / "third_party").mkdir()
    _git(root, "update-index", "--add", "--cacheinfo", f"160000,{'a' * 40},third_party")
    assert source_names(root) == ["config.py", "notes.md"]
