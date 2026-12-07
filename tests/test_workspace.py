from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from qwen_worker_mcp.workspace import WorkspaceSandbox, read_context_files


class WorkspaceSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "src").mkdir()
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
        (self.root / "src" / "app.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a - b\n",
            encoding="utf-8",
        )
        (self.root / "src" / "notes.txt").write_text(
            "alpha\nbeta\nalpha\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_rejects_traversal_absolute_git_and_dash(self) -> None:
        for bad in ("../escape.py", "/etc/passwd", ".git/config", "-flag.py", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    WorkspaceSandbox(self.root, [bad])

    def test_rejects_symlink_escape_for_existing_and_new_files(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            outside_path = Path(outside)
            outside_file = outside_path / "secret.txt"
            outside_file.write_text("secret", encoding="utf-8")

            link_file = self.root / "leak.txt"
            os.symlink(outside_file, link_file)
            with self.assertRaises(ValueError):
                WorkspaceSandbox(self.root, ["leak.txt"])

            link_dir = self.root / "out_dir"
            os.symlink(outside_path, link_dir)
            with self.assertRaises(ValueError):
                WorkspaceSandbox(self.root, ["out_dir/new.txt"])

    def test_edit_file_exact_missing_ambiguous_and_replace_all(self) -> None:
        sb = WorkspaceSandbox(self.root, ["src/app.py", "src/notes.txt"])

        missing = sb.edit_file("src/app.py", "nonexistent", "x")
        self.assertIn("not found", missing)

        ambiguous = sb.edit_file("src/notes.txt", "alpha", "gamma")
        self.assertIn("matched 2 locations", ambiguous)

        replaced_all = sb.edit_file("src/notes.txt", "alpha", "gamma", replace_all=True)
        self.assertIn("2 replacement", replaced_all)
        self.assertEqual(
            (self.root / "src" / "notes.txt").read_text(encoding="utf-8"),
            "gamma\nbeta\ngamma\n",
        )

        edited = sb.edit_file("src/app.py", "return a - b", "return a + b")
        self.assertIn("Edited src/app.py", edited)
        self.assertEqual(
            (self.root / "src" / "app.py").read_text(encoding="utf-8"),
            "def add(a: int, b: int) -> int:\n    return a + b\n",
        )

    def test_write_file_creates_parent_dirs_and_blocks_disallowed(self) -> None:
        sb = WorkspaceSandbox(self.root, ["pkg/sub/new_mod.py"])

        with self.assertRaises(PermissionError):
            sb.write_file("src/app.py", "blocked")

        res = sb.write_file("pkg/sub/new_mod.py", "VALUE = 42\n")
        self.assertIn("Wrote pkg/sub/new_mod.py", res)
        self.assertEqual(
            (self.root / "pkg" / "sub" / "new_mod.py").read_text(encoding="utf-8"),
            "VALUE = 42\n",
        )
        diff = sb.build_unified_diff()
        self.assertIn("+++ b/pkg/sub/new_mod.py", diff)
        self.assertIn("+VALUE = 42", diff)

    def test_dry_run_leaves_disk_untouched(self) -> None:
        orig_app = (self.root / "src" / "app.py").read_text(encoding="utf-8")
        sb = WorkspaceSandbox(
            self.root, ["src/app.py", "src/created.py"], dry_run=True
        )

        sb.edit_file("src/app.py", "return a - b", "return a + b")
        sb.write_file("src/created.py", "X = 1\n")

        self.assertEqual((self.root / "src" / "app.py").read_text(encoding="utf-8"), orig_app)
        self.assertFalse((self.root / "src" / "created.py").exists())
        self.assertIn("return a + b", sb.read_file("src/app.py"))
        self.assertIn("src/created.py", sb.list_files())
        self.assertIn("src/created.py:1: X = 1", sb.search_text("X = 1"))

        diff = sb.build_unified_diff()
        self.assertIn("+    return a + b", diff)
        self.assertIn("+X = 1", diff)

    def test_read_context_files(self) -> None:
        ctx = read_context_files(self.root, ["src/app.py", "missing.py"])
        self.assertIn("### src/app.py", ctx)
        self.assertIn("def add", ctx)
        self.assertIn("(not found", ctx)

    def test_read_file_default_window_and_span_cap(self) -> None:
        big_lines = "\n".join(f"line_{i}" for i in range(1, 321))
        (self.root / "src" / "big.txt").write_text(big_lines + "\n", encoding="utf-8")
        sb = WorkspaceSandbox(self.root, ["src/app.py"])

        default_read, _, s1, e1, total = sb.read_file_with_bounds("src/big.txt")
        self.assertEqual((s1, e1, total), (1, 150, 320))
        self.assertIn("[lines 1-150 of 320]", default_read)

        capped_read, _, s2, e2, _ = sb.read_file_with_bounds(
            "src/big.txt", start_line=1, end_line=320
        )
        self.assertEqual((s2, e2), (1, 250))
        self.assertIn("capped at 250 lines per call", capped_read)

    def test_preload_for_agent_marks_complete_and_truncates_large_context(self) -> None:
        big_ctx = "\n".join(f"ctx_{i}" for i in range(1, 261))
        (self.root / "src" / "huge_ref.h").write_text(big_ctx + "\n", encoding="utf-8")
        sb = WorkspaceSandbox(self.root, ["src/app.py"])

        preloaded, complete = sb.preload_for_agent(["src/huge_ref.h"])
        self.assertIn("src/app.py", complete)
        self.assertNotIn("src/huge_ref.h", complete)
        self.assertIn("### src/app.py [WRITABLE, COMPLETE - do not re-read]", preloaded)
        self.assertIn("### src/huge_ref.h [READ-ONLY, TRUNCATED at line 200 of 260]", preloaded)
        self.assertIn("use search_text to locate symbols", preloaded)


if __name__ == "__main__":
    unittest.main()
