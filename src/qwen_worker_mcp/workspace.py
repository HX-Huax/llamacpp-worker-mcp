from __future__ import annotations

import difflib
import fnmatch
import os
from collections.abc import Sequence
from pathlib import Path

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
    }
)


def _validate_raw_rel_path(rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Path must be a non-empty relative string")
    if "\x00" in rel_path:
        raise ValueError(f"Path contains null byte: {rel_path!r}")
    if rel_path.startswith("-"):
        raise ValueError(f"Path cannot start with '-': {rel_path}")
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute paths are not allowed: {rel_path}")
    if ".." in candidate.parts:
        raise ValueError(f"Parent traversal '..' is not allowed: {rel_path}")
    if ".git" in candidate.parts:
        raise ValueError(f"Access to .git is not allowed: {rel_path}")
    return candidate


def _check_contained(root: Path, candidate_abs: Path, orig_label: str) -> Path:
    if candidate_abs.exists() or candidate_abs.is_symlink():
        resolved = candidate_abs.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Path escapes project directory: {orig_label}")
        return resolved

    # For files that do not exist yet, verify the nearest existing ancestor
    # stays within root (rejecting symlinked parent directories pointing outside).
    probe = candidate_abs.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.resolve().is_relative_to(root):
        raise ValueError(f"Parent path escapes project directory: {orig_label}")

    resolved_parent = candidate_abs.parent.resolve()
    if not resolved_parent.is_relative_to(root):
        raise ValueError(f"Parent path escapes project directory: {orig_label}")
    return resolved_parent / candidate_abs.name


def _format_numbered_lines_bounded(
    text: str,
    start_line: int,
    end_line: int | None,
    *,
    default_window: int = 150,
    max_span: int = 250,
) -> tuple[str, int, int, int]:
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return "(empty file, 0 lines)", 1, 0, 0
    start = max(1, start_line)
    if start > total:
        return f"(start_line {start} exceeds total lines {total})", start, total, total

    requested_end = (
        start + default_window - 1 if end_line is None else max(start, end_line)
    )
    capped_by_span = (requested_end - start + 1) > max_span
    effective_end = min(
        total, start + max_span - 1 if capped_by_span else requested_end
    )
    body = "\n".join(
        f"L{idx:04d}: {lines[idx - 1]}" for idx in range(start, effective_end + 1)
    )
    formatted = f"[lines {start}-{effective_end} of {total}]\n{body}"
    if capped_by_span and effective_end < total:
        formatted += (
            f"\n... [capped at {max_span} lines per call; "
            "use search_text or another read_file range if needed]"
        )
    return formatted, start, effective_end, total


def _format_numbered_lines(
    text: str,
    start_line: int,
    end_line: int | None = None,
) -> str:
    return _format_numbered_lines_bounded(text, start_line, end_line)[0]


def read_context_files(
    project_dir: str | Path,
    files: Sequence[str],
    *,
    char_budget: int = 48_000,
    max_file_bytes: int = 262_144,
) -> str:
    """Read-only helper to load explicit project files safely within a character budget."""
    root = Path(project_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Invalid project directory: {project_dir}")

    sections: list[str] = []
    remaining = char_budget
    for raw_path in files:
        candidate = _validate_raw_rel_path(raw_path)
        resolved = _check_contained(root, root / candidate, raw_path)
        rel_posix = resolved.relative_to(root).as_posix()

        if not resolved.is_file():
            entry = f"### {rel_posix}\n(not found or not a regular file)\n"
        else:
            size = resolved.stat().st_size
            if size > max_file_bytes:
                entry = (
                    f"### {rel_posix}\n"
                    f"(skipped: {size} bytes exceeds max_file_bytes={max_file_bytes})\n"
                )
            else:
                raw_bytes = resolved.read_bytes()
                if b"\x00" in raw_bytes:
                    entry = f"### {rel_posix}\n(skipped binary file)\n"
                else:
                    text = raw_bytes.decode("utf-8", errors="replace")
                    entry = f"### {rel_posix}\n```\n{text}\n```\n"

        if len(entry) > remaining:
            if remaining > 200:
                entry = entry[:remaining] + "\n... [context truncated due to budget]\n"
                sections.append(entry)
            else:
                sections.append(f"### {rel_posix}\n(omitted: context budget reached)\n")
            remaining = 0
        else:
            sections.append(entry)
            remaining -= len(entry)

    return "\n".join(sections)


class WorkspaceSandbox:
    """Bounded workspace sandbox limiting writes to explicit relative files."""

    def __init__(
        self,
        project_dir: str | Path,
        allowed_write_files: Sequence[str],
        *,
        dry_run: bool = False,
        max_file_bytes: int = 262_144,
    ) -> None:
        self.root = Path(project_dir).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Invalid project directory: {project_dir}")

        if not allowed_write_files:
            raise ValueError("Explicit target files are required")

        self.dry_run = dry_run
        self.max_file_bytes = max_file_bytes
        self.allowed_write_paths: list[str] = []
        self._allowed_write_set: set[str] = set()
        self.originals: dict[str, str | None] = {}
        self.overlay: dict[str, str] = {}
        self.modified_files: set[str] = set()

        for raw_file in allowed_write_files:
            rel_posix, resolved = self._resolve_unchecked(raw_file)
            if rel_posix in self._allowed_write_set:
                continue
            self._allowed_write_set.add(rel_posix)
            self.allowed_write_paths.append(rel_posix)
            if resolved.is_file():
                raw_bytes = resolved.read_bytes()
                if b"\x00" in raw_bytes:
                    raise ValueError(f"Target file appears to be binary: {rel_posix}")
                self.originals[rel_posix] = raw_bytes.decode("utf-8", errors="replace")
            elif resolved.exists():
                raise ValueError(f"Target path exists and is not a file: {rel_posix}")
            else:
                self.originals[rel_posix] = None

    def _resolve_unchecked(self, rel_path: str) -> tuple[str, Path]:
        candidate = _validate_raw_rel_path(rel_path)
        resolved = _check_contained(self.root, self.root / candidate, rel_path)
        rel_posix = resolved.relative_to(self.root).as_posix()
        if rel_posix == ".git" or rel_posix.startswith(".git/"):
            raise ValueError(f"Access to .git is not allowed: {rel_path}")
        return rel_posix, resolved

    def _resolve_safe(self, rel_path: str, *, for_write: bool) -> tuple[str, Path]:
        rel_posix, resolved = self._resolve_unchecked(rel_path)
        if for_write and rel_posix not in self._allowed_write_set:
            allowed_list = ", ".join(self.allowed_write_paths)
            raise PermissionError(
                f"Write denied for '{rel_posix}'. Allowed writable files: {allowed_list}"
            )
        return rel_posix, resolved

    def _read_text_internal(self, rel_posix: str, resolved: Path) -> str:
        if rel_posix in self.overlay:
            return self.overlay[rel_posix]
        if not resolved.is_file():
            raise FileNotFoundError(f"File not found: {rel_posix}")
        size = resolved.stat().st_size
        if size > self.max_file_bytes:
            raise ValueError(
                f"File '{rel_posix}' is {size} bytes (limit {self.max_file_bytes})"
            )
        raw_bytes = resolved.read_bytes()
        if b"\x00" in raw_bytes:
            raise ValueError(f"Cannot read binary file: {rel_posix}")
        return raw_bytes.decode("utf-8", errors="replace")

    def resolve_rel_path(self, rel_path: str) -> str:
        """Validate and canonicalize a relative path inside the project root."""
        rel_posix, _ = self._resolve_safe(rel_path, for_write=False)
        return rel_posix

    def read_file_with_bounds(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> tuple[str, str, int, int, int]:
        """Read a bounded line range and return (output, rel_posix, start, end, total_lines)."""
        rel_posix, resolved = self._resolve_safe(path, for_write=False)
        text = self._read_text_internal(rel_posix, resolved)
        formatted, actual_start, actual_end, total = _format_numbered_lines_bounded(
            text, start_line, end_line
        )
        return (
            f"File: {rel_posix}\n{formatted}",
            rel_posix,
            actual_start,
            actual_end,
            total,
        )

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        """Read a bounded line range from a file inside the project directory."""
        return self.read_file_with_bounds(
            path, start_line=start_line, end_line=end_line
        )[0]

    def list_files(
        self,
        subdir: str = ".",
        pattern: str = "*",
        max_entries: int = 200,
    ) -> str:
        """List files under a subdirectory inside the project directory."""
        if subdir in ("", "."):
            base_dir = self.root
        else:
            _, base_dir = self._resolve_safe(subdir, for_write=False)
            if not base_dir.is_dir():
                return f"Error: '{subdir}' is not a directory"

        matched: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(base_dir, followlinks=False):
            dirnames[:] = sorted(
                d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".git")
            )
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                try:
                    resolved = full.resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(self.root):
                    continue
                rel_posix = resolved.relative_to(self.root).as_posix()
                if fnmatch.fnmatch(fname, pattern) or fnmatch.fnmatch(rel_posix, pattern):
                    matched.add(rel_posix)

        # Include virtual files created in dry_run mode
        base_rel = "" if base_dir == self.root else base_dir.relative_to(self.root).as_posix()
        for rel_posix in self.overlay:
            if base_rel and not (
                rel_posix == base_rel or rel_posix.startswith(f"{base_rel}/")
            ):
                continue
            fname = Path(rel_posix).name
            if fnmatch.fnmatch(fname, pattern) or fnmatch.fnmatch(rel_posix, pattern):
                matched.add(rel_posix)

        sorted_files = sorted(matched)
        if not sorted_files:
            return f"No files matched pattern '{pattern}' under '{subdir}'."
        truncated = len(sorted_files) > max_entries
        shown = sorted_files[:max_entries]
        out = "\n".join(shown)
        if truncated:
            out += f"\n... ({len(sorted_files) - max_entries} more files omitted)"
        return out

    def search_text(
        self,
        query: str,
        subdir: str = ".",
        max_matches: int = 50,
    ) -> str:
        """Search for a literal text query across files inside the project directory."""
        if not query:
            return "Error: search query must be non-empty"

        if subdir in ("", "."):
            base_dir = self.root
        else:
            _, base_dir = self._resolve_safe(subdir, for_write=False)
            if not base_dir.is_dir():
                return f"Error: '{subdir}' is not a directory"

        matches: list[str] = []
        seen_rel: set[str] = set()

        def _scan_text(rel_posix: str, text: str) -> None:
            for line_no, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    matches.append(f"{rel_posix}:{line_no}: {line[:240]}")
                    if len(matches) >= max_matches:
                        return

        # Scan overlay files first so dry-run edits are reflected accurately
        base_rel = "" if base_dir == self.root else base_dir.relative_to(self.root).as_posix()
        for rel_posix, text in sorted(self.overlay.items()):
            if base_rel and not (
                rel_posix == base_rel or rel_posix.startswith(f"{base_rel}/")
            ):
                continue
            seen_rel.add(rel_posix)
            _scan_text(rel_posix, text)
            if len(matches) >= max_matches:
                break

        if len(matches) < max_matches:
            for dirpath, dirnames, filenames in os.walk(base_dir, followlinks=False):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".git")
                )
                for fname in sorted(filenames):
                    full = Path(dirpath) / fname
                    try:
                        resolved = full.resolve()
                    except OSError:
                        continue
                    if not resolved.is_relative_to(self.root):
                        continue
                    rel_posix = resolved.relative_to(self.root).as_posix()
                    if rel_posix in seen_rel:
                        continue
                    try:
                        if resolved.stat().st_size > self.max_file_bytes:
                            continue
                        raw_bytes = resolved.read_bytes()
                    except OSError:
                        continue
                    if b"\x00" in raw_bytes:
                        continue
                    text = raw_bytes.decode("utf-8", errors="replace")
                    _scan_text(rel_posix, text)
                    if len(matches) >= max_matches:
                        break
                if len(matches) >= max_matches:
                    break

        if not matches:
            return f"No matches found for {query!r} under '{subdir}'."
        suffix = f"\n... (capped at {max_matches} matches)" if len(matches) >= max_matches else ""
        return "\n".join(matches) + suffix

    def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        """Apply a targeted string replacement to an allowed writable file."""
        if not old_text:
            return "Error: old_text must be non-empty"
        if "\x00" in new_text:
            return "Error: new_text contains null bytes"

        rel_posix, resolved = self._resolve_safe(path, for_write=True)
        try:
            current = self._read_text_internal(rel_posix, resolved)
        except FileNotFoundError:
            return (
                f"Error: '{rel_posix}' does not exist yet. "
                "Use write_file to create a new allowed file."
            )

        count = current.count(old_text)
        if count == 0:
            return (
                f"Error: old_text not found in '{rel_posix}'. "
                "Call read_file first to inspect the exact file contents."
            )
        if count > 1 and not replace_all:
            return (
                f"Error: old_text matched {count} locations in '{rel_posix}'. "
                "Include more surrounding lines to make it unique or set replace_all=true."
            )

        updated = (
            current.replace(old_text, new_text)
            if replace_all
            else current.replace(old_text, new_text, 1)
        )

        if self.dry_run:
            self.overlay[rel_posix] = updated
        else:
            resolved.write_text(updated, encoding="utf-8")
        self.modified_files.add(rel_posix)

        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_posix}",
                tofile=f"b/{rel_posix}",
                n=2,
            )
        )
        mode_note = " (dry-run)" if self.dry_run else ""
        return f"Edited {rel_posix}{mode_note} ({count if replace_all else 1} replacement):\n{diff}"

    def write_file(self, path: str, content: str) -> str:
        """Write full content to an allowed writable file (creating parent dirs if needed)."""
        if "\x00" in content:
            return "Error: content contains null bytes"

        rel_posix, resolved = self._resolve_safe(path, for_write=True)
        if self.dry_run:
            self.overlay[rel_posix] = content
        else:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content, encoding="utf-8")
        self.modified_files.add(rel_posix)

        lines = len(content.splitlines())
        mode_note = " (dry-run)" if self.dry_run else ""
        return f"Wrote {rel_posix}{mode_note} ({lines} lines, {len(content.encode('utf-8'))} bytes)."

    def preload_for_agent(
        self,
        context_files: Sequence[str] = (),
        *,
        target_char_budget: int = 16_000,
        context_char_budget: int = 12_000,
        max_context_lines: int = 200,
    ) -> tuple[str, set[str]]:
        """Preload writable and read-only files separately and return complete file set."""
        blocks: list[str] = []
        complete_files: set[str] = set()
        seen: set[str] = set()

        def _preload_group(
            paths: Sequence[str],
            *,
            char_budget: int,
            max_lines: int,
            role_label: str,
        ) -> None:
            remaining = char_budget
            for raw_path in paths:
                try:
                    rel_posix, resolved = self._resolve_safe(raw_path, for_write=False)
                except ValueError as exc:
                    blocks.append(f"### {raw_path}\n(invalid path: {exc})\n")
                    continue

                if rel_posix in seen:
                    continue
                seen.add(rel_posix)

                try:
                    text = self._read_text_internal(rel_posix, resolved)
                except FileNotFoundError:
                    blocks.append(
                        f"### {rel_posix} [{role_label}, NEW FILE]\n"
                        "[does not exist yet; create with write_file]\n"
                    )
                    continue
                except ValueError as exc:
                    blocks.append(f"### {rel_posix} [{role_label}]\n({exc})\n")
                    continue

                lines = text.splitlines()
                total_lines = len(lines)
                if total_lines == 0:
                    blocks.append(
                        f"### {rel_posix} [{role_label}, COMPLETE - do not re-read]\n"
                        "(empty file, 0 lines)\n"
                    )
                    complete_files.add(rel_posix)
                    continue

                shown_end = min(total_lines, max_lines)
                numbered, _, _, _ = _format_numbered_lines_bounded(
                    text,
                    1,
                    shown_end,
                    default_window=max_lines,
                    max_span=max_lines,
                )
                truncated_by_lines = shown_end < total_lines

                if truncated_by_lines:
                    header = (
                        f"### {rel_posix} [{role_label}, TRUNCATED at line {shown_end} of {total_lines}]"
                    )
                    tail_note = (
                        f"\n[truncated at line {shown_end} of {total_lines}; "
                        "use search_text to locate symbols instead of paging sequentially]"
                    )
                else:
                    header = (
                        f"### {rel_posix} [{role_label}, COMPLETE - do not re-read]"
                    )
                    tail_note = ""

                block = f"{header}\n```\n{numbered}\n```{tail_note}\n"
                if len(block) > remaining:
                    if remaining > 300:
                        blocks.append(
                            f"### {rel_posix} [{role_label}, TRUNCATED - {total_lines} lines total]\n"
                            + block[len(header) + 1 : remaining]
                            + "\n... [truncated due to budget; use search_text to locate symbols]\n"
                        )
                    else:
                        blocks.append(
                            f"### {rel_posix} [{role_label}, OMITTED - {total_lines} lines total]\n"
                            "(omitted from initial prompt due to budget; use search_text or targeted read_file)\n"
                        )
                    remaining = 0
                else:
                    blocks.append(block)
                    remaining -= len(block)
                    if not truncated_by_lines:
                        complete_files.add(rel_posix)

        _preload_group(
            self.allowed_write_paths,
            char_budget=target_char_budget,
            max_lines=400,
            role_label="WRITABLE",
        )
        _preload_group(
            context_files,
            char_budget=context_char_budget,
            max_lines=max_context_lines,
            role_label="READ-ONLY",
        )
        return "\n".join(blocks), complete_files

    def preload_context(
        self,
        paths: Sequence[str],
        char_budget: int = 24_000,
    ) -> str:
        """Preload numbered file snippets for initial worker context."""
        blocks: list[str] = []
        remaining = char_budget
        seen: set[str] = set()

        for raw_path in paths:
            try:
                rel_posix, resolved = self._resolve_safe(raw_path, for_write=False)
            except ValueError as exc:
                blocks.append(f"### {raw_path}\n(invalid path: {exc})\n")
                continue

            if rel_posix in seen:
                continue
            seen.add(rel_posix)

            try:
                text = self._read_text_internal(rel_posix, resolved)
            except FileNotFoundError:
                blocks.append(f"### {rel_posix}\n[new file - does not exist yet]\n")
                continue
            except ValueError as exc:
                blocks.append(f"### {rel_posix}\n({exc})\n")
                continue

            numbered = _format_numbered_lines(text, 1, 250)
            block = f"### {rel_posix}\n```\n{numbered}\n```\n"
            if len(block) > remaining:
                if remaining > 250:
                    blocks.append(
                        block[:remaining]
                        + "\n... [truncated; use read_file for remaining lines]\n"
                    )
                else:
                    blocks.append(
                        f"### {rel_posix}\n(omitted from initial prompt due to budget; call read_file)\n"
                    )
                remaining = 0
            else:
                blocks.append(block)
                remaining -= len(block)

        return "\n".join(blocks)

    def get_current_content(self, rel_posix: str) -> str | None:
        """Return current content (from overlay or disk) for a modified or tracked file."""
        if rel_posix in self.overlay:
            return self.overlay[rel_posix]
        target = (self.root / rel_posix).resolve()
        if not target.is_relative_to(self.root) or not target.is_file():
            return None
        return target.read_text(encoding="utf-8", errors="replace")

    def changed_files(self) -> list[str]:
        """Return sorted list of allowed files whose content changed vs original snapshot."""
        changed: list[str] = []
        for rel_posix in sorted(self.modified_files):
            orig = self.originals.get(rel_posix)
            curr = self.get_current_content(rel_posix)
            if orig != curr:
                changed.append(rel_posix)
        return changed

    def build_unified_diff(self, max_chars: int = 24_000) -> str:
        """Compute unified diff across all changed files."""
        chunks: list[str] = []
        for rel_posix in self.changed_files():
            orig = self.originals.get(rel_posix)
            curr = self.get_current_content(rel_posix)
            from_lines = [] if orig is None else orig.splitlines(keepends=True)
            to_lines = [] if curr is None else curr.splitlines(keepends=True)
            from_name = "/dev/null" if orig is None else f"a/{rel_posix}"
            to_name = "/dev/null" if curr is None else f"b/{rel_posix}"
            diff_text = "".join(
                difflib.unified_diff(
                    from_lines,
                    to_lines,
                    fromfile=from_name,
                    tofile=to_name,
                    n=3,
                )
            )
            if diff_text:
                chunks.append(diff_text)

        full_diff = "\n".join(chunks).strip()
        if not full_diff:
            return "(no changes)"
        if len(full_diff) > max_chars:
            return (
                full_diff[:max_chars]
                + f"\n... [diff truncated at {max_chars} chars; inspect files on disk]"
            )
        return full_diff
