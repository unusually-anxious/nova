"""NOVA coding engine: jailed workspaces, exploration, code index.

Phase 2 of v1.2 (repository exploration + coding tools).  Repository
content is untrusted throughout: paths are jailed to the workspace
root, git runs argv-only with a scrubbed environment and hooks
disabled, and file contents are secret-redacted and delimited before
they reach a model.
"""
from .explore import (
    dependencies,
    delimit_untrusted,
    iter_workspace_files,
    outline,
    read_file,
    search_text,
    tree,
)
from .index import CodeIndex
from .workspace import (
    CodingError,
    CodingWorkspace,
    JailError,
    WorkspaceRegistry,
    sanitize_task_id,
)

__all__ = [
    "CodingError",
    "JailError",
    "CodingWorkspace",
    "WorkspaceRegistry",
    "sanitize_task_id",
    "CodeIndex",
    "tree",
    "read_file",
    "search_text",
    "outline",
    "dependencies",
    "iter_workspace_files",
    "delimit_untrusted",
]
