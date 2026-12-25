"""Dashboard routes for file management / import / export / artifacts.

Auth semantics stay single-sourced in ``nova.dashboard``: the session,
authorization, and step-up dependencies are injected, exactly like the dev
dashboard.  Destructive operations (delete project/file) require step-up.
Uploads use a raw request body (no multipart dependency) with the filename
in the query string; the body-size middleware allows a larger cap only on
these paths.
"""

from __future__ import annotations

import re

from fastapi import Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from nova.files import FileError, MAX_UPLOAD_BYTES

_FASTAPI_INTENT = re.compile(
    r"\b(create|generate|build|make)\b.*?\bfastapi\b.*?\b(project|app|api)\b"
    r"(?:\s+(?:called|named)\s+([A-Za-z0-9 ._-]{1,60}))?",
    re.IGNORECASE)


class ProjectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    template: str | None = Field(default=None, max_length=32)


class RenameBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)


class WriteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=512)
    content: str = Field(max_length=2_000_000)
    overwrite: bool = False


class PathBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=512)


class MoveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1, max_length=512)
    destination: str = Field(min_length=1, max_length=512)
    overwrite: bool = False


def maybe_generate_from_chat(core, message: str) -> dict | None:
    """Deterministic chat integration: an explicit 'create a FastAPI
    project called X' request generates real files and returns an artifact
    card payload.  Anything else returns None (normal chat)."""
    match = _FASTAPI_INTENT.search(message or "")
    if not match:
        return None
    name = (match.group(3) or "FastAPI Project").strip(" .") or "FastAPI Project"
    result = core.files.generate_fastapi_project(name)
    export = core.files.export_zip(result["project"]["id"])
    return {"project": result["project"], "files": result["files"],
            "complete": result["complete"], "artifact": export}


def register_file_routes(app, *, get_actor, get_core, get_auth,
                         stepup_header, emergency_active) -> None:
    def mgr(core):
        return core.files

    def guard(fn):
        try:
            return fn()
        except FileError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/files/projects")
    async def list_projects(actor: dict = Depends(get_actor),
                            core=Depends(get_core)):
        return {"projects": mgr(core).list_projects(),
                "active": mgr(core).active_project()}

    @app.post("/api/files/projects")
    async def create_project(body: ProjectBody, request: Request,
                             actor: dict = Depends(get_actor),
                             core=Depends(get_core),
                             auth=Depends(get_auth)):
        auth.check("POST", "files/projects", actor)
        if body.template == "fastapi":
            result = guard(lambda: mgr(core).generate_fastapi_project(body.name))
            export = guard(lambda: mgr(core).export_zip(
                result["project"]["id"]))
            return {**result, "artifact": export}
        return guard(lambda: mgr(core).create_project(body.name))

    @app.post("/api/files/projects/{project_id}/activate")
    async def activate(project_id: str, actor: dict = Depends(get_actor),
                       core=Depends(get_core), auth=Depends(get_auth)):
        auth.check("POST", f"files/projects/{project_id}/activate", actor)
        return guard(lambda: mgr(core).set_active(project_id))

    @app.patch("/api/files/projects/{project_id}")
    async def rename(project_id: str, body: RenameBody,
                     actor: dict = Depends(get_actor), core=Depends(get_core),
                     auth=Depends(get_auth)):
        auth.check("PATCH", f"files/projects/{project_id}", actor)
        return guard(lambda: mgr(core).rename_project(project_id, body.name))

    @app.delete("/api/files/projects/{project_id}")
    async def delete_project(project_id: str, request: Request,
                             actor: dict = Depends(get_actor),
                             core=Depends(get_core), auth=Depends(get_auth)):
        # Destructive: step-up bound to exact params.
        auth.check("DELETE", f"files/projects/{project_id}", actor,
                   stepup_header(request), force_sensitive=True,
                   params={"project_id": project_id})
        return guard(lambda: mgr(core).delete_project(project_id, confirm=True))

    @app.get("/api/files/projects/{project_id}/tree")
    async def tree(project_id: str, path: str = Query(default="."),
                   actor: dict = Depends(get_actor), core=Depends(get_core)):
        return guard(lambda: mgr(core).list_files(project_id, path))

    @app.get("/api/files/projects/{project_id}/file")
    async def read_file(project_id: str, path: str = Query(...),
                        actor: dict = Depends(get_actor),
                        core=Depends(get_core)):
        return guard(lambda: mgr(core).read_file(project_id, path))

    @app.put("/api/files/projects/{project_id}/file")
    async def write_file(project_id: str, body: WriteBody,
                         actor: dict = Depends(get_actor),
                         core=Depends(get_core), auth=Depends(get_auth)):
        auth.check("PUT", f"files/projects/{project_id}/file", actor)
        return guard(lambda: mgr(core).write_file(
            project_id, body.path, body.content, overwrite=body.overwrite))

    @app.post("/api/files/projects/{project_id}/directory")
    async def create_dir(project_id: str, body: PathBody,
                         actor: dict = Depends(get_actor),
                         core=Depends(get_core), auth=Depends(get_auth)):
        auth.check("POST", f"files/projects/{project_id}/directory", actor)
        return guard(lambda: mgr(core).create_directory(project_id, body.path))

    @app.post("/api/files/projects/{project_id}/move")
    async def move(project_id: str, body: MoveBody,
                   actor: dict = Depends(get_actor), core=Depends(get_core),
                   auth=Depends(get_auth)):
        auth.check("POST", f"files/projects/{project_id}/move", actor)
        return guard(lambda: mgr(core).move_file(
            project_id, body.source, body.destination,
            overwrite=body.overwrite))

    @app.delete("/api/files/projects/{project_id}/file")
    async def delete_file(project_id: str, request: Request,
                          path: str = Query(...),
                          actor: dict = Depends(get_actor),
                          core=Depends(get_core), auth=Depends(get_auth)):
        auth.check("DELETE", f"files/projects/{project_id}/file", actor,
                   stepup_header(request), force_sensitive=True,
                   params={"project_id": project_id, "path": path})
        return guard(lambda: mgr(core).delete_file(
            project_id, path, confirm=True))

    @app.get("/api/files/projects/{project_id}/search")
    async def search(project_id: str, q: str = Query(..., max_length=200),
                     actor: dict = Depends(get_actor), core=Depends(get_core)):
        return guard(lambda: mgr(core).search_files(project_id, q))

    @app.get("/api/files/projects/{project_id}/download")
    async def download(project_id: str, path: str = Query(...),
                       actor: dict = Depends(get_actor),
                       core=Depends(get_core)):
        target, name = guard(lambda: mgr(core).download_path(project_id, path))
        return FileResponse(target, filename=name)

    @app.post("/api/files/projects/{project_id}/export")
    async def export(project_id: str, body: PathBody | None = None,
                     actor: dict = Depends(get_actor), core=Depends(get_core),
                     auth=Depends(get_auth)):
        auth.check("POST", f"files/projects/{project_id}/export", actor)
        return guard(lambda: mgr(core).export_zip(
            project_id, body.path if body else "."))

    @app.post("/api/files/projects/{project_id}/upload")
    async def upload(project_id: str, request: Request,
                     filename: str = Query(..., max_length=255),
                     dest_dir: str = Query(default="."),
                     actor: dict = Depends(get_actor), core=Depends(get_core),
                     auth=Depends(get_auth)):
        auth.check("POST", f"files/projects/{project_id}/upload", actor)
        data = await request.body()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "upload too large")
        return guard(lambda: mgr(core).import_file(
            project_id, filename, data, dest_dir=dest_dir))

    @app.post("/api/files/import-zip")
    async def import_zip(request: Request,
                         name: str | None = Query(default=None, max_length=80),
                         actor: dict = Depends(get_actor),
                         core=Depends(get_core), auth=Depends(get_auth)):
        auth.check("POST", "files/import-zip", actor)
        data = await request.body()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "archive too large")
        return guard(lambda: mgr(core).import_zip(data, name=name))

    @app.get("/api/files/artifacts")
    async def artifacts(actor: dict = Depends(get_actor),
                        core=Depends(get_core)):
        return {"artifacts": mgr(core).list_artifacts()}

    @app.get("/api/files/artifacts/{artifact_id}/download")
    async def artifact_download(artifact_id: str,
                                actor: dict = Depends(get_actor),
                                core=Depends(get_core)):
        target, name = guard(lambda: mgr(core).artifact_path(artifact_id))
        return FileResponse(target, filename=name)

    @app.get("/api/files/audit")
    async def audit(actor: dict = Depends(get_actor), core=Depends(get_core)):
        return {"entries": mgr(core).audit_log()}
