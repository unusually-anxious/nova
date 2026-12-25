# File management, import/export, artifacts

Projects live in `data/files/projects/<id>/`, exports in
`data/files/exports/`, registry/audit in `data/files/registry.json` and
`data/files/audit.jsonl`. Everything is jailed to its project directory
(traversal, absolute paths, and symlink escapes are rejected).

## Using it

- **Dashboard → Files**: create projects (or a FastAPI starter), open/switch
  the active project, browse the explorer, preview and download files,
  upload files, import a ZIP as a new project, search, and export a project
  or folder as a downloadable ZIP. Recent artifacts are listed with download
  buttons. Deleting a project asks for confirmation plus step-up
  re-authentication.
- **Chat**: “create a FastAPI project called My API” generates real files,
  exports a ZIP, and shows a downloadable artifact card in chat.
- **Agent tools** (through the normal tool boundary, approval-gated by risk
  class): `create_project`, `create_directory`, `write_file`, `read_file`,
  `edit_file`, `delete_file` (sensitive), `move_file`, `rename_file`,
  `list_files`, `search_files`, `export_project`.

## Safety limits

- Single file write/read 10 MiB; upload/ZIP import 25 MiB; project storage
  200 MiB; ZIP ≤2,000 entries, ≤100 MiB uncompressed, compression-ratio
  (archive-bomb) check; symlink/absolute/traversal entries rejected before
  anything is extracted.
- Secrets (`.env`, `secrets.json`, `*.pem`/`*.key`, credential-like names),
  caches, `.git`, and virtualenvs are excluded from exports/search and
  refused for read/write/download.
- Writes and exports are atomic (temp + rename); interrupted operations
  never leave partial files or partial ZIPs.
- Imported code is never executed automatically.
- Every file operation is recorded in the audit log
  (`GET /api/files/audit`).

## API

`GET/POST /api/files/projects`, `POST /api/files/projects/{id}/activate`,
`PATCH/DELETE /api/files/projects/{id}` (delete = step-up),
`GET .../tree|file|search|download`, `PUT .../file`,
`POST .../directory|move|export|upload`, `DELETE .../file` (step-up),
`POST /api/files/import-zip`, `GET /api/files/artifacts`,
`GET /api/files/artifacts/{id}/download`. Uploads/imports send the raw file
bytes as the request body with `?filename=` / `?name=` query parameters (no
multipart dependency). All endpoints require the normal dashboard session
(localhost auto-session or token login).
