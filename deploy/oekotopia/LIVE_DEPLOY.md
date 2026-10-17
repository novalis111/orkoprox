# Live-Deploy orkoprox auf oekotopia (llm.true-code.de) — Ist-Stand und Weg

Stand 2026-10-17 (Rollout der Rerank-Kette, Befund `orkoprox-rerank-kette-live-ausrollen-1016`).

## Ist-Layout (gemessen, nicht aus dem Gedaechtnis)

- Stack-Verzeichnis `/srv/stacks/orkoprox/src` ist **kein Git-Repo** (Dateien driften). Compose-Projekt `src`.
- Der Live-Container `src-proxy-1` wird von **`/srv/stacks/orkoprox/src/docker-compose.yml`** verwaltet
  (Label `com.docker.compose.project.config_files`): Port `8091:8091`, Traefik-Labels fuer
  `llm.true-code.de` direkt dort, Image `orkoprox:local` (lokal gebaut, kein Registry-Push).
- `docker-compose.oekotopia.yml` / `docker-compose.cutover.yml` (W2/W4-Cutover) sind **nicht mehr der Live-Weg**
  und der Port 8081 existiert nicht mehr. `ROLLBACK_RUNBOOK.md` beschreibt den historischen Cutover.
- Konfiguration nur ueber `/srv/stacks/orkoprox/src/.env` (600). Rerank-relevant: `RERANKER_ENABLED=false`
  (Default-Kette `embedding_hq,embedding,cross_encoder`, `cross_encoder` wird dann uebersprungen).

## Deploy (Code-Aenderung)

```bash
# 1. Sicherung: Image-Tag + Quellstand
ssh oekotopia 'cd /srv/stacks/orkoprox && docker tag orkoprox:local orkoprox:pre-<slug> \
  && mkdir -p backup-pre-<slug> && tar czf backup-pre-<slug>/src.tgz -C src app scripts pyproject.toml docker-compose.yml .env'
# 2. Quellen syncen (app + scripts + pyproject; NICHT docker-compose.yml/.env ueberschreiben)
rsync -rc --delete --exclude='__pycache__' app/ oekotopia:/srv/stacks/orkoprox/src/app/
rsync -rc --delete --exclude='__pycache__' scripts/ oekotopia:/srv/stacks/orkoprox/src/scripts/
rsync -c pyproject.toml README.md Dockerfile oekotopia:/srv/stacks/orkoprox/src/
# 3. Bauen + Import-Test VOR dem Recreate (Falle: fehlende Datei -> Crash-Loop)
ssh oekotopia 'cd /srv/stacks/orkoprox/src && docker build -t orkoprox:local . \
  && docker run --rm --entrypoint python orkoprox:local -c "import app.main"'
# 4. Nur den proxy neu erzeugen (Redis und Sidecar bleiben unberuehrt)
ssh oekotopia 'cd /srv/stacks/orkoprox/src && docker compose up -d --no-deps --force-recreate proxy'
```

`docker compose up` blockiert ueber SSH bis zum Healthcheck; bei Timeout `docker ps` pruefen, der Container laeuft trotzdem.

## Rollback (< 1 min)

```bash
ssh oekotopia 'cd /srv/stacks/orkoprox/src && docker tag orkoprox:pre-<slug> orkoprox:local \
  && tar xzf ../backup-pre-<slug>/src.tgz .env && docker compose up -d --no-deps --force-recreate proxy'
```

Fuer den Rerank-Rollout 2026-10-17: `<slug>` = `rerank-1016` bzw. Tag `orkoprox:pre-rerank-1016`,
Sicherung `/srv/stacks/orkoprox/backup-pre-rerank-1016/` (enthaelt die alte `.env` mit `RERANKER_ENABLED=true`).
Der alte TEI-Sidecar `src-reranker-1` wurde nur **gestoppt** (`docker stop`, nicht entfernt; Volume
`reranker-models` bleibt). Wiederbeleben: `docker start src-reranker-1` + `RERANKER_ENABLED=true`.

## Verifikation nach dem Deploy

- `docker inspect src-proxy-1 --format '{{.State.Health.Status}}'` = `healthy`
- `https://llm.true-code.de/v1/healthz` (mit Client-Key) = 200
- Rerank: 30 Dokumente x ~480 Tokens, Client-Timeout 4 s, mehrere Queries — Soll: alle 200, p95 < 0,7 s,
  `strategy` = `embedding_hq` (warm) bzw. `embedding` (kalt), nie `cross_encoder`.
- Chat-Aliase `chat` und `reason` je 200.
