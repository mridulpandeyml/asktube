# Deploying askTube on a VPS with Docker

Stack: **Caddy (automatic HTTPS) → FastAPI backend → Qdrant**, with outbound
calls to YouTube (transcripts) and Google Gemini. Everything runs in Docker
Compose; no host Python needed.

## Requirements

- Ubuntu 22.04/24.04 VPS, **2 vCPU / 4 GB RAM / 20 GB disk** minimum (the image
  includes PyTorch and the embedding model).
- Docker Engine + Compose plugin.
- A domain (e.g. `api.example.com`) whose **A/AAAA record points at the VPS**.
- A real `GEMINI_API_KEY`.

## 1. DNS and firewall

```bash
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw enable
```

Do **not** open 8000 (backend) or 6333 (Qdrant) in the firewall. The backend is
bound to `127.0.0.1` and Qdrant is published on loopback only, so neither is
reachable from the internet even though the containers run on the host.

## 2. Install Docker

```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER"   # log out/in for group changes
docker compose version
```

## 3. Get the code

```bash
sudo mkdir -p /opt/asktube && sudo chown "$USER" /opt/asktube
git clone <your-repo-url> /opt/asktube
cd /opt/asktube
```

Not using git yet? Copy the project instead (excluding `.env`, `venv/`, `dist/`):

```bash
rsync -av --exclude venv --exclude .env --exclude dist ./ user@vps:/opt/asktube/
```

## 4. Configure `.env`

```bash
cp .env.example .env
nano .env
```

Set at least:

```dotenv
GEMINI_API_KEY=...                 # real key, never committed
GEMINI_MODEL=gemini-3.5-flash-lite # or gemini-3.8-flash
DOMAIN=api.example.com
ACME_EMAIL=you@example.com
# Leave QDRANT_PATH empty: compose forces QDRANT_HOST=qdrant.
```

`ALLOWED_ORIGIN` needs no change for the extension: any
`chrome-extension://<32-char-id>` origin is allowed automatically. Add
`https://your-web-frontend` only if you serve a separate web UI.

## 5. Build and start (HTTPS)

```bash
docker compose --profile tls up -d --build
docker compose ps
docker compose logs -f backend
```

The first build installs CPU-only PyTorch and downloads the embedding model
(~2.6 GB image, several minutes). Later builds reuse the cached layers; the
model is baked into the image, so the container needs no model download at
runtime and runs with `HF_HUB_OFFLINE=1`.

Without a domain (local Docker test):

```bash
docker compose up -d --build
curl http://127.0.0.1:8000/api/health
```

## 6. Verify

```bash
curl https://api.example.com/api/health
# {"status":"ok","service":"askTube","version":"0.1.0",
#  "embedding_model":"all-MiniLM-L6-v2","gemini_configured":true}

curl -X POST https://api.example.com/api/videos/ingest \
  -H "Content-Type: application/json" \
  -d '{"video_url":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}'

curl -X POST https://api.example.com/api/ask \
  -H "Content-Type: application/json" \
  -d '{"video_id":"dQw4w9WgXcQ","question":"What is the chorus about?"}'
```

Interactive docs: `https://api.example.com/docs`.

## 7. Operations

```bash
docker compose logs -f backend          # logs
docker compose restart backend          # restart (env unchanged)
docker compose --profile tls up -d --build   # deploy an update
docker compose --profile tls down       # stop (keeps volumes)
docker system df                        # disk usage
```

**After editing `.env`, recreate the backend** (`up -d --force-recreate backend`);
settings are cached at process start.

## 8. Backups

```bash
# Qdrant volume (compose project name is "asktube")
mkdir -p backups
docker run --rm \
  -v asktube_qdrant_data:/data \
  -v "$PWD/backups:/backup" \
  alpine tar czf "/backup/qdrant-$(date +%F).tgz" -C /data .

# The Gemini key lives only in .env - back it up securely.
```

The index is also reproducible: re-ingest videos via
`POST /api/videos/ingest` (idempotent per video).

## 9. Sizing and scaling

- Default: **1 uvicorn worker** (the embedding model and settings are cached per
  process). Qdrant is a separate server, so multiple workers can share it:
  add `command: uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 2`
  to the `backend` service and give the VPS more RAM.
- No GPU is required; `all-MiniLM-L6-v2` is tiny and CPU-friendly.
- If the API is public, add rate limiting at Caddy (e.g. the
  `caddy-ratelimit` plugin) — `/api/ask` triggers Gemini spend.
- YouTube may rate-limit transcript fetches per IP; those surface as typed
  `youtube_blocked` / `youtube_fetch_failed` errors.

## 10. Publish the Chrome extension

```bash
python -m scripts.package_extension --base-url https://api.example.com
# -> dist/asktube-extension-1.0.0.zip
```

Upload that zip in the Chrome Web Store developer console. Listing copy,
privacy policy and screenshots guidance live in `extension/store/`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Caddy returns 502 | Backend unhealthy: `docker compose logs backend`; check `.env` key |
| TLS certificate fails | DNS not propagated, or port 80 blocked |
| `gemini_configured: false` | Placeholder key, or the container wasn't recreated after editing `.env` |
| `503 gemini_overloaded` | Google capacity; retries/fallback handle it, or switch `GEMINI_MODEL` |
| Build runs out of disk | Remove old images (`docker image prune -a`); the image is ~2.6 GB |
| Extension says backend unreachable | Wrong base URL, HTTPS/CORS, or `host_permissions` in the packaged manifest |
