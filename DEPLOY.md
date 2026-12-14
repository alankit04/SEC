# Deploying RAPHI

Target: Fly.io (Docker + persistent volume, HTTPS by default). About 15 minutes.

## What the container enforces
- No email-only sign-in. `RAPHI_REQUIRE_USER_STORE=1`: every user has their own access code.
- Session in an HttpOnly, Secure, SameSite=Strict cookie. Cookie writes need same-origin.
- No API docs or route map (`RAPHI_ENABLE_DOCS` unset).
- Runs as a non-root user. The image holds no data, `.env`, `settings.json` or keys (`.dockerignore`).
- `/app/data` is a volume: SEC data, citation index, and the user store (`/app/data/.secrets/raphi_users.json`).

## 1. One-time setup (your Mac)
```bash
brew install flyctl
fly auth login
fly apps create raphi-research          # or edit `app` in fly.toml first
fly volumes create raphi_data --region dfw --size 20
```

## 2. Secrets (never in the image)
```bash
fly secrets set \
  ANTHROPIC_API_KEY="$(grep ^ANTHROPIC_API_KEY= .env | cut -d= -f2-)" \
  RAPHI_API_KEY="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  RAPHI_SESSION_SECRET="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  RAPHI_INTERNAL_TOKEN="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')"
```
Firecrawl stays off unless you also set `RAPHI_FIRECRAWL=1` and `FIRECRAWL_API_KEY`.

## 3. Deploy
```bash
fly deploy
```

## 4. Data (trimmed: latest 4 quarters + indexes)
```bash
tar czf /tmp/raphi-data.tgz -C data 2025q4 2026q1 2026q2 2026q3 citation_index.sqlite
fly ssh sftp shell        # then: put /tmp/raphi-data.tgz /app/data/raphi-data.tgz
fly ssh console -C "sh -c 'cd /app/data && tar xzf raphi-data.tgz && rm raphi-data.tgz'"
```

## 5. Create users (codes print once; only scrypt hashes are stored)
```bash
fly ssh console -C "python scripts/raphi_user.py add you@yourmail.com --role admin"
fly ssh console -C "python scripts/raphi_user.py add analyst@fund.com --role analyst"
```

## 6. Smoke test
```bash
URL=https://raphi-research.fly.dev
curl -s -o /dev/null -w '%{http_code}\n' $URL/api/health        # 200
curl -s -o /dev/null -w '%{http_code}\n' $URL/docs              # 401/404
curl -s -o /dev/null -w '%{http_code}\n' $URL/api/auth/me       # 401
```
Then open `$URL/console`, sign in with your code, and ask a question.

## Local, same rules as production
```bash
python scripts/raphi_user.py add you@yourmail.com --role admin
RAPHI_REQUIRE_USER_STORE=1 uvicorn backend.raphi_server:app --port 9999
```
Open http://127.0.0.1:9999/console.
