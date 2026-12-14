# Deploying RAPHI

Target: Fly.io (Docker + persistent volume, HTTPS by default). About 15 minutes.

## What the container enforces
- People sign in with Clerk only. The page sends its Clerk session token once to `/api/auth/clerk`, which checks the signature (instance JWKS), issuer, expiry and that `azp` is this site, then sets RAPHI's own session cookie. Role and tenant come from server config, never the token. Scripts and the MCP bridge use `RAPHI_API_KEY`.
- Session in an HttpOnly, Secure, SameSite=Strict cookie. Cookie writes need same-origin.
- No API docs or route map (`RAPHI_ENABLE_DOCS` unset).
- Runs as a non-root user. The image holds no data, `.env`, `settings.json` or keys (`.dockerignore`).
- Research runs (`/api/agentic/query` and `/stream`) are limited per signed-in account, or per client IP when signed out (taken from Fly's `Fly-Client-IP`): `RAPHI_RESEARCH_RATE_LIMIT_PER_MINUTE`, default 5. At most `RAPHI_MAX_CONCURRENT_RUNS` run at once, default 3; extra requests get 503 / a "busy" message. Limits are kept in memory, which is fine for the single machine this volume allows; they reset on restart. Set either with `fly secrets set` or in `[env]` in `fly.toml`.
- `/app/data` is a volume: SEC data and the citation index.

## 1. One-time setup (your Mac)
```bash
brew install flyctl
fly auth login
fly apps create raphi-research          # or edit `app` in fly.toml first
fly volumes create raphi_data --region dfw --size 20
```

## 2. Clerk (sign-in)
1. Create an application at https://dashboard.clerk.com and pick the sign-in methods you want.
2. Stop strangers signing up: in the dashboard, set sign-up to restricted (allowlist or invitations), and/or set `RAPHI_CLERK_ALLOWED_USERS` below.
3. Use a **production** instance for Fly. It needs your own domain (Clerk's production instances don't run on `*.fly.dev`); point the domain at Fly with `fly certs add`. A development instance (`pk_test_…`) is fine for localhost.
4. Copy the **publishable key** (`pk_live_…` / `pk_test_…`). RAPHI does not need `CLERK_SECRET_KEY`.

## 3. Secrets (never in the image)
```bash
fly secrets set \
  ANTHROPIC_API_KEY="$(grep ^ANTHROPIC_API_KEY= .env | cut -d= -f2-)" \
  RAPHI_API_KEY="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  RAPHI_SESSION_SECRET="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  RAPHI_INTERNAL_TOKEN="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  CLERK_PUBLISHABLE_KEY="pk_live_…" \
  RAPHI_CLERK_ALLOWED_USERS="you@yourmail.com" \
  RAPHI_IDP_ADMIN_SUBJECTS="you@yourmail.com"
```
`RAPHI_CLERK_ALLOWED_USERS` and `RAPHI_IDP_ADMIN_SUBJECTS` take emails or Clerk user ids (`user_…`), comma-separated. Clerk's session token carries only the user id unless you add an email claim: in the dashboard, Sessions → Customize session token, add `{"email": "{{user.primary_email_address}}"}`. If your site has more than one origin, list them in `RAPHI_CLERK_AUTHORIZED_PARTIES` (by default only the origin the request came to is accepted).
Firecrawl stays off unless you also set `RAPHI_FIRECRAWL=1` and `FIRECRAWL_API_KEY`.

## 4. Deploy
```bash
fly deploy
```

## 5. Data (trimmed: latest 4 quarters + indexes)
```bash
tar czf /tmp/raphi-data.tgz -C data 2025q4 2026q1 2026q2 2026q3 citation_index.sqlite
fly ssh sftp shell        # then: put /tmp/raphi-data.tgz /app/data/raphi-data.tgz
fly ssh console -C "sh -c 'cd /app/data && tar xzf raphi-data.tgz && rm raphi-data.tgz'"
```

## 6. Smoke test
```bash
URL=https://raphi-research.fly.dev
curl -s -o /dev/null -w '%{http_code}\n' $URL/api/health        # 200
curl -s -o /dev/null -w '%{http_code}\n' $URL/docs              # 401/404
curl -s -o /dev/null -w '%{http_code}\n' $URL/api/auth/me       # 401
```
Then open `$URL`, sign in with Clerk, and ask a question (the voice console at `$URL/console` uses the same session).

## Local, same rules as production
```bash
CLERK_PUBLISHABLE_KEY=pk_test_… uvicorn backend.raphi_server:app --port 9999
```
Open http://localhost:9999 (use `localhost`, the origin your Clerk development instance allows).
