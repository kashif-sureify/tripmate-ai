# tripmate-ai
Trip Planner for travelling agent

## How to run?

1. uv venv --python 3.11
2. source .venv/bin/activate
3. uv pip install -r requirements.txt

## Database (Docker)

Put the Render **External Database URL** in `.env` as `DATABASE_URL=...` (`.env` is gitignored).

- Remote psql shell: `docker compose run --rm psql`
- One-off query: `docker compose run --rm psql -c "SELECT version();"`
- Optional local Postgres (port 5433): `docker compose --profile local up -d db`
