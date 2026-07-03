#!/usr/bin/env bash
# =============================================================================
# create-dbos-db.sh -- create the DBOS system database on first Postgres boot.
#
# Mounted into /docker-entrypoint-initdb.d/ on the db-python service.
# The official Postgres image runs every .sh / .sql file in that directory,
# alphabetically, exactly ONCE: when initializing a brand-new data
# directory. On subsequent container starts the directory is ignored.
# That matches what we want -- create the DBOS database alongside the
# application database, then let DBOS manage its own schema migrations
# from there.
#
# IDEMPOTENCY: "CREATE DATABASE" raises on existing databases, which would
# fail the init step. The script checks pg_database first; absent that
# check, a redeploy that for some reason re-runs init scripts (e.g.,
# someone wiped the volume) would fail noisily without telling you why.
#
# The script runs as the same superuser the official entrypoint creates
# (POSTGRES_USER), so the DBOS database is owned by it -- the same role
# the application uses, which is what DBOS expects: one user, two
# databases (app + system).
# =============================================================================

set -euo pipefail

DBOS_DB_NAME="${DBOS_SYSTEM_DATABASE_NAME:-dbos}"

echo "[create-dbos-db] Ensuring DBOS system database '${DBOS_DB_NAME}' exists..."

# The official entrypoint provides POSTGRES_USER and a working psql via
# the postgres unix socket; -tA gives clean output (no header, no
# alignment) so the test below sees an empty string when absent.
exists="$(
    psql -tA \
        --username "${POSTGRES_USER}" \
        --dbname "${POSTGRES_DB}" \
        --command "SELECT 1 FROM pg_database WHERE datname = '${DBOS_DB_NAME}'"
)"

if [ -z "${exists}" ]; then
    psql \
        --username "${POSTGRES_USER}" \
        --dbname "${POSTGRES_DB}" \
        --command "CREATE DATABASE \"${DBOS_DB_NAME}\""
    echo "[create-dbos-db] Created database '${DBOS_DB_NAME}'."
else
    echo "[create-dbos-db] Database '${DBOS_DB_NAME}' already exists; nothing to do."
fi
