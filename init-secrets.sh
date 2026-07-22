#!/usr/bin/env bash
# =============================================================================
# init-secrets.sh - one-time creation of the ./.secrets/ files.
#
# Run ONCE, from the directory holding docker-compose.yml:
#     bash init-secrets.sh
#
# Existing secret files are NOT overwritten - safe to re-run.
#
# File names MUST match the `secrets:` block in docker-compose.yml. Each
# is mounted at /run/secrets/<name>. The python service additionally
# expects the file basenames to match its lower-cased settings fields.
#
# `printf '%s'` writes the value with NO trailing newline and NO BOM -
# important: a stray \r or \n becomes part of a password.
# =============================================================================
cd "$(dirname "$0")"
set -euo pipefail

SECRETS_DIR="./.secrets"
mkdir -p "$SECRETS_DIR"
chmod 700 "$SECRETS_DIR"

# write_secret <filename> <value>
write_secret() {
  local path="$SECRETS_DIR/$1"
  if [[ -f "$path" ]]; then
    echo "  skip   $1  (already exists - not overwritten)"
  else
    printf '%s' "$2" > "$path"
    chmod 600 "$path"
    echo "  create $1"
  fi
}

echo "Initialising secrets in $SECRETS_DIR ..."

# --- Provisory local-dev password (must match .env references) ---------------
write_secret "python_db_password" "rag_secure_pass"

# Neo4j needs the password in TWO formats for TWO consumers:
#   - the Neo4j server container reads NEO4J_AUTH_FILE, which requires
#     `user/password` form           -> .secrets/neo4j_auth
#   - the Python app reads it via pydantic-settings secrets_dir, where
#     the file basename must equal the settings field `neo4j_password`,
#     and the field holds the bare password -> .secrets/neo4j_password
# Same password, two interfaces - not duplication-as-debt.
write_secret "neo4j_auth"     "neo4j/neo4j_secure_pass"
write_secret "neo4j_password" "neo4j_secure_pass"

# --- Secrets to fill ---------------------------------------
# HF_TOKEN: from hugging face
# OPENAI_API_KEY: placeholder.
write_secret "hf_token"       "REPLACE_ME_with_huggingface_token"
write_secret "openai_api_key" "UNUSED_placeholder_until_openai_is_added"

# AWS Bedrock (optional). Written as empty files so a deployer without
# AWS keys still gets a clean stack up: the composition root sees
# empty (falsy) credentials, builds no BedrockConfig, and only the
# Ollama generator is reachable. Populate the two files after
# generating an IAM user access key in the AWS console; the Bedrock
# generator then becomes reachable on the next process restart.
write_secret "aws_access_key_id"     ""
write_secret "aws_secret_access_key" ""

echo ""
echo "Done."
echo "  -> Edit  $SECRETS_DIR/hf_token  with your real HuggingFace token."
echo "  -> Optional: to enable AWS Bedrock, populate"
echo "     $SECRETS_DIR/aws_access_key_id and $SECRETS_DIR/aws_secret_access_key"
echo "     with the values from an AWS IAM user access key."
echo ""
echo "If you ever CHANGE a DB password, editing the secret is not enough -"
echo "Postgres only reads it when first initialising an empty volume. Run"
echo "'docker compose down -v' to drop the volume so it re-initialises."