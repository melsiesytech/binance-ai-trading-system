#!/bin/sh
# Create or complete .env from .env.example without touching values you already have.
# Twin of scripts/init_env.ps1 (Windows); same rules:
# - No .env yet: copies .env.example to .env (readable by you only).
# - Every variable in .env.example that .env lacks is appended.
# - A secret that is missing or empty gets a random value of letters and digits.
# - A value that is already set is never changed. Values are never printed.
# Usage: sh scripts/init_env.sh [project-root]
set -eu
ROOT=${1:-$(cd "$(dirname "$0")/.." && pwd)}
EXAMPLE="$ROOT/.env.example"
ENV_FILE="$ROOT/.env"
[ -f "$EXAMPLE" ] || { echo ".env.example not found in $ROOT" >&2; exit 1; }

# INBOX_GITHUB_TOKEN (D-66) is known but not a secret to generate: it stays empty until the
# owner pastes the GitHub token, so it is deliberately absent from this list (length 0).
secret_length() {
  case "$1" in
    POSTGRES_PASSWORD | POSTGRES_APP_PASSWORD | FREQTRADE__API_SERVER__PASSWORD) echo 32 ;;
    FREQTRADE__API_SERVER__JWT_SECRET_KEY) echo 64 ;;
    *) echo 0 ;;
  esac
}
new_secret() { LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c "$1"; }
names() { sed -n 's/^[[:space:]]*\([A-Za-z_][A-Za-z0-9_]*\)[[:space:]]*=.*/\1/p' "$1"; }
value_of() {  # last definition wins, as in docker compose; quotes stripped
  sed -n "s/^[[:space:]]*$1[[:space:]]*=//p" "$2" | tail -n 1 |
    sed 's/^[[:space:]]*//; s/[[:space:]]*$//; s/^"\(.*\)"$/\1/; s/^'"'"'\(.*\)'"'"'$/\1/'
}

if [ ! -f "$ENV_FILE" ]; then
  (umask 077 && cp "$EXAMPLE" "$ENV_FILE")
  echo "created .env from .env.example"
fi
# keep the file's line endings (CRLF if it has any) and make sure it ends with a newline
CR=$(if grep -q "$(printf '\r')" "$ENV_FILE"; then printf '\r'; fi)
[ -z "$(tail -c 1 "$ENV_FILE")" ] || printf '%s\n' "$CR" >>"$ENV_FILE"

changed=0
for name in $(names "$EXAMPLE"); do
  len=$(secret_length "$name")
  if names "$ENV_FILE" | grep -qx "$name"; then
    if [ "$len" -gt 0 ] && [ -z "$(value_of "$name" "$ENV_FILE")" ]; then
      tmp="$ENV_FILE.tmp.$$"
      secret=$(new_secret "$len")
      (umask 077 && awk -v n="$name" -v v="$secret" -v cr="$CR" '
        $0 ~ "^[[:space:]]*" n "[[:space:]]*=" { print n "=" v cr; next } { print }
      ' "$ENV_FILE" >"$tmp")
      cat "$tmp" >"$ENV_FILE" && rm -f "$tmp"  # keeps the file's own permissions
      echo "added $name (generated)"
      changed=1
    fi
    continue
  fi
  if [ "$len" -gt 0 ]; then
    printf '%s=%s%s\n' "$name" "$(new_secret "$len")" "$CR" >>"$ENV_FILE"
    echo "added $name (generated)"
  else
    printf '%s=%s%s\n' "$name" "$(value_of "$name" "$EXAMPLE")" "$CR" >>"$ENV_FILE"
    echo "added $name (example value)"
  fi
  changed=1
done
[ "$changed" = 1 ] || echo ".env already has every variable; nothing changed"

# Checks on values you set yourself. Names only, never values.
for name in POSTGRES_PASSWORD POSTGRES_APP_PASSWORD FREQTRADE__API_SERVER__PASSWORD \
  FREQTRADE__API_SERVER__JWT_SECRET_KEY; do
  case "$(value_of "$name" "$ENV_FILE")" in
    change-me*) echo "WARNING: $name is still the old change-me placeholder" >&2 ;;
  esac
done
for name in POSTGRES_PASSWORD POSTGRES_APP_PASSWORD; do
  v=$(value_of "$name" "$ENV_FILE")
  if [ -n "$v" ] && printf '%s' "$v" | LC_ALL=C grep -q '[^A-Za-z0-9]'; then
    echo "WARNING: $name must be letters and digits only (it goes into a connection URL)" >&2
  fi
done
app=$(value_of POSTGRES_APP_PASSWORD "$ENV_FILE")
if [ -n "$app" ] && [ "${#app}" -lt 20 ]; then
  echo "WARNING: POSTGRES_APP_PASSWORD must be at least 20 characters" >&2
fi
if [ -n "$app" ] && [ "$app" = "$(value_of POSTGRES_PASSWORD "$ENV_FILE")" ]; then
  echo "WARNING: POSTGRES_APP_PASSWORD must differ from POSTGRES_PASSWORD" >&2
fi
