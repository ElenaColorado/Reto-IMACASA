#!/usr/bin/env bash
# Uso: bash scripts/smoke_test.sh URL usuario:clave
URL="${1:-http://127.0.0.1:8000}"
CRED="${2:-}"
fail=0
TMP="$(mktemp)"

check() { # nombre esperado obtenido
  if [ "$2" = "$3" ]; then echo "OK    $1 ($3)"; else echo "FALLA $1 (esperado $2, obtuvo $3)"; fail=1; fi
}

check "GET /health" 200 "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
check "GET /info sin credenciales" 401 "$(curl -s -o /dev/null -w '%{http_code}' "$URL/info")"
check "GET /info con credenciales" 200 "$(curl -s -o /dev/null -w '%{http_code}' -u "$CRED" "$URL/info")"

for f in samples/*.jpg; do
  [ -e "$f" ] || continue
  code="$(curl -s -o "$TMP" -w '%{http_code}' -u "$CRED" -F "file=@$f" "$URL/predict")"
  check "POST /predict $f" 200 "$code"
  cat "$TMP"; echo
done

rm -f "$TMP"
exit $fail