param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$User = $env:API_USER,
    [string]$Pass = $env:API_PASS,
    [string]$Image = "fixtures/oscura.png"
)

# Si no se pasaron credenciales, se leen del archivo .env
if ((-not $User -or -not $Pass) -and (Test-Path .env)) {
    Get-Content .env | ForEach-Object {
        if ($_ -match '^\s*API_USER=(.*)$') { $User = $Matches[1].Trim() }
        if ($_ -match '^\s*API_PASS=(.*)$') { $Pass = $Matches[1].Trim() }
    }
}
if (-not $User -or -not $Pass) {
    Write-Host "Faltan credenciales: usa -User y -Pass o crea el .env" -ForegroundColor Red
    exit 1
}

$script:fallos = 0
function Check($nombre, $esperado, $real) {
    if ("$real" -eq "$esperado") {
        Write-Host "[OK]    $nombre ($real)" -ForegroundColor Green
    } else {
        Write-Host "[FALLO] $nombre : esperado $esperado, recibido $real" -ForegroundColor Red
        $script:fallos++
    }
}

Write-Host "Probando $BaseUrl"
$cred = "${User}:${Pass}"

Check "GET /health sin auth" 200 (curl.exe -s -o NUL -w "%{http_code}" "$BaseUrl/health")
Check "GET /info sin auth" 401 (curl.exe -s -o NUL -w "%{http_code}" "$BaseUrl/info")
Check "GET /info con clave incorrecta" 401 (curl.exe -s -o NUL -w "%{http_code}" -u "${User}:incorrecta" "$BaseUrl/info")
Check "GET /info con auth" 200 (curl.exe -s -o NUL -w "%{http_code}" -u $cred "$BaseUrl/info")
Check "POST /predict sin auth" 401 (curl.exe -s -o NUL -w "%{http_code}" -F "file=@$Image" "$BaseUrl/predict")
Check "POST /predict con imagen" 200 (curl.exe -s -o NUL -w "%{http_code}" -u $cred -F "file=@$Image" "$BaseUrl/predict")

$body = curl.exe -s -u $cred -F "file=@$Image" "$BaseUrl/predict"
$tieneCampos = ($body -match '"verdict"') -and ($body -match '"confidence"') -and ($body -match '"inference_ms"')
Check "Respuesta con verdict, confidence e inference_ms" "True" $tieneCampos

$tmp = Join-Path $env:TEMP "no_es_imagen.txt"
"esto no es una imagen" | Set-Content $tmp
Check "POST /predict con archivo no imagen" 400 (curl.exe -s -o NUL -w "%{http_code}" -u $cred -F "file=@$tmp" "$BaseUrl/predict")
Remove-Item $tmp -ErrorAction SilentlyContinue

if ($script:fallos -eq 0) {
    Write-Host "Todas las pruebas pasaron" -ForegroundColor Green
    exit 0
} else {
    Write-Host "$script:fallos prueba(s) fallaron" -ForegroundColor Red
    exit 1
}