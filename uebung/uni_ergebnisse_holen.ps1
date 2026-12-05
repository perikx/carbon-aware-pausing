# Doppelklick (über ERGEBNISSE_HOLEN.bat): neuestes Ergebnisarchiv vom
# GPU-Rechner holen, auf dem Desktop unter BA-ergebnisse entpacken, anzeigen.
param(
    [string]$Server = "",
    [string]$Benutzer = "",
    [int]$Port = 0,
    [string]$Schluessel = "",
    [string[]]$SshOption = @(),
    [string]$KonfigDatei = (Join-Path $env:USERPROFILE ".ba-uni-verbindung.json"),
    [string]$Ziel = (Join-Path ([Environment]::GetFolderPath("Desktop")) "BA-ergebnisse"),
    [switch]$NichtOeffnen
)
$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "uni_verbindung.ps1")
$v = Get-BaVerbindung -KonfigDatei $KonfigDatei -Server $Server -Benutzer $Benutzer -Port $Port `
    -Schluessel $Schluessel -SshOption $SshOption

New-Item -ItemType Directory -Force $Ziel | Out-Null
$datei = Join-Path $Ziel ("ba-uni-ergebnis-geholt-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".tar.gz")
Write-Host "Ergebnis von $($v.Ziel) holen ..." -ForegroundColor Cyan
& scp @($v.ScpArgs) "$($v.Ziel):ba-uni-ergebnis-neuestes.tar.gz" $datei
if ($LASTEXITCODE -ne 0) {
    Write-Host "Noch kein Ergebnis da. Läuft der Messlauf noch? UNI_STARTEN.bat zeigt den Fortschritt." -ForegroundColor Yellow
    exit 1
}
tar -xzf $datei -C $Ziel
$ordner = Get-ChildItem $Ziel -Directory | Where-Object { $_.Name -like "ba-uni-lauf-*" } |
    Sort-Object Name | Select-Object -Last 1
Write-Host ""
Write-Host "Entpackt nach: $($ordner.FullName)" -ForegroundColor Green
foreach ($f in "STATUS", "zusammenfassung.md") {
    $pfad = Join-Path $ordner.FullName $f
    if (Test-Path $pfad) { Write-Host ""; Get-Content $pfad -Encoding UTF8 | Write-Host }
}
if (-not $NichtOeffnen) { Invoke-Item $ordner.FullName }
