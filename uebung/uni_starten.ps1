# Doppelklick-Start (über UNI_STARTEN.bat): Code per SSH auf den GPU-Rechner
# bringen und dort uebung/uni_alles.sh starten. Kein git push nötig: der Code
# reist als Git-Bundle mit. Passwort und Host-Schlüssel fragt ssh selbst ab.
param(
    [string]$Server = "",
    [string]$Benutzer = "",
    [int]$Port = 0,
    [string]$Schluessel = "",
    [string[]]$SshOption = @(),
    [string]$KonfigDatei = (Join-Path $env:USERPROFILE ".ba-uni-verbindung.json"),
    [switch]$Schnelltest,
    [switch]$Bestaetigt,
    [switch]$NeuEingeben
)
$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "uni_verbindung.ps1")
$v = Get-BaVerbindung -KonfigDatei $KonfigDatei -Server $Server -Benutzer $Benutzer -Port $Port `
    -Schluessel $Schluessel -SshOption $SshOption -NeuEingeben:$NeuEingeben

$repo = (git -C $PSScriptRoot rev-parse --show-toplevel).Trim()
$branch = (git -C $repo rev-parse --abbrev-ref HEAD).Trim()
$commit = (git -C $repo rev-parse HEAD).Trim()
if ($branch -eq "HEAD") { Write-Host "Bitte einen Branch auschecken (nicht detached HEAD)." -ForegroundColor Red; exit 1 }
if (git -C $repo status --porcelain) {
    Write-Host "Hinweis: Nicht committete Änderungen werden nicht mitgenommen, nur Commit $($commit.Substring(0, 12))." -ForegroundColor Yellow
}
$bundle = Join-Path $env:TEMP "BA-uni.bundle"
git -C $repo bundle create -q $bundle $branch
if ($LASTEXITCODE -ne 0) { Write-Host "Git-Bundle konnte nicht erstellt werden." -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "Schritt 1 von 2: Code hochladen nach $($v.Ziel) ..." -ForegroundColor Cyan
& scp @($v.ScpArgs) $bundle "$($v.Ziel):BA-uni.bundle"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Hochladen fehlgeschlagen. Stimmen Adresse, Benutzer, Passwort? Braucht es VPN?" -ForegroundColor Red
    exit 1
}

$envs = @()
if ($Schnelltest) { $envs += "IDLE_SECONDS=60", "LOAD_SECONDS=60", "SERIES=1", "COOLDOWN_SECONDS=10" }
if ($Bestaetigt) { $envs += "BESTAETIGT=1" }
# Ohne doppelte Anführungszeichen, damit Windows PowerShell 5.1 nichts verbiegt.
# umask 022: lesbare Dateien im Image und gleiche Rechte bei jedem Lauf (Docker-Cache).
$remote = 'set -e; umask 022; command -v git >/dev/null || {{ echo git fehlt auf dem Server; exit 1; }}; d=$HOME/BA-uni-{0}; [ -d $d/.git ] || git clone -q -b {1} $HOME/BA-uni.bundle $d; cd $d; git checkout -q {2}; {3} bash uebung/uni_alles.sh' -f $commit.Substring(0, 12), $branch, $commit, ($envs -join " ")

Write-Host ""
Write-Host "Schritt 2 von 2: Verbinden und Messlauf starten ..." -ForegroundColor Cyan
& ssh -t @($v.SshArgs) $v.Ziel $remote
Write-Host ""
Write-Host "Der Lauf geht auf dem Server weiter, auch wenn dieses Fenster zu ist." -ForegroundColor Green
Write-Host "Nochmal UNI_STARTEN.bat: zeigt den laufenden Fortschritt. ERGEBNISSE_HOLEN.bat: Ergebnis abholen."
