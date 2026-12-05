# Übungsumgebung Schritt 0 (nur Windows-PC, an der Uni entfällt dieser Schritt).
# Legt die wegwerfbare WSL-Distribution "ba-k8s" (Debian) an, mit einem
# normalen Benutzer (UID/GID 1000) und systemd. Dein bestehendes Ubuntu
# bleibt unberührt. Alles wieder entfernen: wsl --unregister ba-k8s
#
# Platz: Das GPU-Image und seine Kopien (Docker, Registry, k3s) brauchen rund
# 45 GB. Die virtuelle Platte wächst, schrumpft aber nicht von selbst. Darum
# NICHT auf C: anlegen, wenn dort wenig frei ist (sonst I/O-Fehler in WSL).
param(
    [string]$Distro = "ba-k8s",
    [string]$User = "ba",
    [string]$Ort = $(if (Test-Path "D:\") { "D:\WSL\ba-k8s" } else { "" })
)
$ErrorActionPreference = "Stop"

$installed = (wsl.exe -l -q) -replace "`0", "" | Where-Object { $_.Trim() -eq $Distro }
if (-not $installed) {
    $laufwerk = if ($Ort) { (Split-Path $Ort -Qualifier).TrimEnd(":") } else { "C" }
    $frei = [math]::Round((Get-PSDrive $laufwerk).Free / 1GB)
    if ($frei -lt 60) { throw "Nur $frei GB frei auf ${laufwerk}: (gebraucht rund 45 GB). Mit -Ort einen anderen Ort angeben." }
    if ($Ort) {
        New-Item -ItemType Directory -Force $Ort | Out-Null
        wsl.exe --install Debian --name $Distro --location $Ort --no-launch
    } else {
        wsl.exe --install Debian --name $Distro --no-launch
    }
}

# Jeder Befehl einzeln per --exec: keine Quoting- oder BOM-Probleme mit stdin.
wsl.exe -d $Distro -u root --exec sh -c "id -u $User >/dev/null 2>&1"
if ($LASTEXITCODE -ne 0) {
    wsl.exe -d $Distro -u root --exec useradd --create-home --uid 1000 --user-group --shell /bin/bash $User
}
# appendWindowsPath=false: kein Windows-PATH (z. B. Docker Desktops docker),
# damit sich die Distribution wie ein echter Linux-Server verhält.
wsl.exe -d $Distro -u root --exec sh -c "printf '[boot]\nsystemd=true\n\n[user]\ndefault=$User\n\n[interop]\nappendWindowsPath=false\n' > /etc/wsl.conf"
wsl.exe --terminate $Distro | Out-Null

# Neustart der Distribution, danach muss PID 1 systemd sein.
wsl.exe -d $Distro --exec id
wsl.exe -d $Distro --exec cat /proc/1/comm
