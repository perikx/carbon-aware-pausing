# Gemeinsame Verbindungsdaten für UNI_STARTEN.bat und ERGEBNISSE_HOLEN.bat.
# Gespeichert in %USERPROFILE%\.ba-uni-verbindung.json (nicht im Repo, kein Passwort).
function Get-BaVerbindung {
    param([string]$KonfigDatei, [string]$Server, [string]$Benutzer, [int]$Port,
          [string]$Schluessel, [string[]]$SshOption, [switch]$NeuEingeben)
    $cfg = @{ Server = ""; Benutzer = ""; Port = 22; Schluessel = ""; SshOption = @() }
    if ((Test-Path $KonfigDatei) -and -not $NeuEingeben) {
        $saved = Get-Content $KonfigDatei -Raw | ConvertFrom-Json
        foreach ($p in $saved.psobject.Properties) { $cfg[$p.Name] = $p.Value }
        if (-not $Server -and $cfg.Server) {
            $antwort = Read-Host "Verbindung zu $($cfg.Benutzer)@$($cfg.Server) (Port $($cfg.Port)) verwenden? [J/n]"
            if ($antwort -match '^[nN]') {
                $cfg = @{ Server = ""; Benutzer = ""; Port = 22; Schluessel = ""; SshOption = @() }
            }
        }
    }
    if ($Server) { $cfg.Server = $Server }
    if ($Benutzer) { $cfg.Benutzer = $Benutzer }
    if ($Port -gt 0) { $cfg.Port = $Port }
    if ($Schluessel) { $cfg.Schluessel = $Schluessel }
    if ($SshOption.Count -gt 0) { $cfg.SshOption = $SshOption }
    if (-not $cfg.Server) { $cfg.Server = Read-Host "Adresse des GPU-Rechners (z. B. gpu01.informatik.uni-beispiel.de)" }
    if (-not $cfg.Benutzer) { $cfg.Benutzer = Read-Host "Dein Benutzername dort" }
    if (-not $cfg.Port) { $cfg.Port = 22 }
    $cfg | ConvertTo-Json | Set-Content -Encoding UTF8 $KonfigDatei

    $ssh = @("-p", "$($cfg.Port)")
    $scp = @("-P", "$($cfg.Port)")
    if ($cfg.Schluessel) { $ssh += @("-i", $cfg.Schluessel); $scp += @("-i", $cfg.Schluessel) }
    foreach ($o in @($cfg.SshOption)) { if ($o) { $ssh += @("-o", $o); $scp += @("-o", $o) } }
    return @{ Ziel = "$($cfg.Benutzer)@$($cfg.Server)"; SshArgs = $ssh; ScpArgs = $scp }
}
