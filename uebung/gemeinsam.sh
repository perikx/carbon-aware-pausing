# shellcheck shell=bash
# Gemeinsame Teile von uni_alles.sh (Messlauf an der Uni) und probelauf.sh (Probe ohne
# Kubernetes): Ausgaben und Fragen, fehlende Programme, CIFAR-10, Sicherung auf den
# USB-Stick und Hochladen der Ergebnisse auf GitHub. Wird mit source eingebunden und
# erwartet REPO (Wurzel des Repos) und, für die Sicherung, RUN (Laufordner).

ERGEBNIS_PUSH="${ERGEBNIS_PUSH:-frage}"
CIFAR_NAME="cifar-10-binary.tar.gz"
CIFAR_URL="https://www.cs.toronto.edu/~kriz/$CIFAR_NAME"
CIFAR_MD5="${CIFAR_MD5:-c32a1d4ab5d03f1284b67883e8d87530}"
DATEN="${DATEN:-$HOME/ba-daten}"
# GPT-2-Job: vortrainierte Gewichte und tokenisiertes WikiText-103 (workload/gpt2_daten.py).
GPT2_DATEIEN="gpt2-124M.safetensors wikitext103-train.u16 wikitext103-test.u16"
GPT2_BRANCH="${GPT2_BRANCH:-daten-gpt2}"

info() { printf '%s\n' "$*"; }
schritt() { printf '\n[%s] === %s ===\n' "$(date +%H:%M:%S)" "$*"; }
abbruch() { printf '\nABBRUCH: %s\n' "$*" >&2; exit 1; }
ja() { case "${1:-}" in [jJyY]*) return 0 ;; *) return 1 ;; esac; }
frage() { local a; read -r -p "$1 [j/N] " a; ja "$a"; }

# Datei auf einem eingesteckten Stick (Ubuntu: /media/<user>/<label>) oder im Home suchen.
stick_datei() { ls /media/"$(id -un)"/*/"$1" /run/media/"$(id -un)"/*/"$1" "$HOME/$1" 2>/dev/null | head -1; }
# Ziel für die Sicherung: USB_ZIEL oder der erste beschreibbare Stick.
usb_ziel() {
  local d
  if [ -n "${USB_ZIEL:-}" ]; then [ -d "$USB_ZIEL" ] && [ -w "$USB_ZIEL" ] && echo "$USB_ZIEL"; return; fi
  for d in /media/"$(id -un)"/* /run/media/"$(id -un)"/*; do
    [ -d "$d" ] && [ -w "$d" ] && { echo "$d"; return 0; }
  done
  return 1
}

werkzeuge_pruefen() {  # befehl...: installiert fehlende Programme nach Rückfrage
  local cmd fehlt=() pakete=()
  for cmd in "$@"; do
    command -v "$cmd" >/dev/null && continue
    fehlt+=("$cmd")
    case "$cmd" in ss|ip) pakete+=(iproute2) ;; md5sum|sha256sum) pakete+=(coreutils) ;; *) pakete+=("$cmd") ;; esac
  done
  [ "${#fehlt[@]}" -eq 0 ] && return 0
  info "Es fehlen Programme: ${fehlt[*]}"
  frage "Mit sudo installieren (apt-get install ${pakete[*]})?" || abbruch "ohne diese Programme geht es nicht"
  sudo apt-get update && sudo apt-get install -y "${pakete[@]}" || abbruch "Installation fehlgeschlagen"
}

push_vorbereiten() {  # fragt nach dem Hochladen und prüft den Schreibzugriff jetzt, nicht erst am Ende
  if [ "$ERGEBNIS_PUSH" = frage ]; then
    if frage "Ergebnisse am Ende auf GitHub hochladen und dich danach von GitHub abmelden?"; then
      ERGEBNIS_PUSH=ja
    else
      ERGEBNIS_PUSH=nein
    fi
  fi
  [ "$ERGEBNIS_PUSH" = ja ] || return 0
  # Ohne Rückfrage testen: Der Hintergrundlauf kann später auch nicht fragen.
  if ! GIT_TERMINAL_PROMPT=0 git -C "$REPO" push --dry-run origin "HEAD:refs/heads/ergebnisse/zugangstest" >/dev/null 2>&1; then
    info "Noch kein Schreibzugriff auf GitHub. Anmelden im Browser:"
    if ! command -v gh >/dev/null; then
      sudo apt-get install -y gh || { info "gh ließ sich nicht installieren: ohne Hochladen weiter."; ERGEBNIS_PUSH=nein; return 0; }
    fi
    gh auth login --hostname github.com --web --git-protocol https && gh auth setup-git
  fi
  if GIT_TERMINAL_PROMPT=0 git -C "$REPO" push --dry-run origin "HEAD:refs/heads/ergebnisse/zugangstest" >/dev/null 2>&1; then
    info "GitHub ok: Das Archiv kommt am Ende auf GitHub, danach wirst du abgemeldet."
  else
    info "WARNUNG: kein Schreibzugriff auf GitHub. Ergebnisse bleiben unter ~/ und auf dem Stick."
    ERGEBNIS_PUSH=nein
  fi
}

github_abmelden() {  # nach dem Hochladen: kein Zugang zu deinem Konto bleibt auf dem Rechner
  git -C "$REPO" credential-cache exit 2>/dev/null
  if command -v gh >/dev/null && gh auth status --hostname github.com >/dev/null 2>&1; then
    gh auth logout --hostname github.com </dev/null && echo "Von GitHub abgemeldet."
  fi
}

usb_sichern() {  # [archiv]: ohne Argument Zwischenstand des Laufordners, sonst das fertige Archiv
  local ziel name dest
  ziel="$(usb_ziel)" || return 0
  name="$(basename "$RUN")"
  dest="$ziel/ba-ergebnisse"
  mkdir -p "$dest" 2>/dev/null || return 0
  # Erst unter anderem Namen schreiben, dann umbenennen: ein gezogener Stick hat nie ein halbes Archiv.
  if [ -n "${1:-}" ]; then
    cp "$1" "$dest/.$name.tmp" && mv -f "$dest/.$name.tmp" "$dest/$(basename "$1")" \
      && rm -f "$dest/$name-zwischenstand.tar.gz" && echo "Auf den Stick kopiert: $dest/$(basename "$1")"
  else
    tar -czf "$dest/.$name.tmp" --exclude='*.pt' --exclude='*.tmp' -C "$(dirname "$RUN")" "$name" 2>/dev/null
    [ -s "$dest/.$name.tmp" ] && mv -f "$dest/.$name.tmp" "$dest/$name-zwischenstand.tar.gz"
  fi
  sync
}

ergebnis_pushen() {  # archiv: hochladen, danach in jedem Fall von GitHub abmelden
  [ "$ERGEBNIS_PUSH" = ja ] || return 0
  hochladen "$1"
  github_abmelden
  return 0
}

hochladen() {  # archiv: eigener Commit ohne Vorgänger, nur mit den Ergebnissen, auf ergebnisse/<lauf>
  local archive="$1" branch blob tree commit entries versuch
  if [ "$(stat -c %s "$archive")" -gt 95000000 ]; then
    echo "Archiv größer als 95 MB, nicht auf GitHub hochgeladen (liegt unter ~/ und auf dem Stick)."
    return 0
  fi
  branch="ergebnisse/$(basename "$RUN")"
  blob="$(git -C "$REPO" hash-object -w "$archive")" || return 0
  entries="$(printf '100644 blob %s\t%s' "$blob" "$(basename "$archive")")"
  local f
  for f in STATUS zusammenfassung.md; do
    [ -f "$RUN/$f" ] && entries+="$(printf '\n100644 blob %s\t%s' "$(git -C "$REPO" hash-object -w "$RUN/$f")" "$f")"
  done
  tree="$(printf '%s\n' "$entries" | git -C "$REPO" mktree)" || return 0
  [ -n "$(git -C "$REPO" config user.email)" ] || export GIT_AUTHOR_NAME="BA Messlauf" \
    GIT_AUTHOR_EMAIL="messlauf@localhost" GIT_COMMITTER_NAME="BA Messlauf" GIT_COMMITTER_EMAIL="messlauf@localhost"
  commit="$(printf 'Ergebnis %s\n\nCode: %s\n' "$(basename "$RUN")" "$(git -C "$REPO" rev-parse HEAD)" \
    | git -C "$REPO" commit-tree "$tree")" || return 0
  for versuch in 1 2 3 4; do
    if GIT_TERMINAL_PROMPT=0 timeout 600 git -C "$REPO" push origin "$commit:refs/heads/$branch"; then
      echo "Auf GitHub: Branch $branch"
      break
    fi
    echo "Hochladen fehlgeschlagen (Versuch $versuch von 4)"
    sleep $((versuch * 30))
  done
}

cifar_bereit() {  # legt CIFAR-10 nach $DATEN (vom Stick, sonst Download) und prüft die Prüfsumme
  local quelle
  mkdir -p "$DATEN"
  if [ ! -f "$DATEN/$CIFAR_NAME" ]; then
    quelle="$(stick_datei "$CIFAR_NAME")"
    if [ -n "$quelle" ]; then
      info "CIFAR-10 vom Stick: $quelle"
      cp "$quelle" "$DATEN/$CIFAR_NAME.tmp" || return 1
    else
      info "CIFAR-10 laden: $CIFAR_URL"
      curl --fail --location --connect-timeout 20 --max-time 1800 -o "$DATEN/$CIFAR_NAME.tmp" "$CIFAR_URL" || return 1
    fi
    mv -f "$DATEN/$CIFAR_NAME.tmp" "$DATEN/$CIFAR_NAME"
  fi
  local md5
  md5="$(md5sum "$DATEN/$CIFAR_NAME" | cut -d' ' -f1)"
  if [ "$md5" != "$CIFAR_MD5" ]; then
    echo "Prüfsumme von $DATEN/$CIFAR_NAME ist $md5, erwartet $CIFAR_MD5 (Datei löschen und neu laden)" >&2
    return 1
  fi
  info "CIFAR-10 ok (md5 $md5)"
}

gpt2_daten_ok() {  # alle Dateien unter $DATEN/gpt2 da und die Prüfsummen stimmen
  local f
  [ -f "$DATEN/gpt2/SHA256SUMS" ] || return 1
  for f in $GPT2_DATEIEN; do
    [ -f "$DATEN/gpt2/$f" ] && grep -q "  $f\$" "$DATEN/gpt2/SHA256SUMS" || return 1
  done
  ( cd "$DATEN/gpt2" && sha256sum --status -c SHA256SUMS )
}

# Legt Gewichte und Tokendateien nach $DATEN/gpt2. Sie liegen im Branch $GPT2_BRANCH in
# Teilen unter 100 MB (mehr nimmt GitHub je Datei nicht) und werden hier zusammengesetzt.
gpt2_daten_bereit() {
  local ziel="$DATEN/gpt2" teile="$DATEN/gpt2-teile" f
  if ! gpt2_daten_ok; then
    info "GPT-2-Daten von GitHub holen: Branch $GPT2_BRANCH, rund 800 MB"
    GIT_TERMINAL_PROMPT=0 git -C "$REPO" fetch --depth 1 origin "$GPT2_BRANCH" \
      || { echo "Branch $GPT2_BRANCH ließ sich nicht holen (angemeldet? gh auth login)" >&2; return 1; }
    rm -rf "$teile"
    mkdir -p "$teile" "$ziel" || return 1
    git -C "$REPO" archive FETCH_HEAD | tar -x -C "$teile" || return 1
    for f in $GPT2_DATEIEN; do
      if [ -f "$teile/$f" ]; then
        mv -f "$teile/$f" "$ziel/$f" || return 1
      else
        cat "$teile/$f".part* > "$ziel/$f.tmp" && mv -f "$ziel/$f.tmp" "$ziel/$f" || return 1
      fi
    done
    cp "$teile"/SHA256SUMS "$ziel/" || return 1
    cp "$teile"/MANIFEST.json "$teile"/README.md "$ziel/" 2>/dev/null
    rm -rf "$teile"
  fi
  if ! gpt2_daten_ok; then
    echo "Prüfsummen unter $ziel stimmen nicht mit SHA256SUMS überein (Ordner löschen und neu holen)" >&2
    return 1
  fi
  info "GPT-2-Daten ok: $ziel"
}
