#!/bin/zsh
# Builds the native Rust agy-bridge binary, installs ~/.local/bin/agy-bridge,
# and writes its LaunchAgent plist (without restarting a running daemon).
set -e
ROOT=${0:A:h:h}
BIN="$HOME/.local/bin/agy-bridge"
AGENT="$HOME/Library/LaunchAgents/local.agy-bridge.plist"
STATE="$HOME/.local/state/agy-bridge"

if ! command -v cargo >/dev/null 2>&1; then
  echo "agy-bridge requires Rust / cargo (not found in PATH)" >&2
  exit 1
fi

xml_escape() {
  local s=$1
  s=${s//&/&amp;}
  s=${s//</&lt;}
  s=${s//>/&gt;}
  print -r -- "$s"
}

cargo build --release --manifest-path "$ROOT/Cargo.toml"

mkdir -p "${BIN:h}" "${AGENT:h}"
mkdir -p -m 700 "$STATE"
chmod 700 "$STATE"

# Replace the file rather than overwriting in place so macOS code-signature
# caching stays valid across rebuilds while an older daemon is still running.
rm -f "$BIN"
cp "$ROOT/target/release/agy-bridge" "$BIN"
chmod 755 "$BIN"
echo "installed $BIN (native Rust release binary)"

BIN_XML=$(xml_escape "$BIN")
HOME_XML=$(xml_escape "$HOME")
LOG_XML=$(xml_escape "$STATE/agy-bridge.log")

cat > "$AGENT" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.agy-bridge</string>
  <key>ProgramArguments</key>
  <array>
    <string>$BIN_XML</string>
    <string>run</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$HOME_XML/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    <key>AGY_BRIDGE_PORT</key><string>8080</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>StandardOutPath</key><string>$LOG_XML</string>
  <key>StandardErrorPath</key><string>$LOG_XML</string>
</dict>
</plist>
PLIST
echo "wrote $AGENT"
echo "Start or switch over with: agy-bridge restart  (or launchctl bootstrap gui/\$(id -u) $AGENT)"
