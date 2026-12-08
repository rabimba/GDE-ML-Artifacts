#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PORT="${1:-8088}"
URL="http://127.0.0.1:${PORT}/slides/index.html"
NOTES_URL="http://127.0.0.1:${PORT}/slides/speaker-notes.html"

echo "=================================================================="
echo " ☕ Coffee Recommendation Agent — Miami Interactive Slide Deck"
echo "=================================================================="
echo " Interactive Slides  : ${URL}"
echo " Speaker Notes View  : ${NOTES_URL}"
echo " Companion Hub       : http://127.0.0.1:${PORT}/index.html"
echo "------------------------------------------------------------------"
echo " Hotkeys: [←/→/Space] Navigate | [S] Notes | [P] Presenter | [G] Grid | [F] Fullscreen"
echo "=================================================================="

if command -v open >/dev/null 2>&1; then
  (sleep 1 && open "$URL" >/dev/null 2>&1) &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 1 && xdg-open "$URL" >/dev/null 2>&1) &
fi

python3 -m http.server "$PORT" --bind 127.0.0.1
