#!/usr/bin/env bash
# Keep branch warlords-main current with bevyengine/bevy main.
#   .fork/sync-upstream.sh            merge upstream/main, re-apply the version pin
#   .fork/sync-upstream.sh --pin-only just rewrite the versions (after a manual merge)
# warlords-main = upstream/main + our commits + one "Pin crate versions" commit on top.
# The pin makes ecosystem crates that require bevy "^0.20" accept this tree (main is a
# 0.20.0-dev pre-release, which ^0.20 does not match). It touches every Cargo.toml, so it is
# reverted before each merge and re-applied after, never merged against.
set -euo pipefail
cd "$(dirname "$0")/.."
PIN=${FORK_PIN_VERSION:-0.20.1}
pin() {
  local cur; cur=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
  [ "$cur" = "$PIN" ] && return 0
  local cur_re=${cur//./\\.}
  grep -rl --include=Cargo.toml -F "\"$cur\"" . | grep -v '^./target/' \
    | xargs sed -i "s/\"$cur_re\"/\"$PIN\"/g"
  git add -A -- '*Cargo.toml'
  git commit -q -m "Pin crate versions to $PIN (was $cur): ecosystem crates require ^0.20" || true
}
[ "${1:-}" = "--pin-only" ] && { pin; exit 0; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty tree"; exit 1; }
git fetch upstream main
if git merge-base --is-ancestor upstream/main HEAD; then
  echo "already up to date with upstream/main"
  exit 0
fi
pincommit=$(git log --format=%H --grep='^Pin crate versions' -1 || true)
[ -n "$pincommit" ] && git revert --no-edit "$pincommit" >/dev/null
git merge --no-edit upstream/main
pin
echo "merged; now: build Warlords against it (docs/tooling.md Bevy patches) and bump its rev pins"
