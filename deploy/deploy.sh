#!/usr/bin/env bash
# Runs ON THE SERVER, as `deploy`. GitHub Actions (.github/workflows/deploy.yml) calls it over SSH after the checks
# are green, with the tested commit's id. By hand:  /srv/andromeda/app/deploy/deploy.sh <full commit id>
#
#   get that exact commit -> rebuild + restart what changed -> healthy? if not, go back to the previous commit
#
# GitHub's SSH key may run only this file (command="..." in ~deploy/.ssh/authorized_keys); whatever it asks for
# arrives here as text in SSH_ORIGINAL_COMMAND and is accepted only if it looks like a commit id.
# Code only: databases, PDFs and .env files are never touched.
set -euo pipefail

APP=/srv/andromeda/app

say() { echo "[deploy] $*"; }
die() { say "STOP: $*"; exit 1; }

start() {   # build, restart what changed, wait until healthy, then ask the public site itself
  local domain
  domain=$(grep '^DOMAIN=' "$APP/deploy/.env" | cut -d= -f2) || return 1
  docker compose -f "$APP/deploy/docker-compose.yml" --progress quiet up -d --build --wait --wait-timeout 300 &&
    curl -fsS --retry 6 --retry-delay 5 --retry-all-errors --max-time 15 -o /dev/null "https://$domain/api/health" &&
    curl -fsS --max-time 15 -o /dev/null "https://$domain/"
}

main() {    # in a function, so bash has read the whole file before git replaces it
  local sha old
  sha=${SSH_ORIGINAL_COMMAND:-${1:-}}
  [[ $sha =~ ^[0-9a-f]{40}$ ]] || die "expected a full commit id"

  exec 9>/srv/andromeda/deploy.lock
  flock -w 600 9 || die "another deploy is still running"

  cd "$APP"
  git diff --quiet HEAD || die "files were edited by hand on the server; commit or undo them first"
  old=$(git rev-parse HEAD)
  git fetch -q origin main
  git merge-base --is-ancestor "$sha" origin/main || die "that commit is not on main"
  if [[ $sha != "$old" ]] && git merge-base --is-ancestor "$sha" "$old"; then
    say "the server already runs a newer commit (${old:0:7}), nothing to do"
    return 0
  fi

  say "${old:0:7} -> ${sha:0:7}"
  git merge -q --ff-only "$sha"
  if start; then
    docker image prune -f >/dev/null || true   # images replaced by this build
    say "live and healthy: ${sha:0:7}"
    return 0
  fi

  say "${sha:0:7} is not healthy, going back to ${old:0:7}"
  git reset -q --hard "$old"
  start || die "the previous version is not healthy either, look at the server now"
  die "${sha:0:7} was NOT deployed; the site runs ${old:0:7}"
}

main "$@"
exit
