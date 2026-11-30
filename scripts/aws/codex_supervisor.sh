#!/usr/bin/env bash
set -u
cd /opt/cs230/project
mkdir -p /opt/cs230/results/aws-oracle-sft-v1
exec 9>/opt/cs230/results/aws-oracle-sft-v1/supervisor.lock
flock -n 9 || exit 0
while [ "$(date +%s)" -lt 1796459400 ]; do
  [ -f /opt/cs230/results/aws-oracle-sft-v1/supervisor_complete.json ] && exit 0
  if ! codex login status >/dev/null 2>&1; then
    printf 'Codex authentication required\n' > /opt/cs230/logs/supervisor-blocked.txt
    exit 1
  fi
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  timeout --signal=TERM --kill-after=30s 1800 codex exec --skip-git-repo-check -s danger-full-access -c approval_policy='"never"' --color never -C /opt/cs230/project -o /opt/cs230/logs/codex-last.txt - < scripts/aws/supervisor_prompt.txt > /opt/cs230/logs/codex-supervisor-"$stamp".log 2>&1
  result=$?
  printf '%s exit=%s\n' "$stamp" "$result" >> /opt/cs230/logs/codex-supervisor-status.log
  [ "$result" -eq 0 ] || exit "$result"
  sleep 600
done
