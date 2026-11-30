#!/usr/bin/env bash
# One-time deadline window: keep the EC2 worker on, then stop at the requested UTC time.
set -euo pipefail
if [[ $# != 1 ]]; then echo 'Usage: sudo bash keep_running_until.sh ISO_UTC_DEADLINE'; exit 2; fi
keep_until=$(date -u -d "$1" +%s)
(( keep_until > $(date +%s) )) || { echo 'Deadline must be in the future'; exit 2; }
calendar=$(date -u -d "@$keep_until" '+%Y-%m-%d %H:%M:%S UTC')
mkdir -p /etc/cs230
printf '%s\n' "$keep_until" >/etc/cs230/keep-running-until
chmod 0644 /etc/cs230/keep-running-until
systemctl disable --now cs230-idle-stop.timer
systemctl disable --now cs230-provisioning-stop.timer || true
install -m 0755 /opt/cs230/project/scripts/aws/idle_stop.py /usr/local/sbin/cs230-idle-stop.py
install -m 0755 /opt/cs230/project/scripts/aws/job.sh /usr/local/bin/cs230-job
cat >/etc/systemd/system/cs230-deadline-stop.service <<'EOF'
[Unit]
Description=Stop CS230 worker after the report deadline
[Service]
Type=oneshot
ExecStart=/usr/bin/sync
ExecStart=/usr/bin/systemctl poweroff
EOF
cat >/etc/systemd/system/cs230-deadline-stop.timer <<EOF
[Unit]
Description=CS230 deadline shutdown at $calendar
[Timer]
OnCalendar=$calendar
AccuracySec=1s
Persistent=true
Unit=cs230-deadline-stop.service
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now cs230-deadline-stop.timer
systemctl list-timers cs230-deadline-stop.timer --no-pager
