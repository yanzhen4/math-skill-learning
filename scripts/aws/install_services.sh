#!/usr/bin/env bash
# Install idle protection on the dedicated CS230 instance. Run as root.
set -euo pipefail
install -m 0755 /opt/cs230/project/scripts/aws/idle_stop.py /usr/local/sbin/cs230-idle-stop.py
install -m 0755 /opt/cs230/project/scripts/aws/job.sh /usr/local/bin/cs230-job
cat >/etc/tmpfiles.d/cs230.conf <<'EOF'
f /run/lock/cs230-job.lock 0660 ubuntu ubuntu -
EOF
systemd-tmpfiles --create /etc/tmpfiles.d/cs230.conf
cat >/etc/systemd/system/cs230-idle-stop.service <<'EOF'
[Unit]
Description=Stop idle CS230 EC2 worker, retaining persistent disk
[Service]
Type=oneshot
ExecStart=/usr/bin/python3 /usr/local/sbin/cs230-idle-stop.py
EOF
cat >/etc/systemd/system/cs230-idle-stop.timer <<'EOF'
[Unit]
Description=Check CS230 idle state every minute
[Timer]
OnBootSec=1min
OnUnitActiveSec=1min
Unit=cs230-idle-stop.service
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now cs230-idle-stop.timer
