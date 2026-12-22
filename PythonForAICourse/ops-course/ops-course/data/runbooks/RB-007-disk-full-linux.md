# RB-007 Filesystem almost full on a Linux server

**Owner:** Systems team

## Triage
1. `df -h` to confirm the filesystem and usage; `du -xh --max-depth=1 /var | sort -h` to locate growth.
2. Typical causes: application logs without rotation, core dumps, old package caches.

## Actions
- Compress or archive logs older than 7 days; confirm logrotate configuration.
- **Do not delete audit logs (`/var/log/audit`) or security logs: they are retained for 12 months under bank policy.**
- If the volume must be extended, raise a standard change with the storage team.
