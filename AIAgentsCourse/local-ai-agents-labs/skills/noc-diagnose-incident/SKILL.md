---
name: noc-diagnose-incident
description: Plan and run read-only diagnostics for an incident, then propose (never execute) a remediation change.
---
# Skill: diagnose an incident

Diagnostics available (read-only): ping, disk_usage, service_status, storage_latency, db_health, queue_depth, switch_port, cert_check, tail_logs.

Which checks for which CI type:
- storage_array -> storage_latency;   database -> db_health;   message_queue -> queue_depth (+ service_status on consumers)
- network_switch -> switch_port;      hypervisor_host/VM -> ping;  log_server -> disk_usage, service_status
- load_balancer -> cert_check;        application_server -> tail_logs, service_status

Run independent checks in parallel. Confirm the root cause with at least one check on the root CI and one on a dependent.

Remediations (from runbooks): failover_controller (SAN, emergency), restart_service (card-auth-consumer, standard),
evacuate_host (ESXi, normal), rotate_logs (log server, standard), renew_certificate (normal).
Create the change request with a clear justification and STOP: a human approves; you never approve or execute alone.
