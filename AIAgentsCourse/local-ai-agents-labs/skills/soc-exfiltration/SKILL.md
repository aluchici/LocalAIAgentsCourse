---
name: soc-exfiltration
description: Review NET-030 large outbound transfer alerts against approved destinations (DSP-07).
---
# Skill: data exfiltration review (PB-SOC-005)

1. Volume by destination for the user/host around the alert:
   `FROM logs-proxy | WHERE user.name == "<user>" AND network.bytes_out > 10000000 | STATS gb = SUM(network.bytes_out) / 1000000000, n = COUNT(*) BY destination.domain, url.category | SORT gb DESC | LIMIT 10`
2. Approved destinations (DSP-07): danubia-backup-prod.s3.eu-central-1.amazonaws.com (svc_backup only), danubiabank.sharepoint.com, sftp.cardproc-services.eu.
3. Recurring pattern? Group by day: `... | EVAL day = DATE_TRUNC(1 day, @timestamp) | STATS gb = SUM(network.bytes_out)/1e9 BY day`.
4. For users: check preceding bulk share access in logs-auth (event.code "5140", file.objects_read).
5. Unsanctioned + after hours + bulk reads -> true_positive, escalate_ir. Approved + recurring backup -> false_positive, close_with_tuning.
