---
name: noc-alarm-correlation
description: Turn an alarm storm into incidents - dedupe, suppress maintenance, group by time and topology, find the root CI.
---
# Skill: alarm correlation

1. Deduplicate: same ci_id + check within 15 minutes = one alarm group (keep first/last time and count).
2. Suppress alarms on CIs inside an active maintenance window (/monitoring/maintenance-windows).
3. Group alarm groups that overlap in time (±10 min) AND are connected in the CMDB (depends_on / runs_on / connected_to / sends_logs_to).
4. Root-cause candidate = the CI in the group that the others depend on (most downstream dependency; no alarming dependency of its own).
   Infrastructure (storage, switch, queue, log server) beats applications; applications beat business services.
5. Priority with the ITIL matrix (STD-ITIL-001): customer-facing business service impacted + happening now -> P1.
