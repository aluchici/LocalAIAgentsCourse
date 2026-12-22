# RB-010 Clock drift and NTP problems

**Owner:** Systems and NetOps

## Why it matters
Kerberos fails when clocks differ by more than 5 minutes; log correlation and audit trails need accurate time.

## Checks
- Linux: `chronyc tracking` and `chronyc sources -v`.
- Network devices: `show ntp status`; every device should have the two internal NTP servers 10.10.0.5 and 10.20.0.5 configured.

## Fix
- Add missing NTP server configuration (config baseline NTP) through a standard change.
- If drift is above 60 seconds, step the clock in a maintenance window, not during business hours.
