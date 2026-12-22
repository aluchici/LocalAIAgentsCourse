# RB-003 WAN or uplink saturation (capacity)

**Owner:** Capacity team with NetOps

## Symptoms
- Utilisation above 80% during business hours for more than 3 consecutive days.
- Output discards on the interface; users at a branch report slowness.

## Analysis
1. Plot daily peak utilisation for the last 4 weeks. Fit a trend to estimate when the link will cross 90%.
2. Identify top talkers with NetFlow; check for backup jobs or software distribution during business hours.
3. Confirm QoS policy is applied and that business-critical traffic (core banking, payment) is in the priority class.

## Actions
- Short term: move bulk transfers out of business hours; tune QoS.
- Medium term: raise a capacity request for a bandwidth upgrade. Lead time with the provider is typically 6-8 weeks, so request when the forecast shows saturation within 10 weeks.
