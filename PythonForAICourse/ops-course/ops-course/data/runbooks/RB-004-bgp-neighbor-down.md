# RB-004 BGP neighbour down

**Owner:** NetOps · **Severity:** P1 for data centre edge, P2 for a branch with backup link

## Checks
1. `show ip bgp summary`: note neighbour state and uptime.
2. Verify the physical link and the provider circuit status (provider portal or NOC call).
3. Check for recent changes on the router (change calendar) and for expired MD5 keys.
4. Check that the backup path took over: routes should be visible via the secondary neighbour.

## Recovery
- If a change caused it, roll back under the emergency change process.
- If the provider circuit is down, open a provider ticket and record the reference in the incident.
- Do not clear BGP sessions on core routers during business hours without approval of the network duty manager.
