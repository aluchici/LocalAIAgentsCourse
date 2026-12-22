# RB-002 Interface errors and CRC counters

**Owner:** NetOps · **Applies to:** switches, routers

## Symptoms
- Rising `input errors` or `CRC` counters on an interface.
- Packet loss or slow applications for users behind the port.
- Error-rate alert from monitoring (more than 100 errors in 5 minutes).

## Diagnosis
1. Compare error counters over two readings 5 minutes apart; a growing counter is an active problem.
2. Check speed and duplex. A `duplex half` setting or a speed mismatch is the most common cause.
3. Check optical levels on SFPs (`show interface transceiver`). Low receive power points to a dirty or failing optic.
4. Swap the patch cable, then the SFP. Record each step in the ticket.

## Resolution
- Correct speed/duplex configuration through a standard change.
- Replace faulty optics or cabling (hardware ticket to DC Ops).
- If errors continue on a core or distribution uplink, fail traffic over to the redundant link before working on it.
