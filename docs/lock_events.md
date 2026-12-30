# Lock events

Design for the events of a vessel passing a lock, and the times that follow from them. Chamber entry and exit (`detect_polygon_entry_exit`), the lockages and the times are implemented; the arrival, departure and waiting area events are not.

The definitions are those of the [Richtlijnen Vaarwegen 2020](https://open.rijkswaterstaat.nl/@198385/richtlijnen-vaarwegen-2020-2e-gewijzigde) (RVW 2020), § 4.2.2. The Dutch terms are kept, because the translations are easy to confuse.

## Times

| Term | Starts | Ends |
|---|---|---|
| **Wachttijd** (waiting time) | The vessel arrives at the lock, and possibly moors at the waiting area | Its schuttijd or overligtijd starts. Sailing into the chamber is part of the wachttijd. |
| **Overligtijd** (time left behind) | The gates on the entry side close in front of the waiting vessel | The schuttijd of the lockage that does take the vessel starts |
| **Totale wachttijd** | | Wachttijd plus overligtijd |
| **Schuttijd** (lockage time) | All vessels are in the chamber and the gate can close | The stern of the last vessel passes the gate on the exit side |
| **Passeertijd** (passage time) | | Wachttijd plus schuttijd plus overligtijd |

The schuttijd is a property of the lockage: all vessels in it share its start and end.

[Kooman & De Bruijn (1975)](https://repository.tudelft.nl/file/File_34323634-4c12-483b-adc2-39e7a4aa70b6) split the transit time in the same three parts and give formulas for them. Their locking time is per vessel and ends when its own stern leaves, so it is shorter than the schuttijd of the lockage. On one day at the Volkeraksluizen the difference was 3 minutes on average.

RVW 2020 gives these norms and measures (§ 4.2.3 to 4.2.5):

- Commercial shipping on main fairways: a mean totale wachttijd of at most 30 minutes in the busiest months.
- Recreational vessels: a mean waiting time of at most 1 hour on the tenth busiest day of the season.
- Reliability: the 90th percentile of the passeertijd.

## Events per vessel

| Event | How to observe it in AIS | Needs |
|---|---|---|
| `lock_arrival` | The vessel passes the arrival line of the lock. At the Volkeraksluizen the boundary is the harbour light (*havenlicht*) of the outer harbour (information given on site at the lock). The arrival line runs between the pair of harbour lights at the entrance, taken from the Inland ENC ([EURIS IENC API](https://www.eurisportal.eu/swagger/docs/IENC_v3)). In RD New (EPSG:28992): north (cell 1R7HD002) from (88785, 412874) to (88808, 412630) (checked against an aerial photo: the green light stands on the head of the harbour mole), south (cell 1R7788XI) from (86036, 410796) to (86197, 410605) (checked against an aerial photo: both lights stand on a mole head). | A line per side |
| `waiting_area_start`, `waiting_area_end` | A stop of the vessel inside a waiting area | Stops, FIS berths with category `WAITING_AREA` |
| `chamber_entry`, `chamber_exit` | The position enters or leaves a chamber polygon | Positions or segments, FIS lock chambers |
| `lock_departure` | The vessel leaves the approach area on the other side | As for arrival |

## Events per lockage

A lockage is a set of vessels that are in the same chamber at the same time and sail in the same direction.

| Event | Estimate from AIS |
|---|---|
| `lockage_start` | The last `chamber_entry` of its vessels |
| `lockage_end` | The last `chamber_exit` of its vessels |

A vessel has overligtijd if a lockage in its direction, in the chamber it used in the end, started between its arrival and the start of its own lockage. A lockage it missed in another chamber is not counted, so the overligtijd is a lower bound. AIS does not show why a vessel was left behind.

## Usage

```bash
ais-colab events polygon-entry-exit segments.geoparquet --polygons-file chambers.geoparquet -o chamber_events.geoparquet
ais-colab events lock-passages chamber_events.geoparquet --arrivals-file arrivals.parquet -o lock_passages.parquet
```

The result has one row per vessel and chamber passage. `--arrivals-file` (columns `MMSI`, `event_time`) is optional; without it there are only lockages and schuttijd.

## Relation to OpenTNSim

[OpenTNSim](https://github.com/TUDelft-CITG/OpenTNSim) logs the phases of a simulated lock passage, for example `Waiting for lock operation start` and `stop`, and `Lock gate closing`, `Lock levelling` and `Lock gate opening`. AIS does not show the gates or the levelling, so from AIS only the schuttijd as a whole can be compared.

## Limitations

- Recreational vessels for the Jachtensluis Volkeraksluizen turn off at the harbour lights (signs *sport*) and probably do not cross the arrival lines; they need lines of their own.
- AIS reception in a lock chamber is often poor, so entry and exit flicker (see `merge_gap_minutes`).
- The position is that of the antenna. The stern passing the gate needs the offsets of the antenna to bow and stern, which the national data does not have. Its lengths and beams are rounded to 10 m, so whether a vessel still fitted in a lockage cannot be decided. Report times in whole minutes.
- The end of the wachttijd is when all vessels are in, which is estimated from the last vessel seen. A vessel without AIS is missed.
- Position errors shift time between wachttijd and schuttijd. In a test on one day at the Volkeraksluizen, extra noise (correlated over 2 minutes) of 10 m moved the mean schuttijd by about 1.5 minutes and 20 m by 4 minutes; the passeertijd hardly changed up to 20 m. At 40 m the detection broke down. A constant offset and missing messages were not tested.
- A stop is not the same as waiting: the wachttijd starts on arrival and includes slow sailing and sailing in. The `stopped_time` of the [edge travel times](speed_maps.md#edge-travel-times) is therefore not the wachttijd.
