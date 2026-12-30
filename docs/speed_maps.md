# Speed maps

Speed maps show how fast vessels sail, and where. There are several products, because "speed" can be measured in more than one way. This page explains the difference first and then describes the products.

All speeds are speeds over ground: they include the river current.

## Three speeds

| Speed | How it is measured | What it describes |
|---|---|---|
| **Reported speed** (`sog`) | Sent by the vessel itself with its position. In knots. | The speed at one moment |
| **Reconstructed speed** (`speed_mps`) | Distance between two positions divided by the time between them. In m/s. | The speed over one short step |
| **Travel speed** (`effective_speed_mps`) | Length of a network edge divided by the time taken to sail it. In m/s. | The speed over a whole stretch, including any slowing down or waiting on the way |

Reported and reconstructed speed should agree for a sailing vessel. The reported speed is the more robust of the two: the reconstructed speed becomes far too high when a position jumps or two positions are very close in time, and it is currently assigned to the wrong segment ([issue #53](https://github.com/TUDelft-CITG/ais-colab/issues/53)).

## At a place or over a distance

A speed **at a place** is the speed of each vessel as it passes a cross-section or a node. A speed **over a distance** follows from the travel time between two points.

The two give different averages. To average speeds over a distance, average the travel times, not the speeds. A travel time computed as length divided by the median speed at one place ignores what happens along the way.

## Products

| Product | Place | Speed used | Unit of the statistics |
|---|---|---|---|
| Cross-section profiles | Position along a passage line | Reported | knot |
| Passage line summaries | Passage line | Reconstructed; reported as `sog_p50`, `sog_mean` | m/s; `sog_*` in knots |
| Node speeds | Network node | Reconstructed | m/s |
| Edge speeds | Network edge, per direction | Travel speed | m/s |
| Raster | Map cell | Not known | m/s |

The cross-section profiles and the [edge travel times](#edge-travel-times) are made by this package. The code for the other summaries, including the edge speeds in this table, is not yet in this repository, so their rows were derived by comparing the output files, not by reading the code. Those edge speeds appear to leave out passages with a stop, so their travel speed does not include waiting.

## Applications

| Application | Speed needed | Where | Also needed | Product |
|---|---|---|---|---|
| Loading of quays and dikes | Through water; high percentiles | Cross-section, with distance to the bank | Vessel dimensions, draught, water depth | Cross-section profiles |
| Collision risk | Over ground; full distribution | Places where vessels meet each other or objects | Traffic intensity, mass, encounters | Cross-section profiles, encounter events |
| Route planning (EURIS) | Travel speed; expected value and spread | Network edge, per direction | River discharge, lock passage times | Edge speeds |
| Network models ([OpenTNSim](https://github.com/TUDelft-CITG/OpenTNSim), BIVAS) | Travel speed; distribution | Network edge and node | Lock passage times, vessel class | Edge and node speeds |
| Emissions | Through water; distribution | Network edge | Time spent, vessel class, draught | Edge speeds, combined with current |
| Fairway maintenance (for example squat) | Through water; high percentiles | Cross-section and position across it | Draught, water depth | Cross-section profiles |
| Use of quays and berths (stop detection) | Over ground, near zero; used to detect stops | Quays, berths, anchorages | Stop duration, vessel class | Stop table |

### Speed through water

AIS gives speed over ground. Loading of banks, squat and emissions depend on the speed through water, which is the speed over ground corrected for the current. That requires the flow velocity at the place and time of each event, for example from river discharge time series with a hydraulic model. The package does not do this yet ([issue #55](https://github.com/TUDelft-CITG/ais-colab/issues/55)).

### Missing vessel data

Draught and mass are needed by several applications. Draught is often not filled in AIS data, and AIS does not contain mass.

Edge and reconstructed speeds contain implausibly high values. Check the distribution before using their mean or upper percentiles.

## Edge travel times

For every network edge and direction, this table splits the travel time into sailing and lying still.

```bash
ais-colab speed-maps edges node_events.geoparquet --stops-file stops.geoparquet \
    --edges-file edges.geoparquet -o edge_travel_times.parquet
```

A passage is two successive node events of a vessel at the two ends of an edge, also if the vessel stopped in between. `direction` is `forward` from `source` to `target` of the edge and `reverse` the other way. The table has one row per edge, direction and vessel group, plus the group `all`. Units and descriptions are stored as field metadata.

`travel_speed` includes the stops, `sailing_speed` does not. Both follow from the mean travel time.

Limitations:

- The mean travel time, and so `travel_speed`, depends strongly on `--max-duration-s` (default 12 hours), because a vessel moored overnight near an edge counts as waiting. On one lock edge the mean for cargo vessels and tankers went from 56 minutes with a limit of 4 hours to 108 minutes with 48 hours. The median travel time (50 minutes) and the sailing time (31 minutes) hardly changed.
- Speeds on short edges can be implausibly high.
- A move between two nodes that are not joined by an edge is left out, for example when a node event is missing.

## Cross-section speed profiles

![Speed profiles for both sailing directions along a passage line, drawn as stacked bars on an aerial image](images/velocity-profile.png)

*Aerial photo: [Beeldmateriaal Nederland](https://www.beeldmateriaal.nl/) via [PDOK](https://www.pdok.nl/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); speed profiles and legend added.*

A passage line is a line across a fairway. For every short stretch of that line, the profile shows how many vessels crossed it, in which direction and at what speed.

### How to read the map

- **Bar position:** where on the passage line the vessels crossed, in bins of 10 m.
- **Bar side:** the bar points in the sailing direction. The two sides are the two directions.
- **Bar length:** the number of passages. The busiest bin of a passage line is 150 m long, so lengths cannot be compared between passage lines.
- **Colour:** speed, on the [mako](https://seaborn.pydata.org/tutorial/color_palettes.html) colour map from 0 (dark) to 14 knots (light).

### Creating the table

```bash
ais-colab events line-crossings segments.geoparquet --passage-file lines.geojson -o crossings.geoparquet
ais-colab speed-maps cross-section crossings.geoparquet --passage-file lines.geojson \
    --stops-file stops.geoparquet -o profiles.gpkg
```

Use the same passage line file for both commands, because positions and directions depend on how the lines are drawn. `--bin-width-m` sets the bin width.

### Stopped vessels

A vessel lying still on a passage line produces false passages, because its reported position jumps back and forth across it. Pass the detected stops with `--stops-file` (columns `MMSI`, `start_time`, `end_time`) to leave out passages during a stop. Without it, counts near moorings can be far too high.

The package does not yet write such a stop table: it detects stops only to split trajectories into trips.

### Data format

One row per passage line, direction, bin and vessel group. The geometry is the piece of the passage line covered by the bin.

| Column | Content |
|---|---|
| `PassageId` | Passage line |
| `direction` | `down` or `up`, see below |
| `vessel_group` | Vessel group, or `all` |
| `bin_start_m`, `bin_end_m` | Position along the passage line, from its first point (m) |
| `count` | Number of passages |
| `speed_count` | Number of passages with a known speed |
| `unique_vessels` | Number of different vessels |
| `speed_p05`, `speed_p50`, `speed_p95`, `speed_mean` | Speed percentiles and mean (knot) |
| `speed_counts` | Passages per speed class: 1 knot classes from 0, the last one is 20 knots and faster |
| `period_start`, `period_end` | First and last passage in the data used |

The speed is the speed over ground (`sog`) reported by the vessel, in knots as in AIS.

### Direction

`down` and `up` follow the drawing direction of the passage line: walking from its first to its last point, a `down` passage goes to the left and an `up` passage to the right. They only mean downstream and upstream if the passage line is drawn accordingly.

### QGIS styles

| Style | Shows |
|---|---|
| [`passage-speed-histogram.qml`](../qgis/passage-speed-histogram.qml) | One colour per bar: the median speed |
| [`passage-speed-histogram-stacked.qml`](../qgis/passage-speed-histogram-stacked.qml) | Each bar split by speed class (shown above) |

The bars are drawn in layer units. The table is in the local UTM zone, so these are metres.

### Limitations

- The observation period does not describe gaps in coverage, so counts are not yet intensities.
