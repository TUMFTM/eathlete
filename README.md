# eATHLETE

![A cabless electric tractor approaches a semitrailer beneath a map of Germany’s freight hubs.](docs/images/eathlete-banner.png)

**electrified Autonomous Tractor Hubs for Logistics, Energy and Traffic Efficiency**

eATHLETE models electrified road freight transport with a focus on Germany. The goal is to enable an analysis of the effects of joint electrification and automation in logistics. Currently, this repository contains preprocessing and postprocessing for a large-scale fleet simulation. Extensions for charging location planning and electricity grid integration are planned. 

### Project status

| Component | Status |
| --- | --- |
| Fleet simulation | Available |
| Hub location | Planned; will follow |
| Grid integration | Planned; will follow |


### Automation configurations
eATHLETE compares three ways to operate battery-electric freight trucks. The configurations differ in where drivers are needed, where tractors swap, and when vehicles can charge.

- **SAE Level 0 (L0).** A driver handles the full trip. Charging stops account for required driver breaks.
- **SAE Level 4 (L4).** Drivers handle the regional legs at both ends. At each hub, the trailer is transferred between a manual tractor and an autonomous highway tractor. The autonomous tractor can charge at the hub while it is uncoupled from the trailer.
- **SAE Level 5 (L5).** An autonomous truck handles the full trip. Charging stops are planned without driver breaks.

![Three configurations for battery-electric freight transport: manual driving at SAE Level 0, manual regional legs and an automated highway leg with tractor swaps at hubs at Level 4, and fully automated transport at Level 5.](docs/images/260610_Automation_Configs.svg)


## Fleet simulation workflow

As simulation tool, an adapted MATSim version is used. The source code for that is available in a separate [repository](https://github.com/TUMFTM/eathlete-matsim). Since additional infrastructure is required to process the large amount of data that is required for country-wide fleet simulations (see [here](#requirements-and-setup)), the repository here is more intended to be a code documentation than a standalone tool.


![Fleet-simulation workflow from traffic flows, OpenStreetMap roads, and hub locations through network and order preparation, simulation, system optimization, and evaluation.](docs/images/260610_Approach.svg)

### Data Preparation

The links to the raw input data are provided in `data/raw`. The preprocessing pipeline is set up as follows:

1. **Build the road and hub networks.** Use OpenStreetMap roads and configured hub locations to build the highway and hub graphs. For each directed pair of distinct NUTS 3 regions in the study area, prepare a conventional route and a hub-based route with regional access and delivery legs. The route tables provide distances, travel times, and energy estimates.
2. **Turn freight flows into scheduled orders.** Distribute KBA freight flows to NUTS 3 regions and estimate empty return trips using loaded and unloaded journey statistics. Use GraphHopper truck routes to determine where cross-border trips enter or leave the study area, then consolidate the truncated flows. Assign departures using daily truck toll activity and hourly DT Cargo departure profiles.
3. **Prepare each scenario.** Calculate charging stops for direct trips using the scenario's battery and charging parameters, with driver breaks included for L0. For hub scenarios, calculate L4 trailer swap points. Write separate Parquet tables for hub orders, direct orders simulated in MATSim, and direct orders handled during evaluation. Generate the MATSim network, plans, vehicles, chargers, and configuration XML, plus a link travel-time CSV.

Graph and demand preparation is shared across scenarios. The different stages of traffic flow and routing data are stored in a database to avoid unnecessary recomputing. In GitLab CI, scenario jobs can run in parallel once their shared inputs are ready. More information on the required setup is provided [here](#requirements-and-setup).

### Simulation

The [adapted MATSim](https://github.com/TUMFTM/eathlete-matsim) runs on the preprocessed hub graph and simulation inputs. Auxiliary links represent coupling, uncoupling, charging, and parking at hubs. For L4 orders, the plans represent regional pickup and delivery using precomputed travel times, and the autonomous fleet handles the hub-to-hub legs. L0 and L5 orders that enter MATSim follow their planned stops with a vehicle assigned to each order. For more details, it is referred to this [repository](https://github.com/TUMFTM/eathlete-matsim).

Each scenario runs twice. The baseline uses 10,000 charger plugs per hub to measure charging demand without binding plug limits. Postprocessing reads peak simultaneous plug use at each hub from `hub_stats.parquet` and the peak active autonomous fleet from `active_vehicles.parquet`. The sizing step applies the configured factors to those peaks and keeps at least one plug per hub. The second run reuses the same orders, applies the new fleet and plug counts, and uses observed L4 loaded departures to allocate the initial fleet across hubs in evaluation runs. Its scenario ID ends in `_opt`.

### Postprocessing and Evaluation

After each MATSim pass, the event processor converts `0.events.xml.gz` into Parquet tables for order and vehicle tracking, active fleet size, hub activity, parking, and charging power. The baseline tables feed the sizing step. GitLab CI uses the optimized run for scenario comparisons.

Evaluation combines simulated events with the prepared order and route data, including direct orders handled outside MATSim. It compares order lead times and delays, loaded and empty mileage, fleet and driver requirements, and public and hub charging demand. It writes evaluation and operating-cost tables for the full workload and a long-haul subset. The cost calculation includes electricity, driver time, vehicle costs, and delays. The plotting job uses compact summaries to compare hub charging loads, regional order flows, and empty tractor relocations.


<a id="requirements-and-setup"></a>
## Requirements and setup

- **Python 3.12** and the repository's Python dependencies.
- **Java 21** for the included [MATSim JAR](eathlete/fleet_simulation/eathlete-matsim.jar).
- A configured **PostgreSQL database** with the required schema, source traffic data, and scenario/network/location configurations. Installing Python packages does not initialize the database.
- The required raw datasets and network configuration files under `data/`, or access to the configured SMB share for CI input preparation.
- A reachable **GraphHopper** service with the configured truck profile for route truncation. Its URL, profile, and batching settings are in [preprocessing/config.py](eathlete/preprocessing/config.py).
- Network access to the elevation service and OSM extract source when rebuilding road networks.

The [Dockerfile](Dockerfile) provides the Python/Java runtime.

From the repository root, create and activate a virtual environment, then install dependencies:

```sh
python -m venv .venv
# Activate .venv using the command appropriate for your shell.
python -m pip install -r requirements.txt pyarrow Flask-Caching
```

Configure database access through environment variables or a local `.env` file:

```dotenv
DB_URL=<database-host>
DB_PORT=<database-port>
DB_NAME=<database-name>
DB_USER=<database-user>
DB_PASSWORD=<database-password>
```

Keep credentials out of version control. Configure the study area, reference year, networks, and scenario parameters before running; [scenario_generation.py](scripts/scenario_generation.py) defines scenario sets and replaces the database configuration for the selected mode when executed.

### Running with GitLab CI

The push-triggered [.gitlab-ci.yml](.gitlab-ci.yml) generates a child pipeline for the selected scenarios. The runners need Docker/container-registry access, database and routing connectivity, and SMB credentials configured as CI variables:

- Database: `DB_URL`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`.
- SMB: `SMB_HOST`, `SMB_SHARE`, `SMB_USERNAME`, `SMB_PASSWORD`, optional `SMB_DOMAIN`, and `SMB_RESULTS_SUBDIR`.

Select the workload through `.gitlab-ci.yml`:

| Setting | Values / purpose |
| --- | --- |
| `SCENARIO_SELECTION` | `testing`, `calibration`, `evaluation`, or one existing scenario ID |
| `RERUN` | Selects the starting point described below |
| `PLOT_EXPORT_FORMAT` | `png`, `pdf`, or `both` |
| `RESOURCE_TRACKING` | Collect job CPU, memory, and I/O reports when `true` |
| `RESOURCE_SAMPLE_INTERVAL_SECONDS` | Resource sampling interval in seconds |

#### Rerun modes

| `RERUN` | Behavior |
| --- | --- |
| `all` | Rebuild graphs and routes, refresh truncation and shared demand, then regenerate scenario data and run simulation/evaluation/plotting |
| `orders` | Reuse graphs; refresh truncation and shared demand, then regenerate scenario data and run simulation/evaluation/plotting |
| `scenarios` | Reuse graph/shared demand; regenerate scenario data and run simulation/evaluation/plotting |
| `evaluation` | Reuse simulation results; rerun evaluation and plotting |
| `plotting` | Reuse evaluation results; regenerate plots only |

Without a forced rerun, existing data is reused where available and missing data is generated. `orders` and `all` can be expensive because they refresh the complete truncation table. Database replacements commit atomically per stage; the whole pipeline is not one transaction.

Evaluation also prepares compact `results/plot_*.parquet` summaries for aggregate plots. A normal plot job downloads these summaries, evaluation tables, and map geometry; it does not download raw scenario inputs or outputs. After upgrading from results without these summaries, run `RERUN=evaluation` once before using `RERUN=plotting`.

The main hub charging time series shows L0, L4, and L5 in three vertically stacked panels with shared time and MW scales. Each uses the automation colors (L0 blue, L4 orange, L5 green), dashed/solid curves for its lowest/highest peak-load scenarios, and lighter shading between them. The planned grid-connection area is shaded gray. The legend identifies battery capacity and charging power. L4 and L5 also show a constant-load reference that preserves the energy under the high-peak scenario's summed-network curve, including idle periods; a thin dimension arrow labels the capacity reduction from peak to constant load as a percentage.

Normal evaluation plotting includes the regional-order-flow and relocation maps for the representative optimized L4 scenario, alongside the other evaluation plots. Calibration mode generates its calibration perspectives.

Detailed scenario plots are opt-in: `python -m scripts.fleet_simulation.ci_main plot --single-scenario` downloads the raw scenario outputs and generates only detailed plots. The local scenario command stops after generating scenario outputs.

See [prepared inputs](docs/prepared_inputs.md) for shared-input packaging and optimized-scenario transfers, and [resource tracking](docs/resource_tracking.md) for monitoring artifacts.

### Running locally

#### Try the bundled example

From the repository root, run the example with Java 21 and the project Python dependencies:

```powershell
python -m scripts.fleet_simulation.main --scenario-id s-example --mode evaluation
```

The example runs 100 orders on the `n-t01` test network: 30 manual L0, 40 hub-based L4, and 30 autonomous L5. It runs a baseline, sizes the chargers and autonomous fleet from observed demand, and runs an optimized pass. It needs no database, SMB share, GraphHopper service, or raw-data preprocessing. Leave `--rerun` unset.

The [example inputs](data/processed/fleet_simulation/input/s-example/) contain scenario settings, order and ETA tables, network files, travel times, and MATSim plans. The orders reuse routes from the existing test scenarios with staggered departures. Both passes generate their fleet, charger, and configuration XML in a temporary directory. Scenario Parquet outputs are written under `data/processed/fleet_simulation/output/evaluation/` in `s-example/` and `s-example_opt/`.

#### Run a database scenario

Run one configured scenario from the repository root with the database and local input datasets available.

```powershell
python -m scripts.fleet_simulation.main --scenario-id s-t04 --mode testing --rerun scenarios
```

The command runs a baseline simulation to size the fleet and chargers, then runs the optimized scenario and saves its outputs. Use the mode configured for the scenario. It defaults to `FLEET_SIM_MODE` or `evaluation`. Omit `--rerun` to reuse available inputs, use `--rerun orders` or `--rerun traffic_flow` to refresh shared demand, or use `--rerun all` for a full rebuild. GitLab handles batch evaluation and plotting.

Generated input and output files are stored under `data/processed/fleet_simulation/`, separated by mode and scenario. [filepaths_config.py](eathlete/filepaths_config.py) defines the paths. CI evaluation uses optimized scenarios with the `_opt` suffix.

#### Run a preprocessing stage on its own

Edit the settings in [scripts/preprocessing/main.py](scripts/preprocessing/main.py), then run `python -m scripts.preprocessing.main` from the repository root. Set `SCENARIO_ID` and `MODE` to an existing scenario and its mode.

- Set `STAGE = "hub-network"` to rebuild the shared highway and hub network and route tables.
- Set `STAGE = "orders"` to prepare shared demand for the scenario's location and reference year. Set `RERUN = "orders"` to refresh truncation and demand, or `"traffic_flow"` to refresh demand using the existing truncation routes.
- Set `STAGE = "scenario"` after preparing shared orders. Use `RERUN = "scenarios"` to regenerate the scenario inputs. Set `WRITE_MATSIM_INPUTS = False` to stop after the scenario database rows and order Parquet files. The script stops before launching MATSim.


