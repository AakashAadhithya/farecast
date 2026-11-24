# FareCast user manual

FareCast tells you, before you get in a yellow taxi in New York City, roughly what the ride will
cost and how long it will take. You don't need an account or any technical knowledge.
The same guide is built into the app under **How to use** in the left-hand menu.

Open the app at **http://localhost:8501** (or the address your operator gave you).

## Get an estimate

On the **Estimate a trip** page:

1. **Pickup area.** Click the box and start typing a neighbourhood or landmark, for example
   "Times Sq" or "Midtown". The list narrows as you type; click the area you mean.
2. **Drop-off area.** Do the same for where you are going, for example "JFK Airport".
3. **Pickup date** and **Pickup time (New York).** They start at a few minutes from now. Change
   them to plan a trip for later. Times are always New York time.
4. **Passengers.** Use the minus and plus buttons (1 to 6).
5. Press **Estimate fare and time**. The result appears below the form, usually within a second.

## Read the result

- **Fare before tip** is the most likely price. It includes the meter fare and the usual
  surcharges and tolls for that route, but not your tip.
- **Usually … to …** under it is the range where 8 out of 10 similar real trips ended up.
  Traffic and the exact route the driver takes cause the difference.
- **Trip time** works the same way, in minutes.
- **Why this price** starts from the cost of a typical trip and shows, as bars, what moves your
  estimate: blue bars raise the fare (for example the distance between the areas or rush hour),
  orange bars lower it.
- The small line under the chart names the model version that answered, for the curious.

## Tell us what you actually paid

Under **Took this trip?**, type the fare you paid (before tip), and the trip time if you know
it, then press **Send actual fare**. This is optional. It lets FareCast check its accuracy on
real trips and warns the team when estimates start to drift.

## If something goes wrong

| Message | What it means | What to do |
|---|---|---|
| Choose both a pickup and a drop-off area from the lists. | One of the areas is still empty. | Click each box and pick an area. |
| No estimate this time: The prediction service is starting up or unavailable. | The estimator is restarting, often to load a newer model. | Wait a minute and press the button again. |
| … FareCast cannot be reached right now … | The app can't reach its server. | Wait a minute; if it persists, ask the operator to check FareCast is running. |
| Taxi areas could not be loaded … | The data pipeline hasn't been run yet on this installation. | The operator runs it once (see below). |
| Enter the fare you paid, between 1 and 1,000 dollars. | The fare box is empty or zero. | Type the fare, then send it again. |

## For operators: the Pipeline console

Open **Pipeline console** from the left-hand menu. The lower part of the page refreshes itself
every 10 seconds.

- **Operator key and actions.** Type the operator key (`FARECAST_API_KEY` in `.env`) in the
  password box and press Enter; it is kept only while this browser tab is open. Then:
  **Run the pipeline** brings everything up to date, **Retrain on newest data** moves the
  training window forward, and **Check this month for drift** treats the chosen month as new
  data. Each button queues a job for the pipeline worker, which must be running (`make worker`);
  the worker runs it as a DVC experiment.
- **Tool buttons** open MLflow (experiments and model versions), Grafana (live dashboard),
  Prometheus alerts, the API reference and the Data Docs (data validation results).
- **Pipeline** draws each step from downloading taxi data to checking drift. Green boxes
  succeeded on their last run, vermillion boxes failed (hover for the error), grey boxes have
  not run yet. Each box shows how long the step took and how many rows per second it processed.
- **Model in service** shows which model version answers riders, the fallback version, the
  average errors on held-out trips and on rider reports, and whether the last training run was
  promoted. **Roll back to version …** switches to the previous version (you confirm in a
  small pop-up). The model server also rolls back by itself if a newly promoted version fails
  its first test request.
- **Drift check** compares the monitored month with the training data. Bars crossing the dashed
  line mean that part of the data has changed; the reasons are listed above the chart. When
  drift is found, an alert queues retraining automatically.
- **Jobs** and **Recent stage runs** list what ran, when, how long it took and any error.
- **Data quality** shows, per month, how many trips were read, how many were Flex Fare trips
  (pre-arranged, out of scope for FareCast), how many failed a quality rule or were duplicates,
  how many clean trips remain, and whether the month passed the data checks ("hard"
  expectations must pass; "soft" ones only warn). **Open Data Docs** shows the full check results.
- **Show the live Grafana dashboard here** embeds the monitoring dashboard in the page. If your
  operator serves the app over HTTPS, this is a button that opens the dashboard in a new tab.

## Starting and stopping FareCast (operators)

```bash
make up        # start all services
make worker    # start the pipeline worker (keep this terminal open)
make down      # stop all services; data is kept
```

First-time setup is in the README (`make setup`, `make mlflow`, `make pipeline`, `make up`).

## Good to know

- Estimates come from yellow-taxi trip records published by the NYC Taxi & Limousine
  Commission. They are estimates, not quotes.
- FareCast does not collect names, accounts or locations; it stores only the areas, time and
  fare you enter.
