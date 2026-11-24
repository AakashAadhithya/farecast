# FareCast user manual

FareCast tells you, before you get in a yellow taxi in New York City, roughly what the ride will
cost and how long it will take. You don't need an account or any technical knowledge.
The same guide is built into the app under **How to use**.

Open the app at **http://localhost:8080** (or the address your operator gave you).

## Get an estimate

1. **Pickup area.** Click the box and start typing a neighbourhood or landmark, for example
   "Times Sq" or "Midtown". Pick one of the suggestions that appear.
2. **Drop-off area.** Do the same for where you are going, for example "JFK Airport". If you
   typed them the wrong way round, press **Swap pickup and drop-off**.
3. **Pickup time.** It is set to a few minutes from now. Press **Now** to reset it, or choose
   another date and time to plan ahead. Times are New York time.
4. **Passengers.** Use the minus and plus buttons (1 to 6).
5. Press **Estimate fare**. The result appears on the meter panel, usually within a second.

## Read the result

- **Fare before tip** is the most likely price. It includes the meter fare and the usual
  surcharges and tolls for that route, but not your tip.
- **Usually … to …** is the range where 8 out of 10 similar real trips ended up. Traffic and
  the exact route the driver takes cause the difference.
- **Trip time** works the same way, in minutes.
- **Why this price** starts from the cost of a typical trip and shows what moves your
  estimate up or down: the distance between the areas, rush hour, an airport, and so on.

## Tell us what you actually paid

After your ride, type the fare you paid (before tip) under the estimate and press
**Send actual fare**. This is optional. It lets FareCast check its accuracy on real trips and
warns the team when estimates start to drift.

## If something goes wrong

| Message | What it means | What to do |
|---|---|---|
| Choose a pickup area from the list. | The text doesn't match an area. | Start typing again and click a suggestion. |
| The prediction service is starting up or unavailable. | The estimator is restarting, often to load a newer model. | Wait a minute and press Estimate fare again. |
| Can't reach the FareCast service. | The app can't reach its server. | Check your connection, or ask the operator to check FareCast is running. |
| Areas could not be loaded. | The data pipeline hasn't been run yet on this installation. | The operator runs it once (see below). |

## For operators: the pipeline console

Open **Pipeline console** from the top menu.

- **Pipeline** draws each step from downloading taxi data to checking drift. Green borders
  mean the last run succeeded, red means it failed (hover for the error), dashed means it hasn't
  run yet. Each box shows how long the step took and how many rows per second it processed.
- **Model in service** shows which model version answers riders, its average error on held-out
  trips and on rider reports, and whether the last training run was promoted.
  **Roll back** switches to the previous version if the new one misbehaves.
- **Drift check** compares the newest month of trips with the training data. Bars crossing the
  line mean that part of the data has changed. When drift is found, an alert queues retraining
  automatically.
- **Run the pipeline** needs the operator key (`FARECAST_API_KEY` in `.env`).
  **Run pipeline** brings everything up to date, **Retrain on newest data** moves the training
  window forward, and **Check this month for drift** treats the chosen month as new data.
  Jobs run on the pipeline worker, which must be running (`make worker`).
- **Jobs** and **Recent stage runs** list what ran, when, how long it took and any error.
- **Tools** opens MLflow (experiments and model versions), Grafana (live dashboards),
  Prometheus (alerts) and the API reference. **Show live dashboard here** embeds Grafana.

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
