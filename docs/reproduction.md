# Reproducing the experiments

Run these commands from the repository root after the [quick start](../README.md#quick-start). The saved Q-tables are sufficient for evaluation. The commands below write to the same paths as the archived results.

## Replay and summarize the saved policies

```sh
python -m src.run_experiments validation --k 7
python -m src.run_experiments test --k 3
python -m src.run_experiments test --k 7
python -m src.run_experiments test --k 14
python -m src.run_experiments duration_600s --k 7
python -m src.summarize_test --k 7
python -m src.analysis.analyze_paired_waits
```

The evaluator writes `episodes.csv` and `episodes.json` under `results/experiments/k<K>/<split>/`. Each test split contains 320 rows from 20 scenarios × two conditions × eight policies (two baselines and six trained agents). The paired analysis reads all four test CSVs and writes [one row per scenario and experiment](../results/experiments/paired_waits.csv).

The summary command prints a Markdown table. Set `--k` to select a cap, add `--split duration_600s` for the long disruption, or use `--output PATH` to write the table to disk.

## Retrain a policy variant

```sh
python -m src.train --k 7
python -m src.train --k 7 --history
```

Each command trains three agents for 2,000 episodes each. At K = 7, the current tables and validation curves are in `results/` and the history files are in `results/history/`. For K = 3 or 14, use the same commands with the desired cap. The corresponding folders are `results/k<K>/current/` and `results/k<K>/history/`.

## Figures, checks and follow-ups

| Command | What it produces or checks |
| --- | --- |
| `python -m src.plots.plot_k7_results` | Waiting-time comparison and two incident figures in the K = 7 test folder. Reads the episode CSV and replays the selected incident. |
| `python -m src.analysis.analyze_saturation --k 7` | Replays the saved policies and writes saturation rates and a figure. Also accepts K = 3 or 14. |
| `python -m src.plots.plot_learning_curve` | Plots the default saved validation curves. |
| `python -m src.checks.check_disruption` and `python -m src.checks.check_history` | Check paired arrivals and disruption sampling, then trend boundaries and episode reset. |
| `python -m src.checks.check_bins` | Regenerates the K = 7 validation bin counts in `validation/bin_counts.csv`. |
| `python -m src.plots.plot_bin_counts` | Draws the bin occupancy heatmap from the validation bin counts. |
| `python -m src.DeltaW` | Prints the validation waiting increments used to choose the reward scale. |
| `python -m experiments.rule_thresholds` | Sweeps thresholds on validation and evaluates the selected rules on the original test seeds. |
| `python -m experiments.history_windows` | Reuses the six-interval policies and trains 18 longer-window policies. Writes the comparison to `results/sensitivity/history_windows.csv`. |
