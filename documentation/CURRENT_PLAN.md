# Live training monitoring and validation metrics plan

## Goal
Extend `train_model` with fixed, reproducible training/validation metric evaluation and live plots. Keep existing model objectives, training updates, inference, and checkpoint schema. The evaluator is model-agnostic: each `train_model` call supplies its named loss components and endpoint evaluator, and keeps its own history and output files.

## Evaluation schedule and data
- Keep `validation_every = 10` unchanged. Evaluate before updates at epoch 0, then every `validation_every` epochs. Use those same events for metric recording, live plot updates, and early stopping.
- Call one `evaluate_training_metrics` function at each event. It computes the metrics supported by that run and returns named train/validation values.
- Keep `validation_max_cells = 512` and `validation_n_timesteps = 64` as `evaluate_training_metrics` settings and use them only inside that function: the cell cap for fixed, reproducibly sampled train/validation subsets and the timestep count for endpoint ODE integration. If a held-out population has fewer than 512 cells, use all of its cells and use that count for the corresponding source and training evaluation subsets. `train_model` and early stopping use only the metrics returned by the function, not these settings directly.
- Keep selected source and target cells, evaluation seeds, RBF bandwidth, and ODE solver settings fixed across evaluation events. Generate endpoints by integrating the learned flow from normalized time 0 to 1 and compare them with the corresponding final-time target population.
- Compute evaluation without gradients, keep evaluation randomness separate from the training RNG, and reuse generated endpoints across applicable metrics.

## Metrics
Compute distribution metrics in the model output space (currently standardized 2D PHATE coordinates).

| Metric | Train | Validation |
|---|:---:|:---:|
| `flow_matching_loss` (CFM loss) | Yes | Yes |
| `score_matching_loss` (when supplied by a training method) | Yes | Yes |
| Multiscale Gaussian RBF-MMD² | Yes | Yes |
| Empirical EMD / Wasserstein-1 | No | Yes |
| Wasserstein-2 | No | Yes |
| Correlation matrix error | No | Yes |
| Mean error | No | Yes |

- **Losses:** compute the existing named training objective on fixed train and held-out inputs. Use semantic names (`flow_matching_loss`, optional `score_matching_loss`), never positional `loss_1`/`loss_2` slots. Compatible model runs supply the named losses they compute.
- **Multiscale Gaussian RBF-MMD²:** average equally weighted RBF kernels with bandwidth multipliers `[0.25, 0.5, 1, 2, 4]`. Estimate the base bandwidth once from median pairwise distance in the fixed training target sample and reuse it for train and validation.
- **EMD / W1:** exact empirical Wasserstein-1 with Euclidean ground costs.
- **W2:** square root of the optimal empirical transport cost with squared Euclidean costs.
- **Correlation matrix error:** Frobenius norm between generated and target Pearson correlation matrices, excluding diagonal entries. Exclude features constant in either sample from both matrices; report unavailable if fewer than two variable features remain.
- **Mean error:** root mean squared difference between generated and target feature means.

## Live plots and saved figures
- Update plots automatically after each evaluation without blocking training. Show training and validation curves together when both are available.
- Keep separate plots for flow/score losses, multiscale RBF-MMD², correlation error, and mean error. Plot validation W1 and W2 together. Mark the best-checkpoint epoch on the RBF-MMD² plot.
- Support optional `log_loss` and per-metric log-scale plotting arguments, defaulting to linear axes and applying log scale only when requested and all values are positive.
- After training and any best-checkpoint restore, have `train_model` call `plot_training_history` as its final step. Save the final state of that run's metric plots beside its checkpoint as `<checkpoint_stem>_training_metrics.png`. Each call saves its own files; no histories or model state are shared across runs.
- Persist the complete metric histories, evaluation epochs, and best-checkpoint epoch in a machine-readable sidecar beside the checkpoint. Restore histories on resume and discard entries after the checkpoint's saved step/epoch.
- Reuse existing plotting/experiment utilities where available; add no tracking dependency.

## Early stopping
- At each evaluation event, use the validation multiscale RBF-MMD² returned by that same `evaluate_training_metrics` call and recorded for that epoch as the sole early-stopping and best-checkpoint criterion. Do not use a previous event's value or a separately computed metric. EMD remains reported and never controls stopping.
- Minimize RBF-MMD². Keep patience (measured in evaluation events) and minimum improvement configurable.
- Save and restore the best checkpoint. Epoch 0 is eligible as the initial baseline; mark the best epoch on the live RBF-MMD² plot.

## Implementation touchpoints
- `examples/single_cell/train.py`: collect named loss values by epoch; call `evaluate_training_metrics` at epoch 0 and every existing validation event; update live plots; apply MMD²-based stopping; restore history and best checkpoint on resume; call `plot_training_history` as the final step before returning. Plot/evaluation work must not alter optimizer updates or training RNG state.
- `examples/single_cell/infer.py`: implement reusable fixed endpoint evaluation helpers: rename `evaluate_validation_mmd` to `evaluate_validation_rbf_mmd` and implement it as multiscale RBF-MMD²; add `evaluate_validation_emd` for W1, plus W2, correlation-error, and mean-error evaluators. `evaluate_training_metrics` combines the applicable helpers and returns named train/validation values.
- `examples/single_cell/single-cell_example_new.ipynb`: configure the existing evaluation parameters and use the shared monitoring for each model training call with compatible loss and endpoint evaluators.
- `tests/test_single_cell_helpers.py`: cover metric known-answer cases, small held-out populations, loss histories, epoch-zero/cadence behavior, resume history, RNG-state preservation, live/final plot outputs, and MMD²-only early stopping.

## Validation
- Run focused tests for changed helpers.
- Check notebook structure and source-level invariants, plus `git diff --check`.
- Run the notebook through the Jupyter validation workflow before claiming end-to-end success.

## Out of scope
- New post-training analyses beyond saving the final state of the live metric plots.
- Changes to model objectives, inference analysis, or checkpoint contents/schema.
