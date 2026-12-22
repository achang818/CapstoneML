# Report Draft: Predictive Modeling of Ongoing Journeys and Forecasting Orders Shipped

## 1. Predictive modeling of ongoing journeys

### Task description
The goal is to predict the probability that an ongoing journey will eventually reach `order_shipped`. In this project, a journey is a sequence of user events ordered by timestamp. At prediction time, only the observed prefix of the journey is available, so the model must infer future outcome from partial history.

### Cutting strategy for completed journeys
The code uses the same journey-labeling logic as the rest of the project:
- A journey is labeled **successful** if it contains `order_shipped`.
- A journey is labeled **unsuccessful** if it does not contain `order_shipped` and has been inactive for at least `data.inactivity_days_for_unsuccessful` days (60 by default) relative to the latest timestamp in the dataset.
- Journeys that are neither finished nor inactive enough are treated as **ongoing** and excluded from supervised training.

For the LSTM pipeline, the training set is further augmented by truncating finished journeys at random time points, while preserving a minimum amount of history. That is handled in `preprocessing.truncate_journey_by_time`, which cuts by timestamp rather than by a fixed number of events. This makes the model more realistic for ongoing-journey inference because the model sees prefixes of different lengths.

### Modeling approach
There are two main modeling approaches in the codebase:
- **LSTM classifier** in `train.py`, which uses packed variable-length sequences, time-gap features, elapsed-time features, calendar features, a CNN front-end, and a bidirectional LSTM. This is the stronger predictive model.
- **3rd-order semi-Markov baseline** in `semimarkov3.py`, which models `P(order_shipped within k | last three events, gap bin, optional age/session bins)` using an interpolated backoff smoother.

The LSTM is more expressive because it can learn nonlinear dependencies across the whole prefix and time features. Its weakness is lower interpretability than the Markov baseline. The semi-Markov model is much easier to explain because its state is explicit (`context + gap bin`), but it can become sparse in a large state space, especially with many bins.

### Strengths and weaknesses
**Strengths**
- Both models operate on real journey prefixes, so the output is directly usable for ongoing users.
- The LSTM captures long-range sequence patterns and timing effects.
- The semi-Markov model is interpretable and can be visualized as context slices and collapsed transition views.
- The project already includes cached inference outputs, so forecasts can be generated efficiently.

**Weaknesses**
- The semi-Markov state space is large and sparse because it conditions on 3 previous events plus time bins.
- The LSTM is a black box relative to the Markov baseline.
- Both models depend on the correctness of the journey cut-off rule and the inactivity threshold.
- Very rare paths can be unstable, which is why smoothing/backoff and support thresholds are needed.

### Possible improvements
- Use a higher-capacity sequence model with attention or a Transformer.
- Add segmentation by cohort, channel, or product line to reduce heterogeneity.
- Tune the inactivity threshold and truncation strategy with a held-out validation split.
- Add calibration analysis so predicted probabilities better match observed success rates.
- For the semi-Markov model, reduce sparsity with coarser or learned bins, or marginalize the model to a lower-order view for reporting.

### Visualizations
Recommended visuals from the repository:
- Journey-level probability-over-time plots: [outputs/journey_208316987_1823319356_p_over_time.png](outputs/journey_208316987_1823319356_p_over_time.png)
- Another journey example: [outputs/journey_127554381_1841417290_p_over_time.png](outputs/journey_127554381_1841417290_p_over_time.png)
- Markov context heatmap: [outputs/markov3_presentation/top_context_slices/top_context_slices_heatmap.png](outputs/markov3_presentation/top_context_slices/top_context_slices_heatmap.png)
- Collapsed first-order heatmap: [outputs/markov3_presentation/collapsed_first_order/collapsed_first_order_heatmap.png](outputs/markov3_presentation/collapsed_first_order/collapsed_first_order_heatmap.png)

## 2. Forecasting the number of orders shipped

### Task description
The goal here is not just to predict a binary label for a single journey, but to forecast how many ongoing journeys are expected to reach `order_shipped`.

A simple and defensible way to do this is to treat each ongoing journey’s predicted probability of success as its expected contribution to the future shipped count. Summing those probabilities gives the expected number of orders shipped among the current ongoing journeys.

### Modeling approach
The code exports per-journey forecasts in:
- [outputs/ongoing_predictions.csv](outputs/ongoing_predictions.csv) for the LSTM model
- [outputs/ongoing_predictions_markov3.csv](outputs/ongoing_predictions_markov3.csv) for the Markov baseline

Each row contains `id` and `order_shipped`, where `order_shipped` is the predicted probability of eventual shipment.

From the saved outputs in this workspace:
- LSTM forecast set: 158,325 ongoing journeys, expected shipped orders = **23,519.7**
- Markov-3 forecast set: 123,467 ongoing journeys, expected shipped orders = **3,784.7**

These values are just the sums of the predicted probabilities across all ongoing journeys.

### Quantification of forecast quality
The Markov-3 tuning results provide out-of-sample forecast quality on held-out journeys. Best results in `outputs/markov3_tuning_results.csv` were:
- `horizon_k = 5`
- `backoff_k3 = 50`, `backoff_k2 = 50`, `backoff_k1 = 50`
- `Brier score = 0.00665`
- `log loss = 0.03215`
- evaluation size = 158,325 journeys
- positive rate = 0.00030

On the balanced evaluation table (`outputs/markov3_tuning_results_balanced.csv`), the same hyperparameters gave:
- `Brier score = 0.06357`
- `log loss = 0.23938`
- evaluation size = 4,892 journeys
- positive rate = 0.00961

Interpretation:
- The very low Brier score on the full set is driven partly by the extreme class imbalance.
- The balanced table is more informative for how well the model separates successes from failures.
- The backoff smoother is important because without it the high-order context space would be too sparse.

### Strengths and weaknesses
**Strengths**
- Forecasts are probabilistic, so they can be aggregated into expected counts.
- The model is operationally simple: every ongoing journey gets a score.
- The Markov baseline is easy to explain and cheap to run.

**Weaknesses**
- The expected count is only as good as the calibration of individual journey probabilities.
- The Markov version can underfit long-range patterns.
- The forecast does not explicitly model external business drivers like promotions or seasonality unless they appear indirectly in the event sequences.

### Possible improvements
- Add calibration plots and isotonic/Platt calibration if probabilities are miscalibrated.
- Forecast counts by cohort or channel, then aggregate to a total.
- Use a time-aware count model on top of journey probabilities to forecast shipped volume by day/week.
- Compare the LSTM and Markov forecasts against a simple historical baseline.

### Visualizations
Recommended visuals for this section:
- Forecast probability histogram: [outputs/forecast_summary/forecast_probability_histogram.png](outputs/forecast_summary/forecast_probability_histogram.png)
- Expected shipped orders comparison: [outputs/forecast_summary/expected_shipped_comparison.png](outputs/forecast_summary/expected_shipped_comparison.png)
- Example journey forecasts over time:
  - [outputs/journey_208316987_1823319356_p_over_time.png](outputs/journey_208316987_1823319356_p_over_time.png)
  - [outputs/journey_-101284238_286408664_p_over_time.png](outputs/journey_-101284238_286408664_p_over_time.png)

## 3. Short conclusion
The codebase supports two complementary views of the problem:
- A high-performance sequence model for ongoing-journey prediction.
- A transparent semi-Markov / Markov baseline that is easier to explain in a report.

For the report, the strongest story is that the LSTM gives the best direct predictive power, while the Markov/semi-Markov model gives the clearest interpretability and provides strong supporting visuals for how sequences lead to shipment.
