# Risk is not benefit: a small causal ML pilot

Can a model that identifies high-risk patients also identify those most likely to benefit from an intervention? This portfolio pilot extends the theme of clinical model evaluation from my master's thesis and is inspired by Feuerriegel et al.'s [Causal machine learning for predicting treatment outcomes](https://arxiv.org/abs/2410.08770) (Nature Medicine, 2024).

**Data:** entirely synthetic. No patient records, disease-specific parameters, actual treatments or clinical recommendations.

## Approach

- Simulate an adverse binary endpoint with a baseline severity score, age-like covariate, biomarker and confounder. The biomarker modifies the hypothetical intervention's effect.
- Fit two logistic regression outcome models, one per observed treatment group (a simple T-learner), on 5,000 simulated observations. Estimate benefit as the difference between predicted untreated and treated event probabilities.
- On 3,000 independently simulated test observations, select the same 25% of individuals using random allocation, baseline risk, estimated benefit or the oracle (known simulated benefit).
- Repeat with 12 random seeds, then omit one confounder to examine how treatment effect estimates change. The simulator's known potential-outcome probabilities are used only for evaluation, not fitting.

## Results

![Synthetic benchmark](results/policy_comparison.png)

| Ranking | All confounders observed | One confounder omitted |
|---|---:|---:|
| Random | 21.67% | 21.67% |
| Predicted untreated risk | 20.58% | 20.64% |
| Estimated benefit | 16.10% | 16.25% |
| Oracle | 16.05% | 16.05% |

Values are expected adverse-event rates across the simulated test populations, averaged over 12 seeds, with identical allocation capacity (figure error bars: one standard deviation across seeds). The no-intervention reference is 20.08%. Omitting the confounder increases treatment-benefit RMSE from 0.0300 to 0.0837 even though the ranking-based outcome changes little in this particular simulation.

This illustrates why risk discrimination, treatment-effect accuracy and decision outcomes are separate evaluation questions. The results are properties of the chosen simulation, not estimates of clinical effects.

## Reproduce

Tested with Python 3.12.16 and the dependency versions in requirements.txt.

```bash
pip install -r requirements.txt
python run_pilot.py
```

The script generates the per-seed and summary CSV files and the figure in `results/`.

## Limitations and next question

The T-learner is deliberately simple and the synthetic outcome model is favorable to logistic regression. Real observational data may violate exchangeability, overlap or model assumptions; this pilot cannot establish treatment effects in medicine. I'd like to explore how sensitivity analysis and uncertainty quantification could help a clinical team interpret estimated benefit.

Implementation was AI-assisted; the simulation, assumptions and evaluation are documented for review and reproducibility.
