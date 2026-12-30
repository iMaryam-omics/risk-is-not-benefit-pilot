"""Small synthetic causal ML benchmark; not clinical evidence or advice."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

OUT = Path(__file__).parent / "results"
SEEDS = range(42, 54)
FRACTION = .25

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def simulate(n, rng):
    severity, age, marker, u = rng.normal(size=(4, n))
    x = np.column_stack([severity, age, marker, u])
    # Hypothetical adverse endpoint probabilities under each intervention.
    base = -2 + 1.5 * severity + .4 * age + .1 * marker + .65 * u
    p0 = sigmoid(base)
    p1 = sigmoid(base + .25 - 1.6 * marker)
    propensity = np.clip(sigmoid(-.2 + .75 * severity + .35 * age + .9 * u), .10, .90)
    t = rng.binomial(1, propensity)
    y = rng.binomial(1, np.where(t == 1, p1, p0))
    return x, t, y, p0, p1

def top_fraction(score):
    selected = np.zeros(len(score), dtype=bool)
    k = int(FRACTION * len(score))
    selected[np.argsort(score)[-k:]] = True
    assert selected.sum() == k
    return selected

def fit_t_learner(x, t, y, test):
    models = [LogisticRegression(max_iter=1000).fit(x[t == a], y[t == a]) for a in (0, 1)]
    return [m.predict_proba(test)[:, 1] for m in models]

def run():
    OUT.mkdir(exist_ok=True)
    records, scatter = [], None
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x, t, y, _, _ = simulate(5000, rng)
        xt, _, _, p0, p1 = simulate(3000, rng)
        truth = p0 - p1
        random_policy = top_fraction(rng.random(len(xt)))
        for scenario, cols in [('All confounders observed', [0,1,2,3]), ('One confounder omitted', [0,1,2])]:
            r0, r1 = fit_t_learner(x[:,cols], t, y, xt[:,cols])
            gain = r0 - r1
            policies = {'Random':random_policy, 'Risk ranking':top_fraction(r0),
                        'Benefit ranking':top_fraction(gain), 'Oracle': top_fraction(truth)}
            for name, mask in policies.items():
                records.append({'seed':seed,'scenario':scenario,'policy':name,
                                'expected_event_rate':np.where(mask,p1,p0).mean(),
                                'untreated_event_rate':p0.mean(),
                                'benefit_rmse':np.sqrt(np.mean((gain-truth)**2)),
                                'mean_benefit_bias':np.mean(gain-truth),
                                'treatment_fraction':mask.mean()})
            if seed == 42 and scenario == 'All confounders observed':
                scatter = (p0, truth)
    df = pd.DataFrame(records)
    df.to_csv(OUT/'per_seed.csv', index=False)
    summ = df.groupby(['scenario','policy'], sort=False).agg(
        mean_event_rate=('expected_event_rate','mean'), sd_event_rate=('expected_event_rate','std'),
        untreated_event_rate=('untreated_event_rate','mean'),
        benefit_rmse=('benefit_rmse','mean'), mean_benefit_bias=('mean_benefit_bias','mean'),
        treatment_fraction=('treatment_fraction','mean')).reset_index()
    summ.to_csv(OUT/'summary.csv',index=False)
    print(summ.round(4).to_string(index=False))
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    axes[0].scatter(*scatter,s=7,alpha=.25,color='#1f6790',edgecolors='none')
    axes[0].axhline(0,color='#89949b',lw=1)
    axes[0].set(xlabel='True untreated event probability',ylabel='True absolute benefit (p0 − p1)',
                title='High risk is not necessarily high benefit')
    names=['Random','Risk ranking','Benefit ranking','Oracle']
    for i,scenario in enumerate(['All confounders observed','One confounder omitted']):
        s=summ[summ.scenario==scenario].set_index('policy').loc[names]
        axes[1].bar(np.arange(4)+(.34*(i-.5)),100*s.mean_event_rate,width=.34,
                    yerr=100*s.sd_event_rate,capsize=2,color=['#1f6790','#d3a56c'][i],label=scenario)
    axes[1].set_xticks(range(4),names,rotation=16,ha='right')
    axes[1].set(ylabel='Expected adverse events (%)',title='Equal hypothetical allocation (25%)')
    axes[1].legend(frameon=False,fontsize=8)
    axes[1].set_ylim(0, None)
    fig.suptitle('Synthetic benchmark only • 12 independent simulations',fontweight='bold')
    fig.savefig(OUT/'policy_comparison.png',dpi=180)
    plt.close(fig)

if __name__ == '__main__':
    run()
