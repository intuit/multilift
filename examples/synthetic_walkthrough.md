# Evaluating a multi-treatment uplift model against the truth

A real experiment never reveals each customer's true uplift, so every evaluation metric is an
estimate you cannot check. This notebook uses `make_uplift_data`, a simulated marketing test whose
true uplift is known, to walk through the checks in `UpliftExploreEvaluator` and then grade them
against the truth.

1. Simulate a randomized test with three offers.
2. Fit a T-learner with `UpliftRegressorPipeline`.
3. Evaluate it on held-out customers, as you would on a real experiment.
4. Compare the estimates with the truth.
5. Repeat on two control worlds: one where every customer reacts the same way, and one where
   the data was not randomized.

The scenario is designed: the segments and costs are chosen so the lessons show up clearly, not
estimated from a real business. Every number is reproducible: the data, the split and the models
are seeded, and LightGBM runs in deterministic mode. The last cell checks each claim the text
makes and fails if one stops holding.

To run it, install the examples dependencies and start Jupyter from the repository root:

```shell
poetry install --with examples
poetry run jupyter lab examples/synthetic_walkthrough.ipynb
```

`make examples` re-runs the notebook and refreshes `synthetic_walkthrough.md`, the rendered copy
next to it.


```python
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from multilift.datasets import UpliftDataset, make_uplift_data
from multilift.uplift import UpliftRegressorPipeline
from multilift.uplift.eval import UpliftExploreEvaluator

warnings.filterwarnings("ignore", message="X does not have valid feature names")
pd.set_option("display.precision", 2)
plt.rcParams["figure.dpi"] = 150
SEED = 7
N_CUSTOMERS = 200_000
Z_95 = norm.ppf(0.975)
```

## 1. Simulate the experiment

200,000 customers are split at random four ways: no offer (control), a 20% discount, free
shipping, or loyalty points. The outcome is the seller's net revenue in the following 30 days.
Each offer costs money on every order it applies to, including orders that would have happened
anyway (20% of the order for the discount, $5 per order for free shipping, 5% for loyalty
points), and every contacted customer costs $1.50. So an offer only pays where it changes
behaviour.


```python
data = make_uplift_data(N_CUSTOMERS, outcome="continuous", random_state=SEED)
data
```




    UpliftDataset(n_samples=200000, n_features=10, outcome='continuous', arms=[control, discount, free_shipping, loyalty_points])




```python
data.X
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>tenure_months</th>
      <th>is_member</th>
      <th>frequency</th>
      <th>recency_days</th>
      <th>avg_order_value</th>
      <th>discount_affinity</th>
      <th>channel</th>
      <th>region</th>
      <th>noise_1</th>
      <th>noise_2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>25</td>
      <td>0</td>
      <td>5</td>
      <td>15</td>
      <td>43.42</td>
      <td>0.08</td>
      <td>web</td>
      <td>suburban</td>
      <td>-2.74</td>
      <td>-0.98</td>
    </tr>
    <tr>
      <th>1</th>
      <td>20</td>
      <td>0</td>
      <td>2</td>
      <td>30</td>
      <td>57.11</td>
      <td>0.04</td>
      <td>app</td>
      <td>urban</td>
      <td>-0.10</td>
      <td>0.72</td>
    </tr>
    <tr>
      <th>2</th>
      <td>17</td>
      <td>0</td>
      <td>2</td>
      <td>2</td>
      <td>43.88</td>
      <td>0.44</td>
      <td>app</td>
      <td>rural</td>
      <td>-1.27</td>
      <td>-0.62</td>
    </tr>
    <tr>
      <th>3</th>
      <td>26</td>
      <td>0</td>
      <td>1</td>
      <td>52</td>
      <td>61.71</td>
      <td>0.18</td>
      <td>store</td>
      <td>rural</td>
      <td>-0.47</td>
      <td>0.40</td>
    </tr>
    <tr>
      <th>4</th>
      <td>17</td>
      <td>0</td>
      <td>1</td>
      <td>101</td>
      <td>36.49</td>
      <td>0.35</td>
      <td>store</td>
      <td>urban</td>
      <td>1.06</td>
      <td>-1.30</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>199995</th>
      <td>30</td>
      <td>0</td>
      <td>2</td>
      <td>130</td>
      <td>33.78</td>
      <td>0.13</td>
      <td>app</td>
      <td>rural</td>
      <td>-1.01</td>
      <td>-0.53</td>
    </tr>
    <tr>
      <th>199996</th>
      <td>51</td>
      <td>0</td>
      <td>4</td>
      <td>12</td>
      <td>75.41</td>
      <td>0.36</td>
      <td>web</td>
      <td>urban</td>
      <td>0.08</td>
      <td>0.61</td>
    </tr>
    <tr>
      <th>199997</th>
      <td>18</td>
      <td>0</td>
      <td>4</td>
      <td>41</td>
      <td>47.20</td>
      <td>0.27</td>
      <td>web</td>
      <td>urban</td>
      <td>0.60</td>
      <td>-0.69</td>
    </tr>
    <tr>
      <th>199998</th>
      <td>35</td>
      <td>1</td>
      <td>5</td>
      <td>27</td>
      <td>43.00</td>
      <td>0.26</td>
      <td>web</td>
      <td>suburban</td>
      <td>1.10</td>
      <td>-0.02</td>
    </tr>
    <tr>
      <th>199999</th>
      <td>21</td>
      <td>0</td>
      <td>1</td>
      <td>27</td>
      <td>56.77</td>
      <td>0.43</td>
      <td>web</td>
      <td>rural</td>
      <td>-0.13</td>
      <td>-0.98</td>
    </tr>
  </tbody>
</table>
<p>200000 rows × 10 columns</p>
</div>




```python
data.y
```




    0         -1.50
    1         -1.50
    2         37.37
    3         -1.50
    4         20.28
              ...  
    199995     0.00
    199996    -1.50
    199997    -1.50
    199998    -1.50
    199999     0.00
    Name: net_revenue, Length: 200000, dtype: float64




```python
data.t
```




    0         loyalty_points
    1          free_shipping
    2               discount
    3          free_shipping
    4         loyalty_points
                   ...      
    199995           control
    199996     free_shipping
    199997    loyalty_points
    199998     free_shipping
    199999           control
    Name: treatment, Length: 200000, dtype: object



What each arm looks like, as an analyst would see it:


```python
arms = pd.DataFrame(
    {
        "customers": data.t.value_counts(),
        "bought (%)": (data.y > 0).groupby(data.t).mean() * 100,
        "avg net revenue ($)": data.y.groupby(data.t).mean(),
    }
).loc[list(data.mu.columns)]
arms
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>customers</th>
      <th>bought (%)</th>
      <th>avg net revenue ($)</th>
    </tr>
    <tr>
      <th>treatment</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>control</th>
      <td>49799</td>
      <td>13.41</td>
      <td>8.15</td>
    </tr>
    <tr>
      <th>discount</th>
      <td>50178</td>
      <td>16.33</td>
      <td>6.48</td>
    </tr>
    <tr>
      <th>free_shipping</th>
      <td>49863</td>
      <td>16.77</td>
      <td>6.92</td>
    </tr>
    <tr>
      <th>loyalty_points</th>
      <td>50160</td>
      <td>18.19</td>
      <td>9.16</td>
    </tr>
  </tbody>
</table>
</div>



Because the data is simulated we also know each offer's true average effect, shown here next
to the difference in means the experiment gives. Sending everyone the discount or free shipping
loses money on average:


```python
observed = data.y.groupby(data.t).mean()
pd.DataFrame(
    {
        "difference in means": observed.drop(data.control_name) - observed[data.control_name],
        "true average effect": data.ate,
    }
)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>difference in means</th>
      <th>true average effect</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>discount</th>
      <td>-1.66</td>
      <td>-1.89</td>
    </tr>
    <tr>
      <th>free_shipping</th>
      <td>-1.22</td>
      <td>-1.20</td>
    </tr>
    <tr>
      <th>loyalty_points</th>
      <td>1.02</td>
      <td>0.87</td>
    </tr>
  </tbody>
</table>
</div>



The averages hide who each offer works for. Under the true uplift, many customers are best
left alone, and each offer is the best choice for a group of its own:


```python
share = data.optimal_treatment().value_counts(normalize=True)
share.mul(100).round(1).rename("best choice for (% of customers)")
```




    optimal_treatment
    control           42.0
    loyalty_points    31.0
    discount          16.8
    free_shipping     10.2
    Name: best choice for (% of customers), dtype: float64



So the right offer for each customer, or none, is worth far more than any single offer for
everyone. This is the gap a model has to close:


```python
everyone = {f"everyone gets {name}": data.ate[name] for name in data.treatment_names}
pd.Series(
    {**everyone, "best choice per customer": data.policy_value(data.optimal_treatment())},
    name="true gain per customer ($)",
)
```




    everyone gets discount         -1.89
    everyone gets free_shipping    -1.20
    everyone gets loyalty_points    0.87
    best choice per customer        2.93
    Name: true gain per customer ($), dtype: float64



## 2. Fit a model

Hold out half of the customers for evaluation. `subset` keeps the ground truth lined up with the
rows it describes.


```python
def fit_model(dataset: UpliftDataset) -> tuple[UpliftDataset, UpliftRegressorPipeline]:
    """Fit a T-learner on a random half of the customers; return the other half and the model."""
    rows = np.random.default_rng(SEED).permutation(len(dataset.y))
    half = len(rows) // 2
    train, test = dataset.subset(rows[:half]), dataset.subset(rows[half:])
    model = UpliftRegressorPipeline(
        dataset.control_name,
        *dataset.treatment_names,
        model_type="T",
        n_estimators=200,
        learning_rate=0.05,
        deterministic=True,
        force_row_wise=True,
    )
    model.fit(train.X, train.t, train.y)
    return test, model


test, model = fit_model(data)
tau = model.predict(test.X).to_numpy()
tau[:5]
```




    array([[ -6.8761578 ,  -3.6808565 ,   9.390087  ],
           [-22.79263   , -25.893015  ,  -1.5310621 ],
           [ -1.1804601 ,   2.2742057 ,  -0.36492392],
           [ -5.207739  ,  -9.6441145 ,   8.206248  ],
           [-13.407696  , -26.88744   , -15.772385  ]], dtype=float32)



`tau` has one column per offer: the predicted gain in net revenue from that offer for each
held-out customer.

The model's policy is decided before looking at any test outcome: send the offer with the highest
predicted uplift if that uplift is positive, otherwise send nothing. That is what
`model.policy` does.


```python
policy = model.policy(test.X)["policy"]
policy.value_counts(normalize=True).mul(100).round(1).rename("model's policy (% of customers)")
```




    policy
    loyalty_points    33.3
    control           32.2
    discount          20.5
    free_shipping     13.9
    Name: model's policy (% of customers), dtype: float64



## 3. Evaluate it as you would a real experiment

This section uses only what a real test would give you: the assigned arm `test.t`, the outcome
`test.y`, and the predictions `tau`.


```python
evaluator = UpliftExploreEvaluator(test.control_name, *test.treatment_names, n_bins=10)
```

### Predicted uplift

Customers sorted by their best predicted uplift. Where the curve crosses zero, sending an offer
stops paying.


```python
evaluator.plot_predicted_uplift(tau)
print(f"Best predicted uplift is positive for {(tau.max(axis=1) > 0).mean():.0%} of customers")
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_22_0.png)
    


    Best predicted uplift is positive for 68% of customers


### Which offer the model recommends

The share of customers in each bin whose best predicted offer is each treatment. A mix that changes
across bins is what makes multi-treatment targeting worthwhile; if one offer won everywhere, the
only decision left would be who to contact.


```python
evaluator.plot_binned_treatment_mix(tau)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_24_0.png)
    


### Actual uplift by bin

Within each bin of predicted uplift, compare customers who got their recommended offer with
control customers. Assignment was random, so this is an unbiased estimate of each bin's uplift.
It should fall from the first bin to the last, and turn negative where offers stop paying.


```python
_ = evaluator.plot_binned_actual_uplift(test.t, test.y, tau, show_ci=False)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_26_0.png)
    


The same bars with 95% intervals: green bars are clearly above zero, red bars clearly below, orange bars could be either:


```python
_ = evaluator.plot_binned_actual_uplift(test.t, test.y, tau, show_ci=True)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_28_0.png)
    


### Cumulative gain

The estimated total gain from treating the top bins first and leaving the rest alone. It should
rise steeply, then flatten and fall once the remaining customers lose money.


```python
evaluator.plot_cumulative_gain_curve(test.t, test.y, tau, show_ci=False)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_30_0.png)
    


The same curve with a 95% band. The summary box compares the curve's peak with treating no
one and with giving everyone each single offer:


```python
evaluator.plot_cumulative_gain_curve(test.t, test.y, tau)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_32_0.png)
    


The bin-by-bin numbers behind these plots:


```python
binned, binned_se = evaluator.compute_binned_actual_uplift(test.t, test.y, tau, return_se=True)
gain = evaluator.compute_cumulative_gain_table(test.t, test.y, tau)
mix = evaluator.compute_binned_treatment_mix(tau)
bin_table = pd.DataFrame(
    {
        "actual uplift ($)": binned["combined_uplift"],
        "CI excludes zero": (
            binned["combined_uplift"].abs() > Z_95 * binned_se["se_combined"]
        ),
        "cumulative gain ($)": gain["cum_incremental_uplift"],
        **{f"{name} share": mix[name] for name in test.treatment_names},
    }
).set_axis(binned["bin"], axis=0)
bin_table
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>actual uplift ($)</th>
      <th>CI excludes zero</th>
      <th>cumulative gain ($)</th>
      <th>discount share</th>
      <th>free_shipping share</th>
      <th>loyalty_points share</th>
    </tr>
    <tr>
      <th>bin</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>9.53</td>
      <td>True</td>
      <td>0.95</td>
      <td>0.28</td>
      <td>0.07</td>
      <td>0.65</td>
    </tr>
    <tr>
      <th>2</th>
      <td>6.09</td>
      <td>True</td>
      <td>1.56</td>
      <td>0.25</td>
      <td>0.07</td>
      <td>0.68</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4.37</td>
      <td>True</td>
      <td>2.0</td>
      <td>0.26</td>
      <td>0.12</td>
      <td>0.62</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2.59</td>
      <td>True</td>
      <td>2.26</td>
      <td>0.30</td>
      <td>0.20</td>
      <td>0.50</td>
    </tr>
    <tr>
      <th>5</th>
      <td>2.12</td>
      <td>True</td>
      <td>2.47</td>
      <td>0.34</td>
      <td>0.30</td>
      <td>0.36</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.18</td>
      <td>False</td>
      <td>2.49</td>
      <td>0.36</td>
      <td>0.33</td>
      <td>0.31</td>
    </tr>
    <tr>
      <th>7</th>
      <td>-0.36</td>
      <td>False</td>
      <td>2.45</td>
      <td>0.32</td>
      <td>0.39</td>
      <td>0.29</td>
    </tr>
    <tr>
      <th>8</th>
      <td>-1.02</td>
      <td>False</td>
      <td>2.35</td>
      <td>0.25</td>
      <td>0.44</td>
      <td>0.31</td>
    </tr>
    <tr>
      <th>9</th>
      <td>-0.77</td>
      <td>False</td>
      <td>2.27</td>
      <td>0.25</td>
      <td>0.45</td>
      <td>0.30</td>
    </tr>
    <tr>
      <th>10</th>
      <td>-0.87</td>
      <td>False</td>
      <td>2.19</td>
      <td>0.26</td>
      <td>0.44</td>
      <td>0.30</td>
    </tr>
  </tbody>
</table>
</div>



### Business value, with intervals

The peak of the gain curve is chosen on the same data it is measured on, so it is optimistic: it
picks the luckiest point of a noisy curve. To report what the model's policy is worth, estimate
the pre-specified policy instead: `threshold=0` leaves customers with no positive predicted uplift
untreated, exactly as `model.policy` does.


```python
value, coverage, low, high = evaluator.metric_max_business_value(
    test.t, test.y, tau, return_ci=True
)
policy_value, policy_low, policy_high = evaluator.metric_ate_optimal_policy(
    test.t, test.y, tau, return_ci=True, threshold=0.0
)
top_value, top_low, top_high = evaluator.metric_avg_value_at_coverage(
    test.t, test.y, tau, top_fraction=0.3, return_ci=True
)
print(
    f"Peak of the gain curve (optimistic): ${value:.2f} per customer at {coverage:.0%} "
    f"coverage (95% CI ${low:.2f} to ${high:.2f})"
)
print(
    f"Model's policy: ${policy_value:.2f} per customer "
    f"(95% CI ${policy_low:.2f} to ${policy_high:.2f})"
)
print(
    f"Average uplift in the top 30%: ${top_value:.2f} per customer treated "
    f"(95% CI ${top_low:.2f} to ${top_high:.2f})"
)
```

    Peak of the gain curve (optimistic): $2.49 per customer at 60% coverage (95% CI $2.12 to $2.85)
    Model's policy: $2.49 per customer (95% CI $2.11 to $2.88)
    Average uplift in the top 30%: $6.66 per customer treated (95% CI $5.63 to $7.69)


### Could it be luck?

Shuffle the arm labels while keeping the predictions fixed, and see how often chance does as
well.


```python
observed_value, permuted = evaluator.permutation_test(test.t, test.y, tau, n_permutations=200)
permuted = np.array(permuted)
print(
    f"Observed ${observed_value:.2f}; shuffles average ${permuted.mean():.2f}, "
    f"highest ${permuted.max():.2f}; {np.sum(permuted >= observed_value)} of 200 reach it"
)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_38_0.png)
    


    Observed $2.49; shuffles average $0.10, highest $0.75; 0 of 200 reach it


### Does it beat a simple rule?

Beating chance is not enough. The model also has to beat sending everyone the single best offer,
which the experiment estimates directly as a difference in means.


```python
def estimated_single_offers(test: UpliftDataset) -> pd.Series:
    """Estimated gain per customer of sending everyone each offer, as differences in means."""
    means = test.y.groupby(test.t).mean()
    return means.drop(test.control_name) - means[test.control_name]


single = estimated_single_offers(test)
print(single.rename("everyone gets this offer ($)").to_string())
print(f"\nModel's policy: ${policy_value:.2f} per customer")
```

    treatment
    discount         -1.58
    free_shipping    -1.13
    loyalty_points    0.85
    
    Model's policy: $2.49 per customer


## 4. Grade the evaluation against the truth

Now use what a real experiment hides. For each policy, compare the value estimated from the test
with its true value from `policy_value`. Besides the model's policy, the table shows sending every
customer their top predicted offer, even when it is predicted to lose money, the best single offer
for everyone, and the best possible choice per customer.


```python
def grade(test: UpliftDataset, model: UpliftRegressorPipeline) -> pd.DataFrame:
    """Estimated and true gain per customer of the model's policy and three benchmarks."""
    tau = model.predict(test.X).to_numpy()
    evaluator = UpliftExploreEvaluator(test.control_name, *test.treatment_names, n_bins=10)
    single = estimated_single_offers(test)
    best_offer = single.idxmax()
    return pd.DataFrame(
        {
            "estimated": [
                evaluator.metric_ate_optimal_policy(test.t, test.y, tau, threshold=0.0),
                evaluator.metric_ate_optimal_policy(test.t, test.y, tau),
                single[best_offer],
                np.nan,
            ],
            "true": [
                test.policy_value(model.policy(test.X)["policy"]),
                test.policy_value(evaluator.get_recommended_treatment(tau)),
                test.ate[best_offer],
                test.policy_value(test.optimal_treatment()),
            ],
        },
        index=[
            "model's policy",
            "everyone gets their top offer",
            f"everyone gets {best_offer}",
            "best possible",
        ],
    )


grades = {"main": grade(test, model)}
grades["main"]
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>estimated</th>
      <th>true</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>model's policy</th>
      <td>2.49</td>
      <td>2.18</td>
    </tr>
    <tr>
      <th>everyone gets their top offer</th>
      <td>2.18</td>
      <td>1.85</td>
    </tr>
    <tr>
      <th>everyone gets loyalty_points</th>
      <td>0.85</td>
      <td>0.86</td>
    </tr>
    <tr>
      <th>best possible</th>
      <td>NaN</td>
      <td>2.93</td>
    </tr>
  </tbody>
</table>
</div>



Compare each estimate with its true value, and the model's policy with the benchmarks.
Leaving the customers with no positive predicted uplift alone is worth more than contacting
everyone.

The same comparison on three more seeds, so the result is not one lucky draw:


```python
def true_values(seed: int) -> pd.Series:
    """Return the true gain per customer of the model's policy and benchmarks for one seed."""
    dataset = make_uplift_data(N_CUSTOMERS, outcome="continuous", random_state=seed)
    held_out, fitted = fit_model(dataset)
    return grade(held_out, fitted)["true"].set_axis(
        ["model's policy", "everyone gets their top offer", "best single offer", "best possible"]
    )


seeds = pd.DataFrame({seed: true_values(seed) for seed in (1, 2, 3)})
seeds
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>1</th>
      <th>2</th>
      <th>3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>model's policy</th>
      <td>2.08</td>
      <td>2.09</td>
      <td>2.15</td>
    </tr>
    <tr>
      <th>everyone gets their top offer</th>
      <td>1.81</td>
      <td>1.76</td>
      <td>1.85</td>
    </tr>
    <tr>
      <th>best single offer</th>
      <td>0.85</td>
      <td>0.86</td>
      <td>0.88</td>
    </tr>
    <tr>
      <th>best possible</th>
      <td>2.90</td>
      <td>2.92</td>
      <td>2.94</td>
    </tr>
  </tbody>
</table>
</div>



## 5. Two control worlds

The same checks should give different answers when the world is different.

- **Every customer reacts the same way.** On conversion with `heterogeneity=0`, each offer lifts
  everyone's chance of buying by the same amount, so no policy beats sending everyone the best
  offer. (On revenue, costs make the uplift vary with basket size even then, so this world uses
  conversion: values are in conversion points, not dollars.)
- **The data was not randomized.** With `confounding=1` customers who would buy anyway were more
  likely to get an offer, as after a campaign targeted with a response model.


```python
flat = make_uplift_data(N_CUSTOMERS, outcome="binary", heterogeneity=0, random_state=SEED)
confounded = make_uplift_data(
    N_CUSTOMERS, outcome="continuous", confounding=1.0, random_state=SEED
)
flat_test, flat_model = fit_model(flat)
confounded_test, confounded_model = fit_model(confounded)

grades["same reaction (conversion)"] = grade(flat_test, flat_model)
grades["not randomized"] = grade(confounded_test, confounded_model)
for world in ["same reaction (conversion)", "not randomized"]:
    print(f"{world}\n{grades[world].round(3).to_string()}\n")
```

    same reaction (conversion)
                                   estimated  true
    model's policy                      0.04  0.04
    everyone gets their top offer       0.04  0.04
    everyone gets loyalty_points        0.05  0.05
    best possible                        NaN  0.05
    
    not randomized
                                   estimated  true
    model's policy                      4.57  2.08
    everyone gets their top offer       5.90  1.81
    everyone gets loyalty_points        6.38  0.86
    best possible                        NaN  2.93
    


When every customer reacts the same way, the same offer, loyalty points, is recommended most
in every bin, a first sign that there is little to target:


```python
flat_tau = flat_model.predict(flat_test.X).to_numpy()
flat_evaluator = UpliftExploreEvaluator(flat.control_name, *flat.treatment_names, n_bins=10)
flat_evaluator.plot_binned_treatment_mix(flat_tau)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_48_0.png)
    


The permutation test still passes in that world, because shuffling the labels also wipes out
the offers' average effect. It shows the model beats chance, not that targeting pays:


```python
flat_observed, flat_permuted = flat_evaluator.permutation_test(
    flat_test.t, flat_test.y, flat_tau, n_permutations=200
)
flat_permuted = np.array(flat_permuted)
print(
    f"Observed {flat_observed:.4f}; highest shuffle {flat_permuted.max():.4f}; "
    f"{np.sum(flat_permuted >= flat_observed)} of 200 reach it"
)
```


    
![png](synthetic_walkthrough_files/synthetic_walkthrough_50_0.png)
    


    Observed 0.0412; highest shuffle 0.0087; 0 of 200 reach it


Without randomization, the estimates are far from the truth even though they are computed
exactly as before: every evaluation in this notebook assumes the arms were assigned at random.
The model itself is not the problem. Its true value is about the same as in the randomized world,
because the targeting depended only on features the model sees. It is the evaluation that breaks.

## Takeaways

1. **Evaluate on randomized data.** On targeted data the same checks produce confident, wrong
   numbers.
2. **Don't contact everyone.** Offers cost money; the policy worth having leaves the customers
   it cannot help alone.
3. **Read the treatment mix and the bins.** If one offer wins everywhere there is little to
   target; bins that lose money show where to stop.
4. **Report a pre-specified policy, with an interval.** The peak of the gain curve is
   optimistic.
5. **Beat the simple rule, not only chance.** A permutation test passes whenever the offers work
   on average; the real bar is sending everyone the best offer.

## Checks

Each claim above, checked against the numbers. If a change to the library or the data breaks one,
this cell fails.


```python
LEFT_ALONE = 0.3  # share of customers best given no offer
OWN_GROUP = 0.05  # share of customers for whom an offer is the best choice
SAME_VALUE = 0.1  # relative difference

main = grades["main"]
same_reaction = grades["same reaction (conversion)"]
not_randomized = grades["not randomized"]
model_row, everyone_row, single_row, best_row = range(4)

# Many customers are best left alone, each offer is the best choice for a group of its own,
# and the discount and free shipping lose money when sent to everyone.
assert share[data.control_name] > LEFT_ALONE
assert (share[list(data.treatment_names)] > OWN_GROUP).all()
assert set(data.ate[data.ate < 0].index) == {"discount", "free_shipping"}
assert data.policy_value(data.optimal_treatment()) > data.ate.max()

# The model's policy beats contacting everyone and the best single offer, falls short of the
# best possible, and its true value lies inside the estimated interval; on every seed too.
for values in [main["true"].to_numpy(), *seeds.T.to_numpy()]:
    assert values[best_row] > values[model_row] > max(values[everyone_row], values[single_row])
assert main.iloc[model_row]["estimated"] > main.iloc[single_row]["estimated"]
assert policy_low <= main.iloc[model_row]["true"] <= policy_high
assert (policy != data.control_name).mean() < 1

# The gain curve peaks before everyone is treated, and the permutation test passes.
assert coverage < 1
assert np.sum(permuted >= observed_value) == 0

# Same reaction: the model's policy is worth less than one offer for everyone, one offer is
# recommended most in every bin, and yet the permutation test still passes.
assert same_reaction.iloc[model_row]["true"] < same_reaction.iloc[single_row]["true"]
flat_mix = flat_evaluator.compute_binned_treatment_mix(flat_tau)[list(flat.treatment_names)]
assert (flat_mix.idxmax(axis=1) == "loyalty_points").all()
assert np.sum(flat_permuted >= flat_observed) == 0

# Not randomized: the estimate is far from the truth, while the model is as good as before.
assert not_randomized.iloc[model_row]["estimated"] > 1.5 * not_randomized.iloc[model_row]["true"]
assert abs(not_randomized.iloc[model_row]["true"] / main.iloc[model_row]["true"] - 1) < SAME_VALUE
print("All checks passed.")
```

    All checks passed.

