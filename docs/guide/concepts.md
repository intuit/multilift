# Concepts

## Uplift

A response model predicts the outcome: how likely a customer is to buy. An uplift model
predicts the *change* in the outcome caused by an action: how much more likely the customer is
to buy if they get an offer than if they do not.

For a treatment $k$ and a customer with features $x$, the uplift is

$$
\tau_k(x) = E[Y \mid X = x, T = k] - E[Y \mid X = x, T = \text{control}]
$$

Targeting on uplift instead of on response matters because the customers most likely to buy
are often the ones who would buy anyway. An offer sent to them costs money and changes
nothing.

## Several treatments at once

Most uplift libraries handle one treatment against control. `multilift` takes any number of
treatments, fitted together from one test, and predicts a $\tau_k(x)$ for each of them. A
**policy** then picks, for each customer, the treatment with the highest predicted uplift, or
no treatment when none is predicted to help (see {doc}`policies`).

With binary outcomes uplift is a change in probability: `0.03` means three percentage points
more likely to convert. With continuous outcomes it is in the outcome's own units, such as
dollars of revenue.

## Where the data comes from

Uplift cannot be observed for any one customer: each customer gets one arm, so you never see
what they would have done under another. The model learns it by comparing similar customers who
got different arms. That comparison is fair only when the arm did not depend on anything that
also drives the outcome, which is why uplift models are trained on **randomized tests**.

Each row of the training data is one individual, with

- `X`: their features, measured before the test;
- `t`: the arm they were assigned, by name, such as `"control"` or `"discount"`;
- `y`: the outcome measured afterwards.

Data from a past campaign that was targeted, for instance at customers already likely to buy,
breaks this assumption. `make_uplift_data(confounding=...)` simulates that case if you want to
see its effect.

## Meta-learners

A meta-learner builds an uplift model out of ordinary prediction models. `multilift` uses
LightGBM for these by default and provides two meta-learners, chosen with `model_type`.

### S-learner (`model_type="S"`, the default)

For each treatment, one model is fitted on the rows that got that treatment or control, with a
0/1 treatment indicator added as a feature. The uplift is the model's prediction with the
indicator set to 1 minus its prediction with the indicator set to 0.

Each model sees both arms, so it shares what it learns about the baseline outcome between them.
That makes it data-efficient, but a tree model can also give the indicator little weight, which
shrinks predicted uplift towards zero when the effects are small next to the baseline.

### T-learner (`model_type="T"`)

One model is fitted on the control rows and one on each treatment's rows. The uplift for
treatment $k$ is the treatment-$k$ model's prediction minus the control model's prediction.

The models are independent, so each can fit its arm freely and can have its own
hyperparameters (see {doc}`learners`). Each sees only its own arm, though, so it needs enough
data per arm, and the difference of two separately fitted models can be noisy.

### Which to pick

There is no universal winner. Start with the default S-learner, try the T-learner, and compare
them on held-out data with the tools in {doc}`evaluation`; {doc}`tuning` can tune either.

## Pipelines and learners

You will usually work with a pipeline: {class}`~multilift.uplift.UpliftRegressorPipeline` for
continuous outcomes and {class}`~multilift.uplift.UpliftClassifierPipeline` for binary ones.
A pipeline wraps a meta-learner with preprocessing, policy, evaluation, SHAP and save/load.

The meta-learners themselves are in {mod}`multilift.uplift.meta`. Use them directly when you
want your own preprocessing; they take numeric arrays and any scikit-learn-style estimator.
Pipelines also accept scikit-learn estimators in place of LightGBM (see {doc}`learners`).

```python
from sklearn.linear_model import LinearRegression

from multilift.datasets import make_uplift_data
from multilift.uplift.meta import TLearnerRegressor

data = make_uplift_data(5_000, outcome="continuous", random_state=0)
numeric = data.X.select_dtypes("number")

learner = TLearnerRegressor(control_name="control", learner=LinearRegression())
learner.fit(numeric, data.t, data.y)
uplift = learner.predict(numeric)  # one column per treatment, in sorted name order
learner.t_groups
```
