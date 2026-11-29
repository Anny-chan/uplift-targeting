# Exercises: write the two core functions yourself

The fastest way to really understand this project is to write its two most important pieces from
scratch, then check your work against tests. Each one takes about an hour.

1. **`my_qini.py`**: the gain curve and the Qini score (how a ranking is judged).
2. **`my_t_learner.py`**: the two-model method (how a person's uplift is estimated).

## How to do it

1. Read [docs/HOW_IT_WORKS.md](../docs/HOW_IT_WORKS.md) first.
2. Open one of the two files and read the instructions at the top. Write the function.
3. Run the tests:

   ```bash
   pytest exercises -q
   ```

   A test that says "You have not written this function yet" is waiting for you. A test that fails with
   numbers means your function runs but gives a different answer from the project's.
4. **Do not open `src/uplift/metrics.py` or `src/uplift/learners.py` until your tests pass.** They
   hold the project's own version. When yours passes, read theirs and note the differences (theirs
   is built for 14 million users, so it counts slice by slice instead of re-sorting).

The normal test run (`pytest`) skips this folder, so unfinished exercises never break the build.

## Hints (only when you are stuck)

<details>
<summary>Exercise 1, hint 1: the order</summary>

Sort the users from the biggest score to the smallest. `np.argsort(-score)` gives the positions.
Then reorder `treated` and `outcome` the same way. After that, "the top k%" is just the first
`cuts[k]` entries.
</details>

<details>
<summary>Exercise 1, hint 2: one point of the curve</summary>

For one value of k: take the first `cuts[k]` users. Among them, the outcome rate of the treated
users is `outcome[treated == 1].mean()`; the same for control. The extra outcomes are the difference
times `cuts[k]`. Write that as a loop over k first. Make it fast later, if you want to.
</details>

<details>
<summary>Exercise 1, hint 3: the area</summary>

The straight line is `x * gain[100]` for `x = np.linspace(0, 1, 101)`. The area between the curve
and the line is `np.trapezoid(gain - line, x)` (older NumPy: `np.trapz`). Divide by `gain[100]`.
</details>

<details>
<summary>Exercise 2, hint 1: two models, two groups</summary>

Model A learns from the rows where `treated_train == 1`. Model B learns from the rows where it is 0.
Both predict the chance that the outcome is 1, for *every* row of `x_new`. Use `predict_proba` and
take the second column.
</details>

## When you are done: say it out loud

Interviewers ask for exactly this. Practise answering these in your own words, without looking:

- Why is "show the ad to the people most likely to buy" a bad plan?
- Why can we say the ad *caused* the difference between the two groups?
- Why are the models tested on users they never saw?
- What does the Qini score measure, and why is it divided by the total effect?
- What does it mean that the shuffled-flag check must come out near zero?
- Why is the `exposure` column never used?
