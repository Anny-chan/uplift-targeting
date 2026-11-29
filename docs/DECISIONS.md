# Decisions

Every choice that could change a result, with the reason, in the order I made them. Section 2 is the
important one: it was written **before the first run on the real data**, and anything that changes
after that point must be added to the table at the end of the section.

Dates are when the decision was written down.

---

## 1. The question and the data (29 Nov 2026)

**Question.** Can a model find the people an ad actually changes, better than the common shortcut of
"show it to whoever is most likely to buy"?

**Data.** The Criteo Uplift Modeling Dataset, **version 2.1**: 13,979,592 users from several
randomized incrementality tests (a random part of the audience was kept from being targeted). Each
user has 12 anonymized features (`f0` to `f11`), a `treatment` flag (1 = could be shown the ad,
about 85% of users), and the outcomes `visit`, `conversion` and `exposure`.

**Why this data.** It is large, it is real, and the ad was handed out at random. That is what makes
"the ad caused this" a fair statement rather than a guess. Most public "marketing" datasets are not
randomized, so no method can be fairly tested on them.

**Why version 2.1 and not the first version.** Criteo's page has an erratum: the first release was
biased, because the strength of the ad's effect differed between advertisers. Version 2 is the
corrected one. The row count of the file (13,979,592) is checked on every run, so a different file
cannot be used by accident.

**Where the file comes from.** The download address on Criteo's page (`go.criteo.net`) no longer
resolves, so the code fetches the same file from Criteo's own copy on Hugging Face
(`huggingface.co/datasets/criteo/criteo-uplift`: same file name, about 297 MB compressed, 13,979,592
rows, same columns, same licence) and keeps the old address as a fallback. Every run checks the row
count and the columns, and the health checks compare the share of treated users and the average visit
and purchase rates with what Criteo's page states, so a different file would be noticed.

## 2. Pre-registration: what was fixed before the first real run (29 Nov 2026)

Everything below is also in [config.toml](../config.toml), and a test checks that the file and the
defaults in the code agree. The point of writing it down first is that a result I like cannot
quietly change the settings that produced it.

**Main outcome:** `visit`. **Secondary outcome:** `conversion` (a purchase). Purchases are about 16
times rarer, so they are noisier; both are reported, and the page shows both.

**Methods (four):** the shortcut (`response`), the one-model method (`s_learner`), the two-model
method (`t_learner`) and the cross-model method (`x_learner`).

**Building block, the same for all four, no tuning:** scikit-learn `HistGradientBoosting`,
`max_iter` 200, `learning_rate` 0.1, `max_leaf_nodes` 31, `min_samples_leaf` 500,
`l2_regularization` 1.0, early stopping after 10 rounds without improvement.

**Split:** users are cut at random into 60% train, 20% valid, 20% test. The cut keeps the same mix of
treated, control, visitors and buyers in every part, including the rare buyers.

**Seeds:** 2026, 2027, 2028. The first seed gives the main result and the extras (95% ranges,
shuffled-flag check). The other two repeat the experiment on a different cut to show how much the
answer moves.

**How the winner is chosen:** the method with the best Qini score on the **valid** users. The test
users are scored afterwards and are never used to choose anything.

**What is reported:** gain curve at 1% steps; Qini score; extra outcomes per 1,000 users shown the ad
at the top 5%, 10%, 20%, 30% and 50%; the share of all the ad's effect found in the top k%; the ad's
measured effect in each tenth of the ranking; the overall average effect of the ad; 95% ranges from
500 bootstrap redraws; and the shuffled-flag check with 20 shuffles.

**What I expect, written down now so it can be wrong:**

- *H1.* On the test users, the winning uplift method has a higher Qini score than the shortcut on
  `visit`, and the paired 95% range of the difference is above 0.
- *H2.* The shortcut ranks the "sure things" first, so its curve is close to the straight random
  line. I do not know how close, and I will not tune anything to make it so.
- *H3.* The purchase results are too noisy to separate the three uplift methods from each other.
- *H4* (added the same day, before the full run, see section 14). A re-check that weights users to
  even out small gaps between the ad group and the control group does not change the order of the
  methods.

If these do not hold, the results are published anyway, with this section unchanged.

**Pipeline checks.** The first runs on the real data use a random sample of 1,000,000 users and
exist only to check that the pipeline works (download, read, run, write, publish). Their numbers are
not reported anywhere. If a check reveals a bug, I fix the bug and list it below. I do not change a
setting because of what a sample run shows.

**Changes after the first real run.** Only fixes to the plumbing are listed here. No setting has
been changed.

| Date | What changed | Why | Did it change a result? |
|---|---|---|---|
| 29 Nov 2026 | The download fetches Criteo's copy of the file on Hugging Face first and keeps the address from Criteo's page as a fallback | The address on Criteo's page no longer resolves. The first 1-million-user pipeline check stopped there, before any model had run | No. No setting changed and no number had been produced |
| 29 Nov 2026 | **Added a weighted re-check of the test scores** (section 14), with its rule and H4, written before the full run. The unweighted scores stay the result | The real data's two groups are almost, not perfectly, alike (largest gap 0.04 on f3), and the scoring compares them directly | No. It only adds a second set of numbers next to the unweighted ones |
| 29 Nov 2026 | Three descriptive lines added to the data checks: the three biggest feature gaps (not only one), the share who could get the ad across the values of the most unequal feature, and how well the 12 features together can guess who got the ad | The balance check gave a warning on the real data (largest gap 0.04, on f3; the "not random" line is 0.1). Anyone reading the page should be able to see how big that gap is | No. No threshold was added and nothing changes which methods run or how they are scored |
| 29 Nov 2026 | The run workflow's Pages check now stops with a short, clear message when GitHub Pages is not switched on, instead of a raw error | The first attempt at the full run stopped there (Pages was not switched on yet), before any model had run | No. No number had been produced |

## 3. "Could see the ad", not "saw the ad" (29 Nov 2026)

The data has two ad-related columns. `treatment` says whether the user was randomly assigned to the
group that could be shown the ad. `exposure` says whether the user was actually shown it.

I compare **treatment against control** (an "intent to treat" analysis). `exposure` is decided
*after* assignment, and by who happened to be reachable and persuadable, so comparing exposed with
not-exposed users would no longer be a fair, randomized comparison. It also makes any model that
uses it look far better than it is. `exposure` is therefore never used as a feature or as the ad
flag, and a test (`pytest -m leakage`) checks that every number stays the same when it is replaced
by random noise.

The cost is honesty about what the numbers mean: they describe the effect of *being allowed to be
shown the ad*, which is weaker than the effect of seeing it.

## 4. Features: only `f0` to `f11` (29 Nov 2026)

The model inputs are the 12 feature columns and nothing else. No feature engineering: the features
are anonymized and randomly projected by Criteo, so any "clever" transformation would be a guess,
and the comparison between methods is cleaner when they all see the same plain inputs.

## 5. Four methods, one building block, no tuning (29 Nov 2026)

The three uplift methods are the standard "meta-learners". They are easy to explain and a fair
comparison between them only needs one shared building block. Gradient-boosted trees handle a
mix of scales and interactions without tuning, and `HistGradientBoosting` is fast enough for 8
million training rows.

I did not tune hyperparameters. Tuning on the validation users would be allowed, but it multiplies
the number of runs, and tuning separately per method makes "which method is better" depend on how
much effort each one got.

**Not done, on purpose:** causal forests and neural uplift models (a good next step, not needed to
answer the question), and class-weighting tricks for rare purchases (one more setting to defend).

## 6. The two outcomes use the same split (29 Nov 2026)

The split is stratified on the ad flag and *both* outcomes together, so the same users are in train,
valid and test for visits and for purchases. That way the two outcomes can be compared on the same
users.

## 7. The scoring: gain curve and Qini score (29 Nov 2026)

For each ranking, the code walks down the list in 1% steps. After the top x% of users, it compares
the outcome rate of the users who could see the ad with that of the users who could not, and
multiplies the difference by the number of users. That is the gain curve (see
[HOW_IT_WORKS.md](HOW_IT_WORKS.md)). The Qini score is the area between the curve and the straight
line, divided by the ad's total effect.

Ties in the scores are broken at random, with a fixed seed, so the file order cannot help or hurt a
method.

**Why divide by the total.** It puts every outcome and every sample on one scale. The cost: when the
ad's total effect is near zero (a small sample, a rare outcome) the ratio is unstable. The 95%
ranges and the shuffled-flag check make that visible instead of hiding it.

## 8. Uncertainty: a paired Poisson bootstrap (29 Nov 2026)

95% ranges come from 500 redraws of the test users, where every user is counted 0, 1, 2, ... times at
random (a Poisson(1) weight). This is the fast version of the usual bootstrap and needs no copies of
the data, which matters with 2.8 million test users. All four methods are scored on the **same**
redraws, so differences between methods have their own, correctly narrower, ranges.

A test checks that the bootstrap range of the ad's total effect matches the textbook formula for the
difference of two proportions.

**What this does not cover:** randomness inside the model training, and which users landed in train,
valid or test. The three seeds show the second one.

## 9. The shuffled-flag check (29 Nov 2026)

The ad flag is shuffled among the test users 20 times. After shuffling, the ad did nothing to anyone,
so any honest score must be about 0, even for a perfect ranking. The shuffled Qini score is divided
by the *real* total effect so the two are in the same units.

## 10. The randomization check grows with the sample (29 Nov 2026, before any real run)

Before any model is trained, treated and control users are compared on each feature, as the
difference of the group averages in units of the feature's spread. The lines are: below 0.02 is
alike, 0.1 or more is not random.

While testing on made-up data, 80,000 users of a perfectly random experiment gave a difference of
0.025 on one feature, which is just luck at that size. So the lines now move out when the sample is
small: "alike" is below the larger of 0.02 and four times the noise expected from chance, and "not
random" is above the larger of 0.1 and six times that noise. With the real 14 million users the
lines stay at 0.02 and 0.1, so this changes nothing for the real result.

## 11. What is published, and the licence (29 Nov 2026)

The data is CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike). So:

- The repository holds **no copy of the data**. The code downloads it from Criteo. `data/` is in
  `.gitignore`.
- What is published are numbers computed from it (the `reports/` folder and the page). This is a
  non-commercial portfolio and learning project.
- The required citation is in the README and in the footer of the page.

## 12. The page makes no outside requests (29 Nov 2026)

The page is one HTML file with the numbers inside it. No fonts, scripts, analytics or images are
loaded from anywhere else, and it works when opened straight from disk. A test checks that. That
also means nobody who opens it is tracked.

A page built from made-up users (`python -m uplift demo`) or from a sample run carries a banner that
says so, so it cannot be mistaken for the real result.

## 13. Why the real run happens in GitHub Actions (29 Nov 2026)

The file is about 300 MB and the full run is heavy. In a GitHub workflow anyone can repeat it with
one button, and the numbers in `reports/` come from a visible log, not from a laptop. Everything
else (all the tests, the demo, the page) was built and checked on made-up data first, where the true
answer is known.

## 14. The two groups are almost, not perfectly, alike: a weighted re-check (29 Nov 2026, before the full run)

**What the first real check showed.** The 1-million-user pipeline check (a random sample of the real
file, run to test the plumbing) gave a *warning* on the randomization check, not a failure. Three
features differed a little between the group that could see the ad and the control group: f3 by
0.042, f6 by 0.035 and f5 by 0.026 (units of the feature's spread; the "alike" line is 0.02 and the
"not random" line is 0.1). The share of users in the ad group was 0.865 in one part of f3's range and
0.848 in the other, against 0.85 overall. A model that tries to guess, from all 12 features, who was
in the ad group scored 0.505 (0.5 is a coin flip). So the split is almost, but not perfectly,
random with respect to the features. The most likely reason is that the file pools several tests
whose shares of control users differ a little, but the file does not say, so this is a guess.

**Why it matters.** The scoring compares the ad group with the control group inside each slice of
the ranking. If the two groups are mixed a little differently, part of what looks like the ad's
effect is a difference in who is in each group. Made-up experiments with a strong version of this
show the plain comparison can be far off (it nearly doubled the effect), so a small version deserves a
check even if it is probably harmless.

**What is not changed.** The unweighted scores, chosen and fixed in section 2, stay the result. The
winner is still chosen on the validation users. Nothing about the methods, the split, the seeds or the
settings changes.

**What is added: a weighted re-check, on the test users of the main seed only.**

1. A model (`HistGradientBoosting`, 60 trees, learning rate 0.1, not tuned) learns from the *train*
   users alone to guess each user's chance of being in the ad group from the 12 features. It never
   sees an outcome.
2. Each test user gets a weight. A user in the ad group gets `share / chance`; a user in the control
   group gets `(1 - share) / (1 - chance)`, where `share` is the overall ad-group share (about 0.85).
   The guess is kept between 0.01 and 0.99 so no weight can explode. If the split were perfect, every
   weight would be about 1 and nothing would change.
3. The same rankings are scored again with the weights, with the same 500 bootstrap redraws (the
   weights are part of each redraw).

**The rule, fixed now.** The conclusions *hold* if (a) the methods come out in the same order of
Qini score on the test users, and (b) the winner's Qini lead over the shortcut stays inside the 95%
range it has without weights. If either fails, the page says the conclusions do not fully hold, and
the unweighted numbers are still shown as the result.

- *H4.* The weighted re-check will hold. The guesser's score of 0.505 says the groups are close to
  alike. I will not change any setting to make this come out.

**What this cannot do.** Weights correct only for differences the 12 features show. A difference in
something the features do not capture would stay. The features are anonymized, so there is no way
to look further.

**A fix to the check's wording** (same day). When a feature has a few very common values, the
"share who could get the ad" line has fewer than ten groups; its wording now says how many groups
there are instead of "tenths".

## 15. The first full run: what I expected and what happened (29 Nov 2026)

**The run.** On GitHub's free runner, from 15:17 to 15:47 UTC on 29 Nov 2026. The code's own timer
says 1,806 seconds, about half fitting the models and half measuring them. It read 13,979,592 users,
the number Criteo publishes, from a file whose fingerprint (sha256) starts with `2716e1bf0fd1`. The
settings were the ones fixed in section 2 (`96eeba1cde32`), and the test group had 2,795,918 users.
Nothing was changed after any result was seen. Every fix listed in the table in section 2 was made
before this run.

**What I wrote down in section 2, and what happened.**

| | What I wrote | What happened | Verdict |
|---|---|---|---|
| H1 | On visits the winning uplift method beats the shortcut, and the paired 95% range of the difference is above 0 | One model won on the validation users in all three seeds. Its Qini score minus the shortcut's: +0.022 (+0.012 to +0.035) | Held |
| H2 | The shortcut's curve is close to the random line | It is not close. The shortcut's Qini score is 0.346 on visits and 0.377 on purchases, against 0 for random order. On visits its top 20% holds 73% of all the extra visits (random order: 20%) | Did not hold |
| H3 | The purchase results are too noisy to separate the three uplift methods from each other | Only in part. One model beat two models by +0.119 (+0.044 to +0.204); cross models could not be separated from either. All three were clearly worse than the shortcut | Held only in part |
| H4 | The weighted re-check does not change the order of the methods | Purchases: same order. Visits: the three uplift methods swapped places (two models, one model, cross models before the weights; one model, cross models, two models after). The shortcut was last both times | Held for purchases, not for visits |

By the rule fixed in section 14, the conclusions on visits "do not fully hold", and the page says so.
The unweighted numbers are still the result.

**What the numbers say, in plain words.**

1. *The ad works, a little.* +10.34 extra visits per 1,000 users (95% range +10.06 to +10.63) and
   +1.15 extra purchases per 1,000 (+1.08 to +1.22).
2. *On visits, an uplift method beats the shortcut only for small audiences.* One model minus the
   shortcut, in extra visits per 1,000 people shown the ad: +38.8 (+30.8 to +46.6) at the top 5% of
   the audience, +17.2 (+13.7 to +21.5) at 10%, +1.4 (+0.2 to +2.8) at 20% and -0.2 (-0.8 to +0.4)
   at 30%. From the top 30% on, the two cannot be told apart.
3. *The three uplift methods cannot be told apart on visits* (every paired range between them
   includes 0). The two-model method is the least steady: in seeds 2027 and 2028 its test Qini score
   (0.343 and 0.332) is below the shortcut's (0.349 and 0.350). One model and cross models beat the
   shortcut in all three seeds.
4. *On purchases the shortcut wins by a lot.* Qini score, difference to the shortcut: one model
   -0.119 (-0.170 to -0.060), two models -0.239 (-0.290 to -0.182), cross models -0.181 (-0.243 to
   -0.123). Only 40,774 of 13,979,592 users bought (0.29%), and every buyer also visited. I did not
   test why. My guess: with so few buyers, estimating the *difference* between two tiny rates is much
   noisier than estimating one rate, and the people most likely to buy are probably also the ones the
   ad can change most.
5. *The two groups were not perfectly alike, and it matters.* The biggest differences are f3 0.049,
   f6 0.040 and f5 0.031, and all 12 features together guess who could see the ad with a score of
   0.505 (0.5 is a coin flip). With weights that even this out, the ad's average effect on the test
   users is +7.80 (+7.16 to +8.51) extra visits per 1,000 instead of +10.34 (+9.75 to +11.01): about
   a quarter lower, and the two ranges do not overlap. If the weights are right, the plain comparison
   overstates the ad's effect on visits. For purchases the same re-check gives +1.00 (+0.81 to +1.16)
   instead of +1.15 (+0.98 to +1.30). The ranking conclusion on visits survives: the winner's lead
   over the shortcut is +0.023 with weights and +0.022 without. The weights are between 0.95 and 1.03
   for 98% of the test users; the extremes are 0.48 and 10.07. I did not look at which users carry
   the biggest weights.

**What I did not do.** I did not change any setting, and I did not dig further into the drop from
+10.34 to +7.80, because that would be a new analysis made after seeing the result. If I do it later
it goes in this section and is called exploratory.

## 16. Things I would do with more time

- Per-advertiser breakdowns (the file does not carry an advertiser column, so this needs another source).
- A causal forest and a neural uplift model as further methods.
- A cost model with real costs and revenues, instead of the "points" slider.
- Calibration of the uplift scores, not only their ranking.
- Find out where the drop from +10.34 to +7.80 comes from: which users carry the biggest weights,
  and whether f3 marks different tests. Then try another way of guessing each user's chance of being
  in the ad group (a plain logistic regression, say) and see whether the weighted effect stays near
  +7.80. This is exploratory and would be reported as such in section 15.
- Find out why the uplift methods lose to the shortcut on purchases (too few buyers, or something
  about the building block).
