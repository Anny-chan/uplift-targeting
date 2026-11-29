# Who should get the offer?

A company has an ad (or a discount) and cannot show it to everyone. The obvious plan is to show it to the people most likely to buy. That plan wastes money, because many of those people would have bought anyway.

The better question is: **whose behaviour does the ad actually change?** This project tests whether a model can find those people, using a real randomized ad experiment with about 14 million users (the Criteo uplift dataset).

- **Live page:** https://anny-chan.github.io/uplift-targeting/ (drag the slider, see what each share of the audience is worth)
- **What it is:** an uplift-modelling study with four methods, honest error bars, and checks that the scoring cannot fool itself

## What I found

<!-- SHORT:START -->
**The short version** (first full run, 29 Nov 2026; every number is in the tables below and on the page):

- **The ad works, a little.** 4.854% of the people who could see it visited the website, against 3.820% of those who could not. That is **+10.34 extra visits per 1,000 users** (95% range +10.06 to +10.63). For purchases it is +1.15 per 1,000 (+1.08 to +1.22).
- **Visits: a smart method beats the shortcut, but only a little, and only for small audiences.** The Qini score (higher is better) is 0.368 for "One model", the winner, and 0.346 for the shortcut "Likely visitors": a lead of +0.022 (+0.012 to +0.035). If the ad goes only to the top 5% of the audience, the lead is large (95.0 extra visits per 1,000 people shown the ad, against 56.2 for the shortcut). From the top 30% on, it is gone.
- **Purchases: the shortcut won.** Its Qini score is 0.377, against 0.258, 0.139 and 0.196 for the three uplift methods. Only 0.29% of the users bought anything. I did not test why the uplift methods lose so clearly.
- **The two groups were not perfectly alike**, so I also scored everything with weights that even this out. The order of the three uplift methods then changes, and the ad's average effect on visits comes out about a quarter lower (+7.80 instead of +10.34 per 1,000). So +10.34 may be too high.
- **I wrote down four predictions before the run.** One held, one did not, and two held only in part. [docs/DECISIONS.md](docs/DECISIONS.md), section 15, puts each one next to what happened.
<!-- SHORT:END -->

<!-- RESULTS:START -->
Full run on the real data, finished 2026-11-29 15:47 UTC. Settings `96eeba1cde32`, data file fingerprint `2716e1bf0fd1`. The page has the charts and every number: https://anny-chan.github.io/uplift-targeting/

Run on 13,979,592 users. Test group: 2,795,918 users the models never saw. Settings 96eeba1cde32. Ranges are 95% bootstrap ranges.

### Website visit

Showing the ad changed the visits rate from 3.820% (control, 2,096,937 users) to 4.854% (could see the ad, 11,882,655 users): **+10.34 visits per 1,000 users** (95% range +10.06 to +10.63).

Winner on the validation users: **One model**.

Winner minus the shortcut (Likely visitors), Qini score on the test users: +0.022 (+0.012 to +0.035).

Re-check with weights that even out small gaps between the ad group and the control group (test users): average effect +7.80 (+7.16 to +8.51) visits per 1,000 users, against +10.34 without weights; winner minus the shortcut, Qini score +0.023 (+0.010 to +0.040); methods in the same order: no; conclusions hold: no.

| Method | Qini score | Share of all extra visits found in the top 0.2 | Extra visits per 1,000 shown the ad, top 10% | Extra visits per 1,000 shown the ad, top 20% | Extra visits per 1,000 shown the ad, top 30% |
|---|---|---|---|---|---|
| Random order | 0 | 20% | 10.3 | 10.3 | 10.3 |
| Likely visitors | 0.346 (0.334 to 0.356) | 73 (70 to 76)% | 49.9 (45.2 to 54.8) | 37.9 (35.1 to 41.0) | 29.3 (27.5 to 31.6) |
| One model (winner) | 0.368 (0.355 to 0.384) | 76 (73 to 79)% | 67.1 (63.1 to 71.3) | 39.3 (36.7 to 42.3) | 29.1 (27.4 to 31.3) |
| Two models | 0.372 (0.351 to 0.401) | 78 (75 to 81)% | 60.6 (56.5 to 65.2) | 40.2 (37.8 to 42.8) | 30.2 (28.6 to 32.1) |
| Cross models | 0.364 (0.350 to 0.380) | 76 (73 to 79)% | 66.8 (63.1 to 71.5) | 39.5 (37.0 to 42.5) | 29.2 (27.4 to 31.3) |

Shuffled-flag check (Qini score with the ad flags shuffled; should be near 0):

- Likely visitors: shuffled +0.003 (largest 0.028) vs real 0.346
- One model: shuffled +0.005 (largest 0.022) vs real 0.368
- Two models: shuffled +0.003 (largest 0.019) vs real 0.372
- Cross models: shuffled +0.003 (largest 0.027) vs real 0.364

Repeated with 3 different random cuts (seeds 2026, 2027, 2028); winners: One model, One model, One model.

### Purchase

Showing the ad changed the purchases rate from 0.194% (control, 2,096,937 users) to 0.309% (could see the ad, 11,882,655 users): **+1.15 purchases per 1,000 users** (95% range +1.08 to +1.22).

Winner on the validation users: **Likely buyers**.

Re-check with weights that even out small gaps between the ad group and the control group (test users): average effect +1.00 (+0.81 to +1.16) purchases per 1,000 users, against +1.15 without weights; methods in the same order: yes; conclusions hold: yes.

| Method | Qini score | Share of all extra purchases found in the top 0.2 | Extra purchases per 1,000 shown the ad, top 10% | Extra purchases per 1,000 shown the ad, top 20% | Extra purchases per 1,000 shown the ad, top 30% |
|---|---|---|---|---|---|
| Random order | 0 | 20% | 1.2 | 1.2 | 1.2 |
| Likely buyers (winner) | 0.377 (0.341 to 0.414) | 83 (79 to 88)% | 7.9 (6.3 to 9.3) | 4.8 (4.0 to 5.5) | 3.5 (2.9 to 3.9) |
| One model | 0.258 (0.218 to 0.308) | 61 (54 to 68)% | 6.0 (5.1 to 7.0) | 3.5 (3.0 to 4.0) | 2.6 (2.3 to 3.0) |
| Two models | 0.139 (0.079 to 0.196) | 62 (55 to 68)% | 6.3 (5.0 to 7.5) | 3.6 (2.9 to 4.1) | 2.4 (2.0 to 2.8) |
| Cross models | 0.196 (0.146 to 0.251) | 65 (59 to 71)% | 6.2 (4.7 to 7.5) | 3.7 (3.0 to 4.4) | 2.7 (2.2 to 3.1) |

Shuffled-flag check (Qini score with the ad flags shuffled; should be near 0):

- Likely buyers: shuffled +0.009 (largest 0.107) vs real 0.377
- One model: shuffled -0.004 (largest 0.064) vs real 0.258
- Two models: shuffled +0.000 (largest 0.077) vs real 0.139
- Cross models: shuffled -0.001 (largest 0.095) vs real 0.196

Repeated with 3 different random cuts (seeds 2026, 2027, 2028); winners: Likely buyers, Likely buyers, Likely buyers.
<!-- RESULTS:END -->

## How it works, in five lines

1. In the experiment, a random group of people could be shown the ad and another random group could not. Because the split was random, the difference between the two groups is what the ad caused.
2. A model cannot see one person both with and without the ad. So each method estimates, for every person, *how much more likely they are to visit if they could see the ad*. That is the person's **uplift**.
3. Four methods are compared: the common shortcut ("who is likely to visit?") and three uplift methods (one model, two models, cross models).
4. Everything is judged on users the models never saw. The score is the **Qini score**: how much better than picking at random the ranking finds the people the ad changes. Every number has a 95% range.
5. As a check, the ad flags are shuffled. After shuffling, the ad did nothing by construction, so a fair scoring must find nothing.

The long version, with a worked example, is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Why you can trust the numbers

- **The settings were written down before the first real run.** [config.toml](config.toml) and [docs/DECISIONS.md](docs/DECISIONS.md) (section 2) were committed first. Anything changed afterwards must be listed there, with the reason.
- **The test users are used once.** Models learn on 60% of the users. The best method is chosen on another 20%. Only then are the last 20% scored.
- **Nothing from after the ad can leak in.** The `exposure` column (whether the user really saw the ad) depends on who was persuaded, so it is never used. A test replaces it with random noise and checks that every number stays exactly the same.
- **The leak tests are tested too.** One test lets test users leak into training on purpose and checks that the alarm goes off.
- **The scoring is checked against slow, obvious calculations**, and against made-up worlds where the right answer is known.
- **Deliberate mistakes are caught.** `python scripts/mutation_check.py` breaks the code on purpose in 16 different ways (wrong sign, swapped weights, test users in training, and so on) and checks that the tests notice. They caught all 16.
- **The randomization is checked.** Before any model is trained, the group that could see the ad is compared with the group that could not on every feature, and a model tries to guess who was in which group. If they differ a lot, nothing runs. A small gap shows as a warning on the page, and the scores are re-checked with weights that even it out (see [docs/DECISIONS.md](docs/DECISIONS.md), section 14).

## Run it yourself

You need Python 3.11 or newer.

```bash
pip install -e ".[dev]"

python -m uplift demo          # made-up users, no download, builds a page in site-demo/
pytest                         # all the tests (under a minute)

python -m uplift download      # the Criteo file, about 300 MB, into data/
python -m uplift run --sample 1000000   # a quick pipeline check on 1 million users
python -m uplift run           # the full run on all 14 million users (heavy: see the note below)
python -m uplift site          # builds site/index.html from reports/
```

The full run reads all 14 million users, so it is easiest as a button: **Actions → Run the experiment → Run workflow**. It downloads the data, runs everything (about 30 minutes on GitHub's free runner), saves the numbers in `reports/` and publishes the page.

## What this does not tell you

- The 12 features are anonymized and mixed by a random projection, so a method can rank people but nobody can say why someone ranks high.
- The data come from several of Criteo's tests. The dataset page does not say which advertisers or countries, so the results may not carry over to another company, product, country or year.
- "Could see the ad" is not the same as "saw the ad". Everything compares the group that was allowed to be shown the ad with the group that was held back, which is the fair comparison. Who actually saw the ad was not random.
- Purchases are rare, so the purchase results are much noisier than the visit results.
- The ad group and the control group were not perfectly alike on every feature. The weighted re-check corrects only for the differences the 12 features show, and it moves the ad's average effect on visits from +10.34 to +7.80 per 1,000. Which of the two is closer to the truth, the data cannot say.
- The data has no costs or revenues. The "what is it worth" chart lets you set a price; it does not know one.

## Where things are

| Path | What it is |
|---|---|
| `config.toml` | Every setting of the experiment (written down before the first real run) |
| `src/uplift/data.py` | Download, read in small types, cut into train / valid / test |
| `src/uplift/checks.py` | Data health checks, including the randomization check |
| `src/uplift/learners.py` | The four methods |
| `src/uplift/metrics.py` | Gain curve, Qini score, 95% ranges, shuffled-flag check |
| `src/uplift/experiment.py` | The whole experiment, start to finish |
| `src/uplift/synth.py` | Made-up users where the true effect of the ad is known (for the tests and the demo) |
| `src/uplift/site.py`, `assets/` | The web page: one file, no outside requests |
| `tests/` | Tests, including the leak tests (`pytest -m leakage`) |
| `exercises/` | Two functions to write yourself, with tests (see below) |
| `docs/` | Decisions and a plain explanation of the method |
| `.github/workflows/` | `ci.yml` (lint and tests) and `run.yml` (the experiment) |

### Exercises

[exercises/](exercises/) has two functions left blank: the Qini score and the two-model method. Writing them from scratch and passing the tests is the fastest way to understand the project properly.

## Data, credit and licence

The data is the **Criteo Uplift Modeling Dataset (v2.1)**, shared by Criteo AI Lab under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) licence. This repository does not contain a copy of it; the code downloads it from Criteo's own copy on [Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift), because the download address on Criteo's page no longer works. The numbers published here are computed from it. This is a non-commercial portfolio and learning project.

Source: https://ailab.criteo.com/?p=859

> Diemert Eustache, Betlei Artem, Renaudin Christophe, Massih-Reza Amini. *A Large Scale Benchmark for Uplift Modeling.* Proceedings of the AdKDD and TargetAd Workshop, KDD, London, United Kingdom, August 20, 2018.

The code in this repository is under the [MIT licence](LICENSE).
