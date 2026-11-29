# Who should get the offer?

A company has an ad (or a discount) and cannot show it to everyone. The obvious plan is to show it to the people most likely to buy. That plan wastes money, because many of those people would have bought anyway.

The better question is: **whose behaviour does the ad actually change?** This project tests whether a model can find those people, using a real randomized ad experiment with about 14 million users (the Criteo uplift dataset).

- **Live page:** https://anny-chan.github.io/uplift-targeting/ (drag the slider, see what each share of the audience is worth)
- **What it is:** an uplift-modelling study with four methods, honest error bars, and checks that the scoring cannot fool itself

## What I found

<!-- RESULTS:START -->
The results appear here after the first full run on the real data. Nothing in this repository is a
made-up result: until then, the only numbers anywhere come from `python -m uplift demo`, which uses
invented users and says so on every page it makes.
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

The full run reads all 14 million users, so it is easiest as a button: **Actions → Run the experiment → Run workflow**. It downloads the data, runs everything, saves the numbers in `reports/` and publishes the page.

## What this does not tell you

- The 12 features are anonymized and mixed by a random projection, so a method can rank people but nobody can say why someone ranks high.
- The data come from several of Criteo's tests. The dataset page does not say which advertisers or countries, so the results may not carry over to another company, product, country or year.
- "Could see the ad" is not the same as "saw the ad". Everything compares the group that was allowed to be shown the ad with the group that was held back, which is the fair comparison. Who actually saw the ad was not random.
- Purchases are rare, so the purchase results are much noisier than the visit results.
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
