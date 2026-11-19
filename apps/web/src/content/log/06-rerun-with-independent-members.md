---
title: "The rerun: corrected scores beat random, and mostly reproduce a simple rule"
date: 2026-11-19
summary: "With independently trained ensemble members and more scenes and seeds, the corrected disagreement and information-gain scores beat random experiments on mass error and held-out prediction. The original scores are still worse than random. The corrected scores largely do what a hand-written rule does, so this supports choosing experiments, not yet learned curiosity."
---

The previous post traced the failure of the two model-based strategies to how they read ensemble disagreement, and described two changes: corrected scores, and ensemble members trained independently. This post is about the run that tested both.

## What was run

Each ensemble member was trained on its own from scratch: graph dynamics, then the context encoder, then the impulse-response head, each stage with the member's own seed, the same number of steps for every member, and no shared starting point. The script that does this is `scripts/train_ensemble_member.py`.

The comparison then ran these strategies on the same scenes from the training distribution, with more seeds and many more scenes than the first run: random, the hand-written heuristic, the corrected disagreement and information-gain scores, and the two original scores, kept as baselines under the name "spread only". Every strategy saw the same scenes, so differences from random are paired.

## Independent members did not rescue the original scores

If the original scores had failed because the members shared a [warm start](/glossary/#warm-start), independent members should have fixed them. They did not: both spread-only scores are still clearly worse than random, at almost every budget.

The run also records the evidence for the explanation in the previous post. On the random strategy's runs, it splits objects into those pushed at least once and those never pushed, and compares the members' spread of log mass with the actual error. On pushed objects, spread and error become close in size. On never-pushed objects, the spread stays near zero while the error stays large. Every member, however it was trained, predicts the same population-average mass for an object it has no evidence about. The members agree, and they are all wrong in the same way. A score that reads agreement as certainty will keep pushing objects that were already pushed.

So the problem was never the shared warm start. It is that disagreement between point estimates is not uncertainty about things none of them has evidence on.

## The corrected scores beat random

The corrected scores give a never-pushed object the prior uncertainty of its log mass, taken from the scene generator's training mass range. With that change, both beat random on mass error and on held-out rollout error over most of the budget range, with [paired](/glossary/#paired) [confidence intervals](/glossary/#confidence-interval) that exclude zero. Information gain ends with the lowest mass error of all the strategies and is still ahead of random at the largest budget.

## What this does not show

The result needs several qualifications, and they matter as much as the result.

First, the corrected scores mostly reproduce the hand-written heuristic. That rule pushes the least-tested object, which means pushing each object once. With the prior term, a never-pushed object always looks like the most uncertain one, so the corrected scores do the same thing first, and their curves track the heuristic's closely. Information gain does beat the heuristic once every object has been pushed, but by a small margin.

Second, the prior is not learned. The variance used for never-pushed objects comes from the training mass range: knowledge of the training distribution handed to the agent.

Third, the advantage is mainly about getting there sooner. By the largest budget, random has also pushed most objects, and on long-horizon held-out prediction the strategies other than the spread-only ones end close together.

Fourth, the scale and scope are still limited: one scene preset, fewer seeds and scenes than the planned comparison, and no out-of-distribution preset. The ensemble is also still over-confident. Its intervals are better calibrated after experiments than before any, but they still contain the true outcome less often than their nominal level says.

Taken together, this is evidence that choosing experiments beats choosing them at random when mass is the hidden quantity. It is not yet evidence that learned curiosity beats a simple rule. Testing that needs a setting where pushing every object once is not already the best plan, and an uncertainty signal that does not have to be handed the answer for objects it has never seen.

The [Results page](/results/#active-learned) has the curves for every strategy, the paired comparisons with random and with the heuristic, the pushed versus never-pushed check, and the calibration numbers.
