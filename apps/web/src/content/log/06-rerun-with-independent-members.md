---
title: "The rerun: corrected scores beat random, and mostly reproduce a simple rule"
date: 2026-11-19
summary: "With independently trained ensemble members and more scenes and seeds, the corrected disagreement and information-gain scores beat random experiments on mass error and held-out prediction. The original scores are still worse than random. The corrected scores largely do what a hand-written rule does, so this supports choosing experiments, not yet learned curiosity."
---

The previous post explained why the two model-based strategies failed: they treated agreement between the [ensemble](/glossary/#ensemble)'s models as certainty. It described two changes: [corrected scores](/glossary/#corrected-scores), and ensemble members trained separately from each other. This post is about the run that tested both.

## What was run

Each ensemble member was trained from scratch, on its own. Training has three stages: first the [graph model](/glossary/#graph-model) that predicts motion, then the [context encoder](/glossary/#context-encoder) that reads past experiments, then the [impulse-response head](/glossary/#impulse-head) that reads a mass out of them. Every member went through all three stages with its own [seed](/glossary/#seed) and the same number of training steps, and no member started from another's weights. The script that does this is `scripts/train_ensemble_member.py`.

The comparison then ran six strategies on new scenes of the kind the models were trained on, with more seeds and many more scenes than the first run: random, the hand-written [heuristic](/glossary/#heuristic), the corrected disagreement and information-gain scores, and the two original scores, kept for comparison under the name "[spread only](/glossary/#spread-only)". Every strategy saw the same scenes, so differences from random are [paired](/glossary/#paired): taken scene by scene.

## Independent members did not rescue the original scores

If the original scores had failed because the members shared a [warm start](/glossary/#warm-start), independent members should have fixed them. They did not: both spread-only scores are still clearly worse than random after almost every number of experiments.

The run also records the evidence for the explanation in the previous post. On the random strategy's runs, it splits objects into those pushed at least once and those never pushed, and compares how much the members disagree about each object's mass (their spread) with how wrong their average actually is (the error). On pushed objects, spread and error become close in size. On never-pushed objects, the spread stays near zero while the error stays large. Every member, however it was trained, predicts the same population-average mass for an object it has no evidence about. The members agree, and they are all wrong in the same way. A score that reads agreement as certainty will keep pushing objects that were already pushed.

So the problem was never the shared warm start. It is that several best guesses agreeing with each other does not mean they are right, when none of them has any evidence to go on.

## The corrected scores beat random

The corrected scores treat a never-pushed object as fully uncertain: as uncertain as the whole range of masses used to make the training scenes (the [prior](/glossary/#prior)). With that change, both beat random on mass error and on [held-out](/glossary/#held-out) prediction error for most numbers of experiments, with paired [confidence intervals](/glossary/#confidence-interval) that exclude zero. Information gain ends with the lowest mass error of all the strategies and is still ahead of random after the last experiment.

## What this does not show

The result needs several qualifications, and they matter as much as the result.

First, the corrected scores mostly reproduce the hand-written heuristic. That rule pushes the least-tested object, which means pushing each object once. With the prior term, a never-pushed object always looks like the most uncertain one, so the corrected scores do the same thing first, and their curves track the heuristic's closely. Information gain does beat the heuristic once every object has been pushed, but by a small margin.

Second, the prior is not learned. The variance used for never-pushed objects comes from the training mass range: knowledge of the training distribution handed to the agent.

Third, the advantage is mainly about getting there sooner. By the last experiment, random has also pushed most objects, and when predicting far ahead on held-out pushes, all strategies except the spread-only ones end close together.

Fourth, the scale and scope are still limited: one kind of scene ([preset](/glossary/#preset)), fewer seeds and scenes than the planned comparison, and no [out-of-distribution](/glossary/#ood) scenes. The ensemble is also still over-confident. The ranges it gives are more honest after experiments than before any, but they still contain the true outcome less often than they claim to.

Taken together, this is evidence that choosing experiments beats choosing them at random when mass is the hidden quantity. It is not yet evidence that learned curiosity beats a simple rule. Testing that needs a setting where pushing every object once is not already the best plan, and an uncertainty signal that does not have to be handed the answer for objects it has never seen.

The [Results page](/results/#active-learned) has the curves for every strategy, the paired comparisons with random and with the heuristic, the pushed versus never-pushed check, and the calibration numbers.
