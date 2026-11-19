---
title: "The first active-learning comparison went against the hypothesis"
date: 2026-11-19
summary: "With the learned ensemble choosing experiments, ensemble disagreement and information gain both did worse than random on mass error and on held-out prediction. Only a hand-written heuristic beat random, and only with few experiments. This post records the result as it came out."
---

This is the comparison the project exists for: does an agent that chooses its own experiments learn faster than one that pushes at random?

## The loop

On each fresh scene, a strategy picks one push per round from a set of random candidates, the simulator runs only that push, and the model updates its belief. After every round the model is scored on two things: how close its mass estimates are to the truth, and how well it predicts held-out experiments on the same scene. Every strategy runs on the same scenes, so the differences from random are paired.

The loop talks to the model through an [inference-engine](/glossary/#inference-engine) interface that never exposes hidden labels or the simulator. Strategies can only see what an experimenter could: the scene before the push, the experiments run so far, and the model's own beliefs.

Two engines plug into it. The fitted engine is the true simulator with properties fitted to the experiments so far. The learned engine is an [ensemble](/glossary/#ensemble) of context models with impulse-response heads; the spread between members is the uncertainty signal.

Strategies:

- **Random**, the control.
- **[Heuristic](/glossary/#heuristic)**, a hand-written rule with no model: push the least-tested object towards a neighbour or a surface.
- **Expected information** (fitted engine), which imagines each push under the current fit and prefers ones that exercise the least-identified properties.
- **Ensemble disagreement** and **information gain** (learned engine), which prefer pushes where the members disagree most about the outcome, or where the imagined outcome would shrink the members' disagreement about mass the most.

## What happened

With the fitted engine, the heuristic did well on mass: pushing each object in turn quickly gives the two different pushes per object that pin its mass down exactly. Expected information did not show a consistent advantage over random.

With the learned ensemble, the result was negative. Disagreement and information gain both ended with higher mass error and higher held-out rollout error than random, and information gain was the worst of all. The heuristic beat random at small budgets and then levelled off with it.

The [calibration](/glossary/#calibration) check explains part of it. If the ensemble's spread were an honest uncertainty, its intervals would contain the true outcome as often as their nominal level says. They contain it far less often: the ensemble is badly over-confident. Its spread still ranks errors in the right order, but it is far too small in absolute terms.

## Why it should not be read as final

- The run used one seed and a few dozen scenes. The planned comparison has several seeds and many more scenes.
- The ensemble's members shared one [warm start](/glossary/#warm-start) (they all began training from the same already-trained network), and most of them were trained for about half as many steps as the first. Members that start from the same point and train briefly will tend to agree, which would make the ensemble over-confident. That was the suspected cause when this result was written down, and it was untested.

When this post was written, the [Results page](/results/#active-learned) showed this run's curves, paired differences and calibration numbers; it now shows the rerun described [two posts later](/log/06-rerun-with-independent-members/), and this run's output stays in `results/active_learned/run1`. The next post is about what turned out to be a more basic problem with the two model-based scores.
