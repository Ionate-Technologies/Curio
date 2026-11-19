---
title: "Baselines first, then a graph model"
date: 2026-11-19
summary: "Before any learned model could be called good, it needed something to beat: constant velocity, the oracle, a physics engine with fitted properties, and an MLP. The graph dynamics model then had to beat the MLP everywhere, including scenes with more objects than it was trained on."
---

A world model is only interesting relative to the alternatives, so the [baselines](/glossary/#baseline) came before the model the project is about.

## The ladder of baselines

- **Constant velocity** keeps every object moving in a straight line. It knows no physics, so it marks the floor: any model that does not beat it has learned nothing useful.
- **Oracle** re-simulates with the true engine and true properties. It marks the best possible score and doubles as a data check (see the previous post).
- **Fitted engine** is the real simulator with hidden properties fitted to observed experiments. It is the strong baseline: if [system identification](/glossary/#system-identification) with the true engine already predicts well, a learned model has to be better, cheaper or more general to justify itself. With two different pushes on the same object, the object's mass can be solved for exactly; friction shows only in sliding contact and elasticity only in impacts, and an object that is never pushed reveals its mass only through collisions. Which experiments can pin down which property (what can be identified from what) is exactly what an experiment-choosing agent should exploit. The fitted engine is implemented and is used as a model in the active-learning loop, but it has not yet been scored in the single-experiment baseline tables, which still list it as not evaluated.
- **MLP** takes every object's numbers packed into one long list, with empty slots filled with zeros when a scene has fewer objects, and predicts corrections to constant velocity. It is the learned baseline. It is not [permutation-equivariant](/glossary/#permutation-equivariant), and the object slots beyond the training scenes' maximum are never trained, so the split with more objects is where it was expected to struggle.

Every model is scored the same way: one-step position and velocity error, position error several steps into a [rollout](/glossary/#rollout) started from the true state, and how well it predicts the moments when contacts begin.

## The graph dynamics model

The graph model treats objects as nodes and connects nearby objects with edges that carry messages both ways. Walls, the floor, the ceiling and ramps are not nodes: they never move, so each one near an object only sends that object a one-way message. The model sees only relative geometry, never absolute position, and it adds up the messages each object receives, so it has no notion of how many objects a scene contains. It shares the MLP's features, [normaliser, input noise and multi-step loss](/glossary/#training-tricks), so the comparison isolates the architecture.

It beat the MLP on rollout error on every test split, including the split with more objects than any training scene. That was the condition for finishing Milestone 3. The tables, with their exact values, are on the [Results page](/results/#baselines).

## What these numbers do not say

Each model was trained once. Without repeated training runs there is no estimate of how much the ranking could move from seed to seed, so the comparison rests on one training run of each model.
