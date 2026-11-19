---
title: "A closed box, hidden properties and splits that shift one thing at a time"
date: 2026-11-19
summary: "The first step was a world small enough to reason about: a deterministic Pymunk scene, an observation format that never leaks the hidden properties, and test splits built so that a failure points at its cause."
---

Curio's question is about experiments, so the world it experiments in had to come first, and it had to be boring in the right ways: [deterministic](/glossary/#deterministic), cheap, and honest about what is observable.

## The scene

A scene is a closed room with a floor, two walls and a ceiling, plus up to a couple of ramps, holding a few circles and boxes. One experiment is a single push: an impulse on one object, then a fixed number of recorded frames as everything slides, bounces and collides. The simulator is Pymunk, pinned to one exact version, because a learned model can only be checked against the engine it learned from.

The ceiling is there for a reason: without it a hard push could launch an object out of view, and the model would be asked to predict motion it never sees the end of. It is exported as a static segment like the floor and walls, so nothing an object can hit is hidden from the model.

Determinism is tested, not assumed. The same scene seed and push give bit-identical trajectories on the same platform, and the recorded data depends only on which split it is, how many experiments it holds and one starting seed for the whole split, not on how the work was spread across processor cores. Across platforms, and in the browser, the last bits can differ because maths libraries round `sin` and `cos` differently, which is why published numbers come from desktop runs only.

## What is observed and what is hidden

Each object has a mass, a friction coefficient and an elasticity. These are the [hidden properties](/glossary/#hidden-properties): the model never receives them as input, in any form. They are stored in a separate array that only scoring code reads, and the evaluation code hands them to no model except the [oracle](/glossary/#oracle), whose whole job is to re-run the true simulator.

The observation per object is position, velocity, angle, angular velocity, shape and size. The push itself is observed too: which object, which direction, how hard. Frame 0 of every experiment is recorded just after the push, which turned out to matter a great deal later (see the Milestone 4 post).

## Splits that isolate a cause

Besides the usual train, validation and in-distribution test [splits](/glossary/#dataset), there are four [out-of-distribution](/glossary/#ood) (OOD) test splits. Each moves exactly one axis outside the training range: heavier objects, higher friction, bouncier objects, or more objects per scene. If a model fails on one of them, the failure can be attributed to that axis alone.

A second family of splits holds several experiments on the same scene, each starting from the same initial state with a different push. These are what an agent that learns from its own experiments needs: the scene stays fixed, and only the experiment changes. Actions are drawn from a per-scene stream in order, so the first few experiments of a longer row are exactly a shorter row.

## The oracle as a data check

The first baseline was not a model at all. The oracle re-simulates each experiment with the true engine and the true hidden properties. Its error should be zero up to float32 storage rounding, and that is what it shows. A non-trivial oracle error would mean the stored data and the engine disagree, so it runs with every evaluation as a guard against stale or mislabelled data.

The data files are written in pieces (shards), and the loaders refuse a split whose pieces do not add up to the recorded number of experiments, so an interrupted generation run fails loudly instead of quietly training on less data.
