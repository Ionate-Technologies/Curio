---
title: "Milestone 4: the mass gate failed, and why the fix was an impulse-response head"
date: 2026-11-19
summary: "The first context model learned a latent that encoded elasticity but almost no mass, so it failed the gate. The cause was in how experiments are recorded. An impulse-response head that has to predict launch speed fixed it in distribution, but not for objects that were never pushed and not for masses outside the training range."
---

Milestone 4 asks whether Curio can infer hidden properties from experiments it has already seen. A [context encoder](/glossary/#context-encoder) reads past experiments on a scene and produces a [latent](/glossary/#latent) vector z per object, and the graph model is conditioned on z. The gate, set before the work started, has two parts: a [linear probe](/glossary/#linear-probe) from z to the true mass must give a held-out [R²](/glossary/#r2) clearly above zero, aiming for 0.8 (the Results page uses 0.8 as its pass mark), and conditioning on z must lower rollout error compared with a no-z [ablation](/glossary/#ablation) trained for just as long on the same data. If the gate failed, the plan said to stop and diagnose before going on.

## The first run

The first context model was trained only on the next-state prediction loss. Conditioning on z did lower rollout error. The probe told a split story: elasticity was readable from z, friction was not, and mass was barely above zero at every number of past experiments. The gate failed on mass.

## The diagnosis

Frame 0 of every experiment is recorded just after the push. By then the impulse has already been applied, and the pushed object is already moving at its launch velocity. From that point on, predicting the next frame needs mass only around collisions between objects, not in the frames where an object simply slides or flies. The loss gave the encoder almost no reason to represent mass, so it did not.

This matters beyond the probe. The active-learning loop has to predict what a candidate push will do before running it, starting from the scene as it is before the push. An impulse changes the pushed object's velocity by the impulse divided by its mass, so a model that does not know mass cannot even predict the first frame of a new experiment.

## The fix

The context model gained an [impulse-response head](/glossary/#impulse-head): a small readout of inverse mass from z, trained to predict the pushed object's observed launch velocity. No labels are involved. That needs the object's velocity just before the push, which is never recorded, because frames start just after it. But every experiment on a scene starts from the same state, so in an experiment where that object was not pushed, its first frame shows how it was moving at that moment without the push. That supplies the velocity before the push, and the difference is the launch speed the head must explain. The rest of the training stayed as before, and the no-z ablation was continued for the same extra steps so the comparison stayed fair.

With the head, the mass probe rises steadily as the number of past experiments grows and clears the gate at the largest number evaluated. Rollout error with z stays below the ablation. The [Results page](/results/#m4) has the curves and confidence intervals.

## What it still cannot do

Two limits are worth stating plainly, because they shape everything that follows.

First, objects that were never pushed in the context stay unidentified. For them the probe does no better than guessing the average mass. Much of the overall improvement with more experiments comes simply from more objects having been pushed at least once. This is the gap an experiment-choosing agent should close: push the objects you know least about.

Second, the model does not extrapolate. On the split with heavier objects than any seen in training, both the probe and the head get mass badly wrong. Rollout error on that split looks fine, but only because heavy objects move less after a push of the same size, not because the model understood their mass.
