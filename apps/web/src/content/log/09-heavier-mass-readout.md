---
title: "Why heavier objects failed: the model had the evidence but could not read it out"
date: 2026-11-21
summary: "On objects heavier than any seen in training, every mass estimate stayed far off. A diagnosis showed the pushes carried the answer and the failure was the last step that turns measurements into a mass. With that step fixed, mass is right after one push per object, for heavier objects too, and every strategy that pushes each object once ties on it. That makes mass too easy a target to test the claim, so the open question moves to friction, bounciness and prediction."
---

The full-size comparison in the [previous post](/log/08-full-size-comparison/) had one clear failure. On scenes with heavier objects than any seen in training, every strategy stayed far from the true masses, however many pushes it made, and the simple rule ("push the least-tested object") came out ahead of the learned scores. The model did not [extrapolate](/glossary/#extrapolate). This post is about why, what was changed, and what the change means for the claim.

## What failed

The model was trained on masses in one range, and the heavier scenes use masses well above it. After every object had been pushed, the model's mass estimates for those objects still sat just above the top of the training range. Heavier objects came out heavier than training objects, but not nearly heavy enough: plotted on a log scale, the estimates rose far more slowly than the true masses.

## What the diagnosis found

A push gives an object a known [impulse](/glossary/#impulse). Divide the change in the object's velocity along the push by that impulse, and you get one over its mass. That is basic physics, and it holds whatever the mass is. Applied by hand to the same pushes, this formula gets the mass right up to rounding error, heavier objects included.

So the information was there. The model receives exactly those velocities, but passes them through layers whose output is bounded, and the step that reads a mass out of its internal summary was fitted only on training masses. It could reproduce masses like the ones it had seen and nothing beyond them. The failure was in reading the answer out, not in the experiments.

## The fix

The readout is now handed the measurement directly: the formula's value, on a log scale, worked out from what the model observes (the velocities just after each push, and the push itself; never the hidden properties). A learned weight multiplies it, and the rest of the readout adds a small learned correction.

This needs saying plainly: the weight was started at 1, which is already the physics relation, and it stayed close to 1 during training. In a trial where the weight was started at 0, training on the usual masses moved it only a fraction of the way. So the model did not discover the relation. It was given it, and kept it. Training also added a little error: on pushed objects, the formula alone is more accurate than the trained readout.

A new set of five members was trained this way. A side effect is that the model's internal summary of a scene (its [latent](/glossary/#latent)) no longer carries mass on its own; mass now comes mostly through the new path.

## What got better

With the same scenes and the same pushes as before:

- **Heavier objects:** mass error fell from far off to within a couple of percent, and the estimates now rise with the true mass at the right rate.
- **The training range:** mass error also dropped, to about the same small level.
- **Prediction:** the model's predictions of extra pushes it never chose ([held-out](/glossary/#held-out) error) improved a lot on heavier objects, and are now about as good as the same model gets when it is handed the true masses. What prediction error remains is not about mass.

The experiment-choosing loop was then run again with the new members, on the training range and on heavier objects. This was a small run (a few dozen scenes, two seeds), not the full size of the previous post. From the fourth push on, the simple rule and both versions of information gain end up with the same mass error on both kinds of scene; their differences are a small fraction of a percentage point. Random gets there more slowly, because it does not always push every object. The only differences between the covering strategies are in the first two or three pushes, where information gain with the learned uncertainty predicts held-out pushes somewhat better than the rule on the training range.

The model's own uncertainty about mass was checked again on the new members, and it now fails three of the eleven criteria. Mostly that is because mass became too easy: after a push, the real error is far smaller than the narrowest uncertainty the model is built to express, so a table that only counts pushes scores better.

## A correction about the uncertainty check

The previous post said the learned uncertainty failed one test: a lookup table by push count scored better. That was true of the version the full-size runs used, and it still is. Since then, the uncertainty part of those members was retrained with a few extra observed inputs, and the comparison with the table was revised so that the table and the ensemble are combined across members in the same way. Under the revised comparison the retrained version passes. Under the original comparison, the table still wins. The revision is fair as a test of the uncertainty itself, but it was made after the first failure, and the information-gain strategy combines the members the way the original comparison scores them. The [Results page](/results/#logmass-check) shows both numbers.

## What this costs the claim

The claim is that an agent that chooses its own experiments works out hidden properties faster, and predicts better, than one that experiments at random.

- The heavier-object failure in the previous post was not about choosing experiments. It came from the readout, and with the readout fixed it goes away.
- Once mass is read correctly, one push per object settles it. Any strategy that pushes each object once is as good as any other on mass. There is nothing left for a clever choice to win.
- So mass, the property this project has measured from the start, turned out to be too easy a target to show what choosing experiments is worth. "Faster than random" still holds, but only in the sense that random sometimes forgets an object.

The open question moves to properties that one push does not settle: friction and bounciness, which the model does not yet estimate on their own, and prediction itself.

## What is next

- Give the model a way to report friction and bounciness, or at least test whether its internal summary carries them, so that experiment choice can be scored on them.
- Look for settings where one push per object is not enough: properties that only show up in certain kinds of contact, or pushes with a cost.
- If the new members are used for more experiment-choosing runs, run them at the full size, and check one thing first: when information gain imagines a push, the imagined result already contains the imagining member's own mass guess, which the new path then reads back almost exactly.

Every number behind this post is on the [Results page](/results/#mass-fix), in the section on the diagnosis and fix.
