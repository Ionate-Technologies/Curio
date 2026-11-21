---
title: "The full-size comparison: choosing still beats random, and beats the simple rule only by a little"
date: 2026-11-20
summary: "The experiment-choosing comparison was run at the planned size, on the training kind of scene and on four unusual kinds, with a new version of the model that also estimates its own uncertainty about mass. Choosing beats random everywhere early on. Information gain beats the hand-written rule by a small margin on the training kind of scene and on two of the four unusual kinds, ties it on one, and loses on heavier objects. The model's own uncertainty changed almost nothing, and its check failed one test."
---

The earlier runs answered the main question on a few hundred scenes at a time. They all pointed the same way: choosing experiments beats choosing them at random, but the learned ways of choosing mostly copy a simple rule. Two things were still open. The comparison had never been run at the size the project planned from the start, and the corrected scores only worked because they were handed the range of masses in advance (a [prior](/glossary/#prior)). This post is about the run that addressed both.

## What was run

The comparison was run at the planned size: 500 new scenes for each of 5 seeds, so 2,500 [paired](/glossary/#paired) units per kind of scene, with a budget of 10 pushes each. It was run five times: once on the training kind of scene, and once on each of the four unusual kinds from the previous post ([presets](/glossary/#preset) with heavier objects, higher friction, bouncier objects, or more objects per scene).

The [ensemble](/glossary/#ensemble) was changed in one way. Each of its five members now also predicts how unsure it is about each object's [log mass](/glossary/#log-mass): a learned width around its estimate, which should be wide for an object it has never seen pushed and narrow for one it has. That allowed two new strategies: disagreement and [information gain](/glossary/#information-gain) computed from this learned uncertainty, with no hand-given prior. They ran next to the older versions that use the prior, next to random, and next to the hand-written [heuristic](/glossary/#heuristic) ("push the least-tested object"). Six strategies in all, every one on the same scenes.

Before the big run, the learned uncertainty was checked on its own, on validation scenes, against a list of criteria written down in advance.

## What was found

**Choosing beats random.** After four pushes, every strategy that chooses has clearly lower mass error than random on all five kinds of scene. On the training kind of scene and on most of the unusual ones, the gap is largest early and small after ten pushes: random catches up once it has happened to push every object.

**Information gain beats the simple rule, but only by a little.** On the training kind of scene, both information-gain scores pull ahead of the heuristic after a few pushes and stay ahead to the end. The lead is real, in the sense that its [confidence intervals](/glossary/#confidence-interval) exclude zero, but it is a fraction of a percentage point of mass error once the heuristic has pushed every object. The same small lead holds with higher friction and with more objects per scene. With bouncier objects, information gain with the prior is slightly behind the heuristic after three and four pushes and ties it after that, and the learned-uncertainty version falls slightly behind it. Disagreement is weaker: with the prior it ties the heuristic on the training kind of scene and with higher friction, the learned-uncertainty version ends slightly ahead there, both end slightly ahead with more objects, and both are behind it with bouncier objects.

**On heavier objects the simple rule wins.** Every strategy stays far from the true masses there, because the model was trained on lighter objects and does not [extrapolate](/glossary/#extrapolate). Within that failure, the heuristic still has the lowest mass error, and the model-based scores are worse than it after almost every number of pushes; after ten pushes all four are even slightly worse than random.

**The model's own uncertainty changed almost nothing.** The learned-uncertainty versions of disagreement and information gain end within a fraction of a percentage point of the prior versions on every kind of scene. With this many scenes, even such small differences can be told apart from zero, and they do not all go the same way: the learned-uncertainty versions end very slightly ahead on the training kind of scene and with higher friction, while learned-uncertainty information gain is slightly behind the prior version with bouncier objects and behind it after every number of pushes on heavier objects. None of these differences is large enough to change the picture.

## What failed

The check of the learned uncertainty passed every criterion but one. Its widths are honest: for objects never pushed, the width it predicts is about as large as its actual error, and its 90% ranges contain the truth about as often as they should. For pushed objects the ranges are, if anything, a little too wide. The failed criterion was the one that asked whether it knows more than a much simpler method: a lookup table that only knows how many times each object has been pushed. It does not. The table scores slightly better.

So the model learned an honest uncertainty, but one that adds nothing beyond counting pushes. That fits with the result above: a score built on push counts behaves like "push each object once", and that is what the learned-uncertainty strategies did. They picked the least-pushed object even more often than the prior versions did.

## What this means for the claim

The claim is that an agent that chooses its own experiments works out hidden properties faster, and predicts better, than one that experiments at random.

- **Faster than random:** supported, at the planned size, on the training kind of scene and on all four shifts, at least early on.
- **Better than a simple rule:** supported only by a small margin, on the training kind of scene and two of the four shifts. It does not hold for bouncier objects, and it reverses for heavier ones.
- **Because the model learned where it is unsure:** not supported. Removing the hand-given prior changed the results only slightly, a little better on some kinds of scene and a little worse on others, and the learned uncertainty that replaced it is no better than counting pushes.

The status stays "partly supported". These runs are large enough that the answer is unlikely to change with more scenes. The model itself was trained only once, so how much the result depends on that one training run is not measured.

## What is next

The heuristic is hard to beat because in every scene tested here, pushing each object once is already close to the best plan. The next step is a setting where that is not true: for example scenes where one push says little about an object and the most useful next push depends on what was seen, or where pushes have a cost. Only there can learned curiosity show whether it does more than count. The other open items are training the ensemble more than once, and the write-up.

The [Results page](/results/#active-full) has every number from these runs: the mass-error curves for each kind of scene, the paired comparisons with random, with the heuristic and between the two kinds of uncertainty, and the [full acceptance check](/results/#logmass-check) with its failed criterion. Since this post was written, the heavier-object failure was traced to the model's mass readout, and the uncertainty check was rerun on a retrained version under a revised comparison; the [next post](/log/09-heavier-mass-readout/) covers both.
