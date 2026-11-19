---
title: "Out of distribution: choosing experiments still beats random, and the simple rule still holds its own"
date: 2026-11-19
summary: "The learned active loop was run on four scene presets that each move one property outside the training range. Choosing experiments beats random on mass error early on every preset. Against the hand-written heuristic, the corrected scores win by a small margin on two presets, tie on one, and lose on heavier objects, where every strategy stays far from the true masses."
---

The previous post ended with a result on the training distribution: the corrected disagreement and information-gain scores beat random, but they mostly reproduce the hand-written rule "push each object once". One open item was that no out-of-distribution scene had been through the active loop. This post is about the runs that did that.

## What was run

The same comparison as before, with the same five independently trained ensemble members, the same six strategies and the same number of scenes and seeds, on four scene presets instead of the training one. Each [preset](/glossary/#preset) moves exactly one range of the scene generator outside what the members were trained on: heavier objects, higher friction, bouncier objects, or more objects per scene. The members never saw any of these scenes in training. Only mass is scored, because the learned model has no explicit estimate of friction or elasticity, so on those two presets the shifted property is only felt through its effect on the mass estimate and on prediction.

## Choosing experiments still beats random

On every preset, the heuristic and both corrected scores have clearly lower mass error than random after a few experiments, with paired confidence intervals that exclude zero. The two original, spread-only scores end worse than random on every preset, as they did on the training distribution.

How long the advantage lasts depends on the preset. With more objects per scene, random needs more pushes before it has touched every object, so the gap to random stays open up to the largest budget. With higher friction or bouncier objects the picture is close to the training-range one: the gap is large early and small by the end.

## Against the simple rule

The useful question is whether the model-based scores beat the heuristic, so the exporter pairs every strategy with the heuristic on the same scenes. The answer differs by preset.

- **Higher friction.** Information gain beats the heuristic on mass error from a few experiments onwards, by a small margin, much as on the training distribution. Disagreement ties it.
- **More objects.** Both corrected scores beat the heuristic once most objects have been pushed, again by a small margin.
- **Bouncier objects.** Information gain is never clearly different from the heuristic on mass error. Disagreement is worse than it at almost every budget and ends no better than random.
- **Heavier objects.** Both corrected scores are worse than the heuristic at almost every budget. Information gain beats random only over the first part of the budget range and ends slightly worse than random; disagreement falls behind random sooner. The heuristic has the lowest mass error of all strategies.

So the small edge information gain had over the heuristic on the training distribution survives two of the four shifts, disappears on one, and reverses on the fourth.

## Heavier objects: a failure of the model, and of the prior

On heavier objects every strategy plateaus far from the true masses. This was expected from Milestone 4, where the context model's mass read-out failed on the same shift: the members were trained on lighter objects and do not extrapolate. The active loop cannot fix a model that cannot represent the answer.

There is a second problem specific to the corrected scores. The prior they use for an object that has never been pushed is the training mass range. On this preset every true mass lies above that range, so the prior is wrong for every object in every scene, and the scores steer by it anyway. The ensemble's uncertainty is also least reliable here: its predictive intervals cover the true outcome noticeably less often on this preset than on the other three or on the training distribution.

## What this does and does not show

Choosing experiments beats choosing them at random on all four shifts, at least early on. That part of the claim now holds beyond the training distribution.

Learned curiosity beating a simple rule is still not shown. Where the corrected scores win, the margin is small; on bouncier objects they do not win; on heavier objects they lose. And in every one of these presets, pushing each object once is still a good plan, so none of them is the setting the hypothesis really needs: one where the obvious rule is not already close to the best plan.

The claim stays "under test". Each preset was run once, at the same scale as the training-range run, not the planned comparison with more seeds and many more scenes.

The [Results page](/results/#active-ood) has the mass-error curves for each preset, the tables at an intermediate and the final budget, and the paired comparisons with random and with the heuristic.
