---
title: "Out of distribution: choosing experiments still beats random, and the simple rule still holds its own"
date: 2026-11-19
summary: "The learned active loop was run on four scene presets that each move one property outside the training range. Choosing experiments beats random on mass error early on every preset. Against the hand-written heuristic, the corrected scores win by a small margin on two presets, tie on one, and lose on heavier objects, where every strategy stays far from the true masses."
---

The previous post ended with a result on the training distribution: the corrected disagreement and information-gain scores beat random, but they mostly reproduce the hand-written rule "push each object once". One open item was that the experiment-choosing loop had never been run on [out-of-distribution](/glossary/#ood) scenes: scenes unlike the ones the models were trained on. This post is about the runs that did that.

## What was run

The same comparison as before: the ensemble from the previous post, unchanged and not retrained, the same six strategies, and the same number of scenes and seeds. What changed is the kind of scene. Instead of the training kind, there are four new kinds ([presets](/glossary/#preset)), each with one setting moved outside the range the models were trained on: heavier objects, higher friction, bouncier objects, or more objects per scene. The models never saw any of these scenes in training. Only mass is scored, because the learned model gives no separate estimate of friction or bounciness. On those two presets, the changed setting shows up only through its effect on the mass estimate and on prediction.

## Choosing experiments still beats random

On every preset, the heuristic and both [corrected scores](/glossary/#corrected-scores) have clearly lower mass error than random after a few experiments, with [paired](/glossary/#paired) [confidence intervals](/glossary/#confidence-interval) that exclude zero. The two original, spread-only scores end worse than random on every preset, as they did on the training distribution.

How long the advantage lasts depends on the preset. With more objects per scene, random needs more pushes before it has touched every object, so the gap to random stays open up to the last experiment. With higher friction or bouncier objects the picture is close to the training-range one: the gap is large early and small by the end.

## Against the simple rule

The useful question is whether the model-based scores beat the [heuristic](/glossary/#heuristic), so every strategy is also compared with the heuristic scene by scene. The answer differs by preset.

- **Higher friction.** Information gain beats the heuristic on mass error from a few experiments on, by a small margin, much as on the training distribution. Disagreement ties it.
- **More objects.** Both corrected scores beat the heuristic once most objects have been pushed, again by a small margin.
- **Bouncier objects.** Information gain is never clearly different from the heuristic on mass error. Disagreement is worse than it after almost every number of experiments and ends no better than random.
- **Heavier objects.** Both corrected scores are worse than the heuristic after almost every number of experiments. Information gain beats random only during the first part of the run and ends slightly worse than random; disagreement falls behind random sooner. The heuristic has the lowest mass error of all strategies.

So the small edge information gain had over the heuristic on the training distribution survives two of the four shifts, disappears on one, and reverses on the fourth.

## Heavier objects: a failure of the model, and of the prior

On heavier objects every strategy plateaus far from the true masses. This was expected from Milestone 4, where the model's mass estimate already failed on these same heavier objects: the models were trained on lighter objects and do not [extrapolate](/glossary/#extrapolate). The active loop cannot fix a model that cannot represent the answer.

There is a second problem specific to the corrected scores. For an object that has never been pushed, they assume its mass could be anywhere in the training mass range (their [prior](/glossary/#prior)). On this preset every true mass lies above that range, so the prior is wrong for every object in every scene, and the scores steer by it anyway. The ensemble's sense of its own uncertainty is also least reliable here: the ranges it gives contain the true outcome noticeably less often on this preset than on the other three or on the training kind of scene.

## What this does and does not show

Choosing experiments beats choosing them at random on all four shifts, at least early on. That part of the claim now holds beyond the training distribution.

Learned curiosity beating a simple rule is still not shown. Where the corrected scores win, the margin is small; on bouncier objects they do not win; on heavier objects they lose. And in every one of these presets, pushing each object once is still a good plan, so none of them is the setting the hypothesis really needs: one where the obvious rule is not already close to the best plan.

The claim stays "under test". Each preset was run once, at the same size as the run on the training kind of scene, not the planned comparison with more seeds and many more scenes.

The [Results page](/results/#active-ood) has the mass-error curves for each preset, the tables after a few experiments and after the last one, and the paired comparisons with random and with the heuristic.
