---
title: "Why ensemble disagreement ignored the objects that most needed a push"
date: 2026-11-19
summary: "On an object nobody has pushed, every ensemble member predicts the same average mass, so their disagreement is close to zero exactly where the uncertainty is largest. Both model-based strategies were steering away from the right experiments. The scores have been corrected, the originals kept as baselines, and a rerun with independently trained members is in progress."
---

The previous post blamed the negative result mainly on an over-confident ensemble. Looking at which objects the strategies actually pushed pointed at something more basic. They kept pushing objects that had already been pushed, while other objects in the same scene were never touched.

## The cause

Each ensemble member is a point-estimate regressor. When it has seen an object only sitting still or being bumped, it has no evidence about that object's mass, so it falls back on its learned prior and reads off the population-average mass. Every member learned the same prior from the same data, so every member gives the same answer. Their spread on a never-pushed object is therefore close to zero, which is exactly where the true uncertainty is largest.

The two scores inherited this directly:

- **Disagreement** scored a push by how much the members' predicted positions differed. Members agree on never-pushed objects, so pushes on them scored low, and the strategy steered towards objects that had already been pushed, where the members had something to disagree about. The raw position variance also grows with the size of the push and with late, chaotic frames that say little about any property.
- **Information gain** scored a push by how much it would shrink the members' disagreement about mass. On a never-pushed object there is no disagreement to shrink, and an imagined first push makes the members' estimates differ, so the first push of an object scored as negative information. That is backwards.

Ensemble disagreement is not a posterior. It measures how much the members differ, not how much is unknown, and the two come apart precisely on objects nobody has looked at.

## The correction

Both scores now treat a never-pushed object as having the full prior uncertainty of log-mass under the scene generator. That is knowledge of the mass range, handed to the agent; it is not a label. The member spread is used only for objects that have been pushed, with a small floor.

- Disagreement now prefers pushing the object whose mass is most uncertain by that measure, with a small bonus for early disagreement about the outcome, scaled so it does not grow with push strength.
- Information gain now credits the first push of an object with the drop from the prior uncertainty to whatever spread the members are left with.

The original scores are kept, renamed as the "spread only" versions, so the negative result stays reproducible and every new run can be compared against them.

## What is running now

Two things change in the rerun. The model-based strategies use the corrected scores, with the original versions alongside as baselines. And the ensemble members are trained independently from scratch, each with its own seed, instead of sharing a warm start, to test whether the over-confidence came from that shared start.

Until that run finishes, the [Results page](/results/#active-learned) shows the first run, with the model-based rows labelled as the spread-only versions. The corrected strategies have not yet been shown to beat random. They are designed so that they should, and the rerun is the test.
