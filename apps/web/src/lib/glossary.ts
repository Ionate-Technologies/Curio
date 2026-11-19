/**
 * Glossary: every technical term the site uses, in one or two plain sentences each.
 *
 * Rendered by src/pages/glossary.astro (one anchor per entry, `#<id>`) and linked from other
 * pages with <Term id="...">text</Term>, which fails the build on an unknown id. Definitions
 * describe the method as the code implements it (packages/curio); they contain no measured
 * numbers (those live in src/data/results.json and are shown on the pages).
 */

export interface GlossaryEntry {
  /** Anchor id on /glossary/ and the key used by <Term id>. */
  id: string;
  /** The term as a heading. */
  term: string;
  /** Other names for the same thing on the site. */
  aka?: readonly string[];
  /** One or two plain sentences. */
  def: string;
  /** Optional page that shows the idea in action. */
  see?: { href: string; label: string };
}

export interface GlossaryGroup {
  id: string;
  title: string;
  entries: readonly GlossaryEntry[];
}

export const GLOSSARY: readonly GlossaryGroup[] = [
  {
    id: "g-world",
    title: "The world Curio lives in",
    entries: [
      {
        id: "world-model",
        term: "World model",
        def: "A program that predicts what will happen next, given the current state of things and an action. With one, a system can try an action in imagination before doing it for real. Curio's is mostly learned from recorded examples rather than written down as equations; only two simple pieces are built in (a push changes velocity by push divided by mass, and each prediction corrects \"keep moving at the same velocity\").",
        see: { href: "/how-it-works/#world-model", label: "How it works" },
      },
      {
        id: "rigid-body",
        term: "2D rigid-body physics",
        def: "The physics of solid objects that do not bend or squash: they fall, slide, spin, bounce and collide. 2D means everything happens in a flat plane, like a side view of a table top.",
      },
      {
        id: "simulator",
        term: "Simulator",
        aka: ["physics engine", "Pymunk"],
        def: "A program that computes how objects move under the laws of physics. Curio's world is simulated with Pymunk, an open-source 2D physics engine; in this project it plays the part of the real world.",
        see: { href: "/playground/", label: "Playground" },
      },
      {
        id: "scene",
        term: "Scene",
        def: "One closed box with a few circles and boxes, sometimes ramps, and a hidden mass, friction and elasticity for each object. Walls, floor and ceiling keep every object in view.",
        see: { href: "/gallery/", label: "Gallery" },
      },
      {
        id: "static-segment",
        term: "Static segment",
        aka: ["statics"],
        def: "A wall, the floor, the ceiling or a ramp: a fixed line that objects can hit or slide on. Their positions are part of what the models are given.",
      },
      {
        id: "experiment",
        term: "Experiment",
        aka: ["push"],
        def: "One push on one object at the start, then recording what happens for 100 frames. Before each new experiment the scene is put back to its starting state, so every experiment on a scene starts from the same place.",
        see: { href: "/playground/", label: "Playground" },
      },
      {
        id: "impulse",
        term: "Impulse",
        def: "A sudden push, given by a direction and a strength. It changes the pushed object's velocity at once by the push divided by the object's mass, which is why a heavier object moves off more slowly.",
      },
      {
        id: "frame",
        term: "Frame",
        def: "One recorded snapshot of the scene. Experiments are recorded 60 times per simulated second; the first frame is taken just after the push.",
      },
      {
        id: "object-state",
        term: "Object state",
        aka: ["observations", "what the model sees"],
        def: "The numbers a model is given about each object at each frame: position, velocity, angle, spin (angular velocity), shape (circle or box) and size, plus where the walls and ramps are and which push was made. Never pixels, and never the hidden properties.",
        see: { href: "/how-it-works/#seen-hidden", label: "How it works" },
      },
      {
        id: "hidden-properties",
        term: "Hidden properties",
        def: "Each object's mass, friction and elasticity. They never appear in anything a model is given; they are stored separately and used only to score estimates against the truth.",
      },
      {
        id: "mass",
        term: "Mass",
        def: "How heavy an object is, and so how hard it is to get moving. Masses here have no real-world unit; only ratios matter, so a mass of 2 is twice as heavy as a mass of 1.",
      },
      {
        id: "friction",
        term: "Friction",
        def: "How strongly a surface resists sliding. A high-friction object sliding along the floor slows down quickly.",
      },
      {
        id: "elasticity",
        term: "Elasticity",
        aka: ["bounciness"],
        def: "How bouncy an object is: the share of its speed it keeps when it bounces off something. The site uses elasticity and bounciness for the same property.",
      },
      {
        id: "deterministic",
        term: "Deterministic",
        aka: ["bit-identical"],
        def: "The same scene and the same push always give exactly the same motion, down to the last digit, on the same kind of machine. That makes every recorded experiment reproducible.",
      },
      {
        id: "seed",
        term: "Seed",
        def: "A number that fixes a random choice so it can be repeated. A scene seed picks one scene from a preset (the same seed always gives the same scene); a model's training seed fixes the random starting point of its training. The Gallery's scene labels use scene seeds.",
      },
      {
        id: "preset",
        term: "Preset",
        def: "A family of scenes, defined by ranges for mass, friction, elasticity, number of objects and so on. The train preset is the kind the models learned from; each of the four other presets moves exactly one of those ranges outside the training range.",
      },
      {
        id: "training-distribution",
        term: "Training distribution",
        aka: ["training range", "in distribution"],
        def: "The kind of scene the models were trained on: the ranges of the train preset. In-distribution test scenes are new scenes of that same kind.",
      },
      {
        id: "ood",
        term: "Out of distribution",
        aka: ["OOD"],
        def: "Scenes unlike anything seen in training, here because one setting was moved outside the training range: heavier objects, higher friction, bouncier objects or more objects. They test whether a model learned something general or only fits what it saw.",
        see: { href: "/gallery/", label: "Gallery" },
      },
      {
        id: "dataset",
        term: "Dataset and splits",
        aka: ["test split", "validation data", "shards"],
        def: "A dataset is a large collection of recorded experiments, stored in files called shards. It is divided into splits: training data the models learn from, validation data used to choose settings, and test data kept apart for scoring, each made from different scenes.",
      },
      {
        id: "held-out",
        term: "Held out",
        def: "Kept apart and used only for scoring, never for training or for choosing. In the experiment loop, a few extra pushes per scene that no strategy can choose are held out to test how well the model predicts.",
      },
    ],
  },
  {
    id: "g-predict",
    title: "Models and prediction",
    entries: [
      {
        id: "neural-network",
        term: "Neural network",
        aka: ["model", "weights"],
        def: "A function with many adjustable numbers, called weights, that are tuned on examples until its outputs match them. All of Curio's learned parts are small neural networks.",
      },
      {
        id: "training",
        term: "Training",
        def: "Adjusting a network's weights so its predictions match recorded examples. Curio's networks were trained once, in advance, on recorded random pushes; their weights do not change while Curio runs experiments.",
        see: { href: "/how-it-works/#predict", label: "How it works" },
      },
      {
        id: "checkpoint",
        term: "Checkpoint",
        def: "A saved copy of a network's weights at one point in its training. Results name the checkpoints they used so they can be checked.",
      },
      {
        id: "one-step",
        term: "One-step prediction",
        def: "Predicting the next frame from the true current frame. It is the easy case, because a model never has to build on its own mistakes.",
      },
      {
        id: "rollout",
        term: "Rollout",
        def: "Predicting a whole sequence by feeding each prediction back in as the starting point for the next one. Errors compound: a small mistake early on is carried into every later frame.",
        see: { href: "/truth-vs-curio/", label: "Truth vs Curio" },
      },
      {
        id: "baseline",
        term: "Baseline",
        def: "A simpler method kept for comparison. A new method is only interesting if it beats sensible baselines. The site has two kinds: prediction baselines (how good is a model at predicting motion?) and experiment-choosing baselines (random choice and a hand-written rule).",
      },
      {
        id: "constant-velocity",
        term: "Constant velocity",
        def: "A prediction baseline with no physics at all: every object keeps moving in a straight line at its last observed velocity. It is the floor any model must beat.",
      },
      {
        id: "oracle",
        term: "Oracle",
        def: "Re-runs the real simulator with the true hidden properties. Its error should be about zero, so it is a check that the data and the simulator agree, not a model to beat.",
      },
      {
        id: "fitted-engine",
        term: "Fitted engine",
        def: "The real physics engine with the hidden properties unknown and estimated from experiments. It already knows the laws of physics, so it is a strong comparison; it was used in an early experiment-choosing run.",
      },
      {
        id: "system-identification",
        term: "System identification",
        aka: ["identifiability"],
        def: "Working out a system's unknown settings, here masses and other properties, from how it behaves. A property is identifiable when the experiments run so far pin it down.",
      },
      {
        id: "mlp",
        term: "MLP",
        aka: ["multilayer perceptron", "flat vector"],
        def: "The simplest kind of neural network. Here it sees all objects packed into one long list of numbers, so it must learn about each slot separately and has never learned what to do with more objects than it trained on.",
      },
      {
        id: "graph-model",
        term: "Graph dynamics model",
        aka: ["graph model", "message-passing network"],
        def: "Curio's world model. Each object is a node; objects close to each other exchange messages (learned summaries of their relative positions and velocities), and a nearby wall, floor or ramp sends a message to the object. Each object's next move is predicted from the messages it receives. The same rule is used for every pair, so it copes with more objects than it trained on.",
        see: { href: "/how-it-works/#predict", label: "How it works" },
      },
      {
        id: "permutation-equivariant",
        term: "Permutation-equivariant",
        def: "Renaming the objects (calling object 1 object 2, and so on) only renames the predictions, without changing them. The graph model has this property by design; the MLP does not.",
      },
      {
        id: "training-tricks",
        term: "Normaliser, input noise, multi-step loss",
        def: "Standard training details. A normaliser rescales inputs to similar sizes; input noise adds small random errors to the inputs so the model learns to recover from its own small mistakes; a multi-step loss scores several predicted steps in a row instead of one.",
      },
      {
        id: "position-error",
        term: "Position error",
        aka: ["px", "MAE", "RMSE"],
        def: "The distance between a predicted and a true position, in pixels of the simulated world (px). MAE is the average size of an error; RMSE is a similar average that weighs large errors more.",
      },
      {
        id: "contact-f1",
        term: "Contact F1",
        def: "A score from 0 to 1 for how well a model predicts when collisions start, counting a prediction within a couple of frames as correct. 1 is perfect.",
      },
      {
        id: "float32",
        term: "float32 rounding",
        def: "Numbers in the data files are stored with about seven significant digits, so even a perfect re-simulation differs from the stored data by a tiny amount.",
      },
    ],
  },
  {
    id: "g-infer",
    title: "Working out hidden properties",
    entries: [
      {
        id: "context",
        term: "Context",
        def: "The experiments already run on the current scene. The number of them is sometimes written B.",
      },
      {
        id: "context-encoder",
        term: "Context encoder",
        def: "The network that reads every experiment run so far on a scene and writes a short list of numbers for each object, its latent. Running it again with one more experiment is how Curio updates its estimates: a calculation, not more training.",
        see: { href: "/how-it-works/#infer", label: "How it works" },
      },
      {
        id: "latent",
        term: "Latent",
        aka: ["z", "latent state"],
        def: "A short list of numbers per object that summarises what the evidence says about it. Nobody tells the network what these numbers should mean; it learns whatever helps it predict, and probes check afterwards what they contain.",
      },
      {
        id: "conditioning",
        term: "Conditioning",
        def: "Giving the world model the latent as an extra input, so its predictions for an object can depend on what was inferred about it.",
      },
      {
        id: "prior",
        term: "Prior",
        aka: ["prior guess"],
        def: "The estimate before any evidence. With no experiments, every object starts from the same learned default latent, so Curio's mass estimates start at a middling value (they can differ a little with an object's shape and size, which the model can see). The corrected experiment-choosing scores also use a prior uncertainty: how spread out masses are in the training range, which is knowledge handed to the agent.",
      },
      {
        id: "impulse-head",
        term: "Impulse-response head",
        aka: ["head"],
        def: "A small extra part of the model that reads a mass estimate out of an object's latent. From that mass it computes the launch speed a push should cause (push divided by mass); training makes that match the recorded launch speed, which pulls the mass towards the true one. It never sees a true mass.",
      },
      {
        id: "launch-velocity",
        term: "Launch velocity",
        def: "The velocity of the pushed object just after the push. Because the push changes velocity by push divided by mass, it is the clearest evidence of mass in an experiment.",
      },
      {
        id: "linear-probe",
        term: "Linear probe",
        def: "A check of what the latent contains: fit the simplest possible formula (a weighted sum) from the latent to a true property on some scenes, then test it on other scenes. True values are used only for this check, never to train Curio.",
      },
      {
        id: "r2",
        term: "R²",
        def: "A score for how well estimates match the truth: 1 is perfect, 0 is no better than guessing the average for everything, and below 0 is worse than that.",
      },
      {
        id: "gate",
        term: "Gate",
        def: "A pass mark set in advance. Milestone 4's gate asked two things: that mass can be read back out of the latent well (a probe score, R², clearly above zero, aiming for 0.8; the Results table uses 0.8 as the pass mark), and that using the latent makes predictions more accurate. If it had failed, the plan was to stop and diagnose before going on.",
      },
      {
        id: "ablation",
        term: "Ablation",
        def: "Switching off one part of a system to see what it contributed. The no-z ablation is the same model, trained the same way, with the latent fixed to its default.",
      },
      {
        id: "shuffled-control",
        term: "Shuffled-label control",
        def: "Fitting the probe again after scrambling which true value belongs to which object. It should then fail; if it still scored well, the real probe score would mean little.",
      },
      {
        id: "relative-error",
        term: "Relative mass error",
        aka: ["median relative error"],
        def: "How far an estimate is from the true mass, as a fraction of the true mass: 0.1 means 10% off. The median is the middle value when all errors are sorted, a typical miss that a few huge errors cannot drag up.",
      },
      {
        id: "log-mass",
        term: "Log mass",
        def: "The logarithm of mass. On this scale doubling is always the same step, whether from 0.5 to 1 or from 1 to 2, which suits a quantity where ratios matter.",
      },
      {
        id: "extrapolate",
        term: "Extrapolate",
        def: "To give sensible answers outside the range seen in training. Curio's model does not extrapolate to heavier masses: on objects heavier than any it trained on, its estimates stay far from the true masses however many experiments it runs.",
      },
    ],
  },
  {
    id: "g-choose",
    title: "Choosing experiments",
    entries: [
      {
        id: "active-learning",
        term: "Active learning",
        aka: ["active loop", "experiment loop"],
        def: "The learner chooses which data to collect next instead of taking whatever comes. In Curio, each round proposes candidate pushes, a strategy picks one, the simulator runs it and the model re-reads all experiments so far.",
        see: { href: "/experiment/", label: "Watch Curio experiment" },
      },
      {
        id: "agent",
        term: "Agent",
        def: "Whatever acts. Here, the loop of model plus strategy that decides which push to run on a scene.",
      },
      {
        id: "strategy",
        term: "Strategy",
        def: "The rule that picks which candidate push to run in a round. Every strategy uses the same model to estimate masses; they differ only in which push they pick.",
      },
      {
        id: "candidates",
        term: "Candidate pushes",
        def: "The random pushes proposed in each round (a few dozen in the runs shown). Every strategy gets the same list in the same round, so any difference between them comes from choosing alone.",
      },
      {
        id: "round",
        term: "Round",
        def: "One pass through the experiment loop: one push chosen, run and added to the evidence.",
      },
      {
        id: "budget",
        term: "Budget",
        def: "The number of experiments allowed, or run so far, on a scene. Results are plotted against it: lower error at the same budget means faster.",
      },
      {
        id: "random-strategy",
        term: "Random",
        def: "The control strategy: it picks one of the candidate pushes at random. The claim under test is that choosing beats this.",
      },
      {
        id: "heuristic",
        term: "Simple rule (heuristic)",
        aka: ["heuristic", "push each object once"],
        def: "A hand-written rule that uses no model: push the object tested least so far, aimed at its nearest neighbour or a nearby surface. In effect it pushes each object once before repeating any.",
      },
      {
        id: "ensemble",
        term: "Ensemble",
        aka: ["ensemble member", "member"],
        def: "Several copies of the same model design, each trained separately from its own random starting point. Curio's estimate is their average, and how much they disagree is used as a sign of doubt.",
        see: { href: "/how-it-works/#choose", label: "How it works" },
      },
      {
        id: "disagreement",
        term: "Disagreement",
        aka: ["spread", "standard deviation across members"],
        def: "How much the ensemble members' answers differ. The catch: members can agree because they all fall back on the same default, which looks like certainty but is shared ignorance.",
      },
      {
        id: "uncertainty",
        term: "Uncertainty",
        def: "How much is still unknown about a quantity. Member disagreement is one rough sign of it, not the same thing.",
      },
      {
        id: "imagined-outcome",
        term: "Imagined outcome",
        def: "What the model predicts a push would do, worked out before the push is run. Each ensemble member makes its own prediction, using its own mass estimate.",
      },
      {
        id: "information-gain",
        term: "Information gain",
        def: "A strategy that, for each candidate push, imagines the outcome, re-reads the evidence as if that outcome had happened, and estimates how much the doubt about the masses would shrink. It runs the push expected to teach it the most. To keep it affordable it scores a fixed subset of the candidates.",
      },
      {
        id: "ensemble-disagreement",
        term: "Ensemble disagreement (strategy)",
        def: "A strategy that pushes the object whose mass is most in doubt, with a small bonus for pushes whose imagined outcomes the members disagree about early on.",
      },
      {
        id: "learned-curiosity",
        term: "Learned curiosity",
        aka: ["a learned sense of curiosity"],
        def: "Choosing experiments from the learned model's own doubt, as the ensemble-disagreement and information-gain strategies do, rather than from a fixed rule. Whether it beats a simple rule such as \"push each object once\" is the open part of Curio's question.",
        see: { href: "/how-it-works/#choose", label: "How it works" },
      },
      {
        id: "spread-only",
        term: "Spread-only scores",
        aka: ["original scores", "naive scores"],
        def: "The first versions of disagreement and information gain, which used member disagreement as the only measure of doubt. On never-pushed objects the members agree on the default mass, so these scores ignored them; they did worse than random.",
        see: { href: "/log/05-why-disagreement-ignored-unpushed-objects/", label: "Log post 5" },
      },
      {
        id: "corrected-scores",
        term: "Corrected scores",
        def: "The fixed versions of disagreement and information gain. A never-pushed object counts as having the full prior uncertainty of the training mass range, and member disagreement is used only for objects that have been pushed.",
      },
      {
        id: "expected-information",
        term: "Expected information",
        def: "The strategy used with the fitted engine: it imagines each candidate's outcome with the current fitted properties and prefers pushes that exercise the least-identified properties.",
      },
      {
        id: "inference-engine",
        term: "Inference engine",
        def: "The part of the loop that holds the current estimates and updates them from the experiments: either the fitted engine or the learned ensemble. It never sees the hidden properties or the simulator.",
      },
      {
        id: "point-estimate",
        term: "Point estimate",
        def: "A single best guess with no statement of how sure it is. Each ensemble member gives one.",
      },
      {
        id: "posterior",
        term: "Posterior",
        def: "In probability theory, what you should believe after seeing the evidence, including how unsure you should be. The spread of an ensemble is not a posterior: it can be narrow where little is known.",
      },
      {
        id: "warm-start",
        term: "Warm start",
        def: "Starting a network's training from one that is already trained instead of from scratch. The first ensemble's members shared one warm start, so they were less independent than intended.",
      },
    ],
  },
  {
    id: "g-measure",
    title: "Measuring and comparing",
    entries: [
      {
        id: "paired",
        term: "Paired comparison",
        aka: ["paired unit", "unit"],
        def: "Every strategy runs on the same scenes with the same candidate pushes, so differences are taken scene by scene. That removes the large variation between scenes, which would otherwise hide small differences. A unit is one scene run with one seed.",
      },
      {
        id: "confidence-interval",
        term: "95% confidence interval",
        aka: ["CI", "confidence band"],
        def: "A range that is likely to contain the true average, given how much results vary from scene to scene. When the interval of a difference does not include zero, the difference is unlikely to be chance.",
      },
      {
        id: "bootstrap",
        term: "Bootstrap",
        aka: ["scene bootstrap"],
        def: "Estimating how much a score could vary by recomputing it many times on scenes drawn again at random, with repeats, from the ones tested.",
      },
      {
        id: "calibration",
        term: "Calibration",
        aka: ["coverage", "nominal level", "over-confident", "Student t", "Gaussian interval"],
        def: "A model is calibrated if, when it gives a 90% range, the truth falls inside about 90% of the time. Coverage is how often it actually does; over-confident means its ranges are too narrow. Results checks this with two kinds of range (Gaussian, and Student t, which allows for having only a few members).",
      },
      {
        id: "spearman",
        term: "Spearman correlation",
        def: "A score from -1 to 1 for whether two quantities rise together in rank order, for example whether larger member spread goes with larger error. 0 means no relation.",
      },
      {
        id: "object-step",
        term: "Object-step",
        def: "One object at one frame: the unit counted when checking how often predicted ranges contain the true position.",
      },
      {
        id: "milestone",
        term: "Milestone",
        def: "The project is staged in six milestones: 1 the environment and data, 2 baselines, 3 the graph world model, 4 inferring hidden properties, 5 choosing experiments, 6 the write-up and release.",
        see: { href: "/how-it-works/#milestones", label: "How it works" },
      },
    ],
  },
];

const BY_ID = new Map<string, GlossaryEntry>(GLOSSARY.flatMap((g) => g.entries.map((e) => [e.id, e] as const)));

/** The entry with this id; throws (failing the build) if there is none. */
export function glossaryEntry(id: string): GlossaryEntry {
  const e = BY_ID.get(id);
  if (!e) throw new Error(`glossary.ts: no entry "${id}"`);
  return e;
}
