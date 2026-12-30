"""CPU MuJoCo evaluation of a compact 22-joint open-loop plan.

Scene and evaluation conventions: Trinkle23897/beating-neural-nets,
unitree/, revision specified below. No downloaded Python is executed.
"""
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import mujoco as mj
import numpy as np

REV = "bbf62bc062c414a93d293769867ca0a9adfae2ae"
PATH = f"Trinkle23897/beating-neural-nets/{REV}/unitree"
FILES = {
    "scene.npz": (f"https://media.githubusercontent.com/media/{PATH}/scene.npz",
                  "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc"),
}
MAX_MEAN, MAX_GROUP = 0.5, 0.75
SCOPE = ("Simulation only. No demonstration, control program, fitted coefficients or prior "
         "trajectories are loaded. Joint limits and a periodic motion family are design priors. "
         "A fixed wrist and a single open-loop gesture cannot recover from arbitrary disturbances.")
GROUPS = ("16mm", "17.6mm", "mass+10%", "friction-15%", "camera-noise")
BUDGET = 5
BATCH = 16


def identity(case):
    return case[2][0]  # A release and all its physical variants belong together.


def versions():
    return {"numpy": np.__version__, "mujoco": mj.__version__}


def policy(control, branch=None):
    """Emit only newly generated joint targets, in radians at 50 Hz."""
    main = f"    return {control.tolist()!r}"
    if branch is not None:
        feature, threshold, other = branch
        main = (f"    if eye[{feature}] > {threshold!r}:\n"
                f"        return {other.tolist()!r}\n" + main)
    return f'''# Simulation only. One camera reading. No previous episode state.
def solve(eye):
{main}

def play(eye):
    return [], solve(eye)
'''


def baseline(assets):
    return policy(np.zeros((1, 22)))


@lru_cache(maxsize=5)
def plant(scene, group):
    with np.load(scene, allow_pickle=False) as data:
        binary = data["mjb_thick" if group == "17.6mm" else "mjb"].tobytes()
        model = mj.MjModel.from_binary_path("hand.mjb", {"hand.mjb": binary})
        if group == "mass+10%":
            model.body_mass[-1] *= 1.10
            model.body_inertia[-1] *= 1.10
            mj.mj_setConst(model, mj.MjData(model))
        if group == "friction-15%":
            hand = (model.geom_bodyid > 0) & (model.geom_bodyid < model.nbody - 1)
            model.geom_friction[hand, 0] *= .85
        return model, data["static"], data["dynamic"], float(data["speed"].item())


def release(model, seed, noise_scale=1.):
    rng = np.random.default_rng(seed)
    d = mj.MjData(model)
    d.qpos[:22] = 0
    d.qpos[22:25] = rng.uniform([-.115, -.015, .35], [-.085, .015, .65])
    yaw, pitch = rng.uniform([-180, -10], [180, 10])
    a, b = np.deg2rad([yaw, -pitch]) / 2
    c, s = np.cos(a), np.sin(a)
    d.qpos[25:] = c*np.cos(b), -s*np.sin(b), c*np.sin(b), s*np.cos(b)
    mj.mj_forward(model, d)

    def noise(bound):
        axis = rng.normal(size=3)
        quat, matrix = np.empty(4), np.empty(9)
        mj.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), rng.uniform(-bound, bound))
        mj.mju_quat2Mat(matrix, quat)
        return matrix.reshape(3, 3)

    palm = d.xmat[1].reshape(3, 3)
    shift = noise_scale*rng.uniform(-.008, .008, 3)
    bias = noise(.05*noise_scale)
    pos = (d.qpos[22:25] - d.xpos[1]) @ palm + shift + rng.uniform(-.002, .002, 3)
    axis = d.xmat[-1].reshape(3, 3)[:, 0]
    direction = noise(.015) @ bias @ (axis @ palm)
    return d, [*(np.tanh(4 * pos) / 4), *direction]


def cases(split, seed, assets, trials):
    # Development uses [2M, 3M+8), disjoint from training and validation.
    start = (1 << 32) + seed * 2048 if split == "holdout" else 2_000_000 + seed % 1_000_000
    for group in (GROUPS if split == "holdout" else GROUPS[:1]):
        model = plant(assets / "scene.npz", group)[0]
        for i in range(trials if split == "holdout" else 8):
            _, eye = release(model, start+i, 2. if group == "camera-noise" else 1.)
            yield group, eye, (start+i, group)


def simulate(job):
    scene, (seed, group), table = job
    m, static, dynamic, speed = plant(scene, group)
    m.dof_frictionloss[:22] = static
    d, _ = release(m, seed)
    pen, = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    radius, half = m.geom_size[pen, :2]
    substeps = round(.02 / m.opt.timestep)
    dx, dy = d.xmat[-1, 0], d.xmat[-1, 3]
    net, winding, touched, failure = 0., 0., False, None
    friction_gap = static - dynamic
    for step in range(3000 * substeps):
        if step % substeps == 0:
            d.ctrl[::2] = table[(step // substeps) % len(table)]
        m.dof_frictionloss[:22] = dynamic + friction_gap * np.exp(-(d.qvel[:22] / speed)**2)
        mj.mj_step(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            failure = "physics"
            break
        if not touched and d.ncon:
            contacts = d.contact
            hands = (m.geom_bodyid[contacts.geom] != 0).all(axis=1)
            touched = bool((hands & (contacts.geom == pen).any(axis=1) & (contacts.dist <= 0)).any())
        w, x, y, z = d.qpos[25:]
        ax, ay, az = 1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)
        bottom = d.qpos[24] - radius * math.sqrt(max(0, 1-az*az)) - half * abs(az)
        if bottom <= 0:
            failure = "dropped" if touched else "missed"
            break
        cross = dx*ay - dy*ax
        net += cross
        winding += math.atan2(cross, dx*ax + dy*ay)
        dx, dy = ax, ay
    turns = abs(net) / math.tau
    # A tilting rod can rack up projected area while rocking back and forth.
    # Require actual azimuth winding in the same direction as the projected score.
    if failure is None and not rotation_passes(touched, net, winding):
        failure = "insufficient turns"
    return dict(seed=seed, group=group, turns=round(float(turns), 3), failure=failure,
                winding=round(abs(winding)/math.tau, 3), touched=touched, seconds=(step+1) * m.opt.timestep)


def rotation_passes(touched, net, winding):
    return (touched and math.isfinite(net) and math.isfinite(winding)
            and min(abs(net), abs(winding)) >= 10*math.tau and winding*net > 0)


def batch_loss(cases, predictions, assets):
    jobs = []
    for (_, _, target), plan in zip(cases, predictions, strict=True):
        if (not isinstance(plan, list) or not 1 <= len(plan) <= 64
                or any(not isinstance(row, list) or len(row) != 22 for row in plan)
                or any(type(v) not in (int, float) or not -4 <= v <= 4 for row in plan for v in row)):
            raise ValueError("expected 1..64 ticks of 22 finite joint targets")
        jobs.append((assets / "scene.npz", target, plan))
    with ProcessPoolExecutor(max_workers=4) as pool:
        details = list(pool.map(simulate, jobs))
    return [int(r["failure"] is not None) for r in details], details


def random_drive(rng):
    """Sample a traveling flexion wave and per-joint harmonic perturbations."""
    coeff = np.zeros((5, 22))
    curl, amplitude = rng.uniform(.15, .85, 2)
    bend = rng.uniform(.1, .8)
    start, lag = rng.uniform(-math.pi, math.pi, 2)
    flex_lag = rng.uniform(-math.pi/2, math.pi/2)
    spread = rng.uniform(-.16, .16)
    # Index to little finger, accounting for the reversed base joint on the little finger.
    for finger, (j, sign) in enumerate(((0, 1), (9, 1), (13, 1), (5, -1))):
        a = start + finger*lag
        coeff[0, j:j+4] = (sign*curl, spread*(1.5-finger), -bend, -.7*bend)
        coeff[1:3, j] = sign*amplitude*np.array([math.sin(a), math.cos(a)])
        coeff[1:3, j+2] = -.8*amplitude*np.array([math.sin(a+flex_lag), math.cos(a+flex_lag)])
        coeff[1:3, j+3] = .5*coeff[1:3, j+2]
    coeff[0, 17:] = rng.uniform([-.95, -1, -.1, -1, -.7], [0, 0, .9, 0, 0])
    coeff[1:3, 17:] = rng.normal(0, .35, (2, 5))
    coeff[3:] = rng.normal(0, .13, (2, 22))
    return coeff, int(rng.integers(20, 46))


def gesture(drive, limits):
    coeff, period = drive
    t = math.tau * np.arange(period) / period
    basis = np.column_stack([np.ones(period), np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t)])
    return np.clip(basis @ coeff, *limits.T).round(6)


def probe(job):
    """Short development rollout. Its dense objective never determines a holdout pass."""
    scene, table, seed, ticks = job
    m, static, dynamic, speed = plant(scene, GROUPS[0])
    friction = m.dof_frictionloss[:22]
    friction[:] = static
    d, _ = release(m, seed)
    gap = static - dynamic
    prev = complex(d.xmat[-1, 0], d.xmat[-1, 3])
    net = angle = center = late = 0.
    survived = 0
    for tick in range(ticks):
        d.ctrl[::2] = table[tick % len(table)]
        for _ in range(4):
            friction[:] = dynamic + gap * np.exp(-(d.qvel[:22]/speed)**2)
            mj.mj_step(m, d)
        px, py, pz, w, x, y, z = d.qpos[22:]
        if pz < .065 or abs(px+.10) > .12 or abs(py) > .12 or d.warning.number.any():
            break
        axis = complex(1-2*(y*y+z*z), 2*(x*y+w*z))
        delta = prev.conjugate()*axis
        prev = axis
        if tick >= 12:
            net += delta.imag
            angle += math.atan2(delta.imag, delta.real)
            distance = ((px+.10)/.05)**2 + (py/.05)**2 + ((pz-.125)/.055)**2
            center += math.exp(-distance)
            if tick >= ticks//2:
                late += delta.imag
            survived += 1
    retained = survived/(ticks-12)
    rotation = min(abs(net), abs(angle)) / math.tau if net*angle > 0 else 0
    sustained = min(rotation, abs(late)/math.tau) if late*net > 0 else 0
    return (retained, center/(ticks-12), rotation, sustained)


def fitness(metrics):
    held, center, turns, sustained = metrics.T
    # Reward rotation only while the pen stays in the working area.
    values = .25*held + .35*center + held*(np.minimum(turns, 2) + sustained)
    return float(values.mean() + .25*values.min())


def learn_support(pool, scene, rng, limits, trace):
    """Learn a stable center for the motion under randomized drops, from scratch."""
    samples = []
    for _ in range(48):
        # Independent random flexion, with a random amount of closure shared across joints.
        span = limits[:, 1] - limits[:, 0]
        neutral = limits.sum(axis=1)*rng.uniform(.04, .42)
        pose = neutral + rng.normal(0, rng.uniform(.02, .2), 22)*span
        samples.append(np.clip(pose, *limits.T).round(6)[None, :])
    for count, ticks in [(5, 90), (12, 260)]:
        seeds = rng.choice(100000, size=count, replace=False) + 1_900_000
        jobs = [(scene, plan, int(s), ticks) for plan in samples for s in seeds]
        data = np.array(list(pool.map(probe, jobs))).reshape(len(samples), count, 4)
        values = data[:, :, 0] + .25 * data[:, :, 1]
        scores = values.mean(axis=1) + .5*values.min(axis=1)
        ranking = np.argsort(-scores, kind="stable")
        samples = [samples[i] for i in ranking[:6]]
        trace.write(json.dumps(dict(stage="support", seeds=seeds.tolist(), ticks=ticks,
                                    scores=scores.tolist(), best=samples[0].tolist())) + "\n")
        trace.flush()
    return samples[0][0]


def distinct_indices(plans, order, count):
    """Two different coefficient sets can produce the same clipped gesture."""
    seen = set()
    selected = []
    for i in order:
        key = plans[i].tolist()
        signature = tuple(map(tuple, key))  # Treat +0 and -0 as the same joint target.
        if signature not in seen:
            seen.add(signature)
            selected.append(int(i))
            if len(selected) == count:
                return selected
    raise ValueError("Population collapsed to too few distinct gestures")


def evolution(scene, seed, generations, trace):
    rng = np.random.default_rng(seed)
    limits = plant(scene, GROUPS[0])[0].jnt_range[:22]
    elite = []
    checkpoints = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        support = learn_support(pool, scene, rng, limits, trace)
        for g in range(generations):
            started = time.monotonic()
            population = list(elite)
            while len(population) < 32:
                if not elite or rng.random() < .15:
                    population.append(random_drive(rng))
                    continue
                coeff, period = elite[int(rng.integers(len(elite)))]
                step = rng.uniform(.01, .26) * (limits[:, 1] - limits[:, 0])
                delta = rng.normal(size=coeff.shape) * step
                delta *= rng.random(coeff.shape) < rng.uniform(.1, .9)
                if rng.random() < .25:
                    period = int(np.clip(period+rng.integers(-3, 4), 18, 52))
                population.append((coeff + delta, period))
            ticks = 60 if g < generations//3 else (105 if g < 2*generations//3 else 160)
            seeds = rng.choice(1_000_000, size=3, replace=False).tolist()
            plans = [gesture(p, limits) for p in population]
            jobs = [(scene, plan, s, ticks) for plan in plans for s in seeds]
            metrics = np.array(list(pool.map(probe, jobs, chunksize=2))).reshape(len(plans), len(seeds), 4)
            scores = [fitness(row) for row in metrics]
            indices = np.argsort(-np.array(scores), kind="stable")
            stable = np.argmax(metrics[:, :, 0].mean(1) + metrics[:, :, 1].mean(1))
            best = indices[0]
            survivors = distinct_indices(plans, [best, stable, *indices], 6)
            elite = [population[i] for i in survivors]
            trace.write(json.dumps(dict(generation=g, seeds=seeds, ticks=ticks, scores=scores,
                                        best=plans[best].tolist(), metrics=metrics[best].tolist(),
                                        seconds=time.monotonic()-started)) + "\n")
            trace.flush()
            if g % 5 == 0:
                print(f"Generation {g+1}: {scores[best]:.3f}", file=sys.stderr, flush=True)
            if g+1 in (generations//2, generations):
                combined = checkpoints + plans
                order = [*range(len(checkpoints)), *(len(checkpoints)+i for i in survivors),
                         *(len(checkpoints)+i for i in indices)]
                selected = distinct_indices(combined, order, len(checkpoints)+4)
                checkpoints = [combined[i] for i in selected]
        # Rank on fresh screening seeds before paying for full-length development runs.
        seeds = rng.choice(500000, size=8, replace=False) + 1_000_000
        jobs = [(scene, plan, int(s), 300) for plan in checkpoints for s in seeds]
        metrics = np.array(list(pool.map(probe, jobs))).reshape(len(checkpoints), 8, 4)
        order = sorted(range(len(checkpoints)), key=lambda i: -fitness(metrics[i]))
        trace.write(json.dumps(dict(stage="screen", seeds=seeds.tolist(), ticks=300,
                                    metrics=metrics.tolist(), order=order)) + "\n")
        # Learn a decision stump from one observation, on a separate release bank.
        seeds = rng.choice(400000, size=32, replace=False) + 1_500_000
        eyes = np.array([release(plant(scene, GROUPS[0])[0], int(s))[1] for s in seeds])
        shortlist = [checkpoints[i] for i in order[:4]]
        jobs = [(scene, plan, int(s), 200) for plan in shortlist for s in seeds]
        data = np.array(list(pool.map(probe, jobs))).reshape(4, len(seeds), 4)
        feature, threshold, left, right = fit_branch(eyes, data)
        trace.write(json.dumps(dict(stage="branch", seeds=seeds.tolist(), ticks=200,
                                    feature=feature, threshold=threshold, choices=[left, right],
                                    metrics=data.tolist())) + "\n")
        # Test residual gestures around the best support over longer trials.
        variants = []
        for plan in shortlist:
            motion = plan - plan.mean(axis=0)
            for gain in (.1, .25, .5):
                variants.append(np.clip(support + gain*motion, *limits.T).round(6))
        seeds = rng.choice(500000, size=8, replace=False) + 3_500_000
        jobs = [(scene, plan, int(s), 400) for plan in variants for s in seeds]
        data = np.array(list(pool.map(probe, jobs))).reshape(len(variants), len(seeds), 4)
        scores = [fitness(row) + row[:, 0].mean() + row[:, 0].min() for row in data]
        best = int(np.argmax(scores))
        trace.write(json.dumps(dict(stage="residual", seeds=seeds.tolist(), ticks=400,
                                    scores=scores, selected=best)) + "\n")
        return shortlist, (feature, threshold, left, right), variants[best]


def fit_branch(eyes, data):
    # Minimise reliance on isolated lucky drops by requiring at least a quarter per leaf.
    alternatives = []
    for column in range(eyes.shape[1]):
        for cut in np.quantile(eyes[:, column], [.25, .5, .75]):
            mask = eyes[:, column] > cut
            if min(mask.sum(), (~mask).sum()) < len(mask)/4:
                continue
            for a in range(len(data)):
                for b in range(len(data)):
                    if a != b:
                        score = fitness(np.where(mask[:, None], data[b], data[a]))
                        alternatives.append((score, column, float(cut), a, b))
    return max(alternatives)[1:] if alternatives else (0, 0., 0, 0)


def search(exp, assets, trial, generations=36):
    with (exp.root / "evolution.jsonl").open("x") as trace:
        plans, branch, residual = evolution(assets / "scene.npz", exp.cfg["seed"], generations, trace)
        feature, threshold, left, right = branch
    rows = [trial(exp, policy(plan), f"evolved drive {i+1}, period={len(plan)}", 0)
            for i, plan in enumerate(plans[:2])]
    source = policy(plans[left], (feature, threshold, plans[right]))
    rows.append(trial(exp, source, f"learned observation branch on input {feature}", 0))

    rows.append(trial(exp, policy(residual), "motion around independently learned support", 0))

    def rank(row):
        partial = sum((ep["seconds"]/60) * (.15 + min(ep["turns"], ep["winding"], 10))
                      for ep in row["episodes"] if ep["touched"])
        retained = sum(ep["failure"] in (None, "insufficient turns") for ep in row["episodes"])
        return row["mean"], -retained, -partial
    return min(rows, key=rank)["id"]
