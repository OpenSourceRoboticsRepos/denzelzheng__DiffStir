#!/usr/bin/env python3
"""Headless, reduced DiffStir demo (replication helper, not upstream code).

Upstream main.py simulates/differentiates the full 8000-step recording with a
20.3 GB Taichi device pool, then waits for input() and opens an Open3D window.
This script reuses the upstream simulator modules unchanged in behaviour but:

  * works on a copy of the repo in /tmp/work with
      - data/traj.npy, data/force.npy cut to a window of DEMO_FRAMES steps
        starting at DEMO_START (the force log is all zeros for the first
        ~977 samples, so the default window starts at 2000),
      - config/arguments.json with DEMO_PARTICLES liquid particles / DEMO_GRID,
      - src/simulator/initialization.py with arch / device_memory_GB taken
        from DEMO_ARCH / DEMO_MEM_GB (sed on the copy only);
  * fills operator_forces_seq with the measured force (upstream never does this
    for the first clip, so its loss target would be zero);
  * replaces config/constitutive_parameters_config.npy (an all-ones int
    placeholder, i.e. lower bound == upper bound) by explicit initial values
    and bounds per model (see MODELS below);
  * stage 1: upstream parameters_fitting() for the 3 constitutive models
    (Carreau, Cross, Herschel-Bulkley) on the measured force, selection of
    the best model by loss (what main.py does), json written to /out;
  * stage 2: synthetic identifiability check - force generated with the
    Carreau model at a known eta0, eta0 perturbed, recovered by gradient
    descent through the differentiable simulator (ti.ad.Tape).
Prints "[demo] RESULT: PASS|FAIL".
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

SRC = os.environ.get("DIFFSTIR_SRC", "/opt/DiffStir")
WORK = "/tmp/work"
OUT = os.environ.get("DEMO_OUT", "/out")
FRAMES = int(os.environ.get("DEMO_FRAMES", "600"))
START = int(os.environ.get("DEMO_START", "2000"))
PARTICLES = int(os.environ.get("DEMO_PARTICLES", "3000"))
GRID = int(os.environ.get("DEMO_GRID", "71"))
EPOCHS = int(os.environ.get("DEMO_EPOCHS", "4"))
SYN_ITERS = int(os.environ.get("DEMO_SYN_ITERS", "15"))
ARCH = os.environ.get("DEMO_ARCH", "cuda")
MEM_GB = os.environ.get("DEMO_MEM_GB", "4")
FIX_ETA = os.environ.get("DEMO_FIX_ETA", "1") == "1"
SEED = int(os.environ.get("DEMO_SEED", "0"))

# (initial value, lower bound, upper bound) per parameter slot, per model.
# Carreau / Cross: eta0, eta_inf, n, lambda ; HB: K, tau_y, n, (unused)
# Bounds are exactly representable in float32: upstream compares the f32
# parameter with python-float bounds and loops forever (lr *= 0.5) once a
# parameter has been clamped to e.g. f32(0.01) < 0.01.
MODELS = [
    ("Carreau", [(50.0, 1.0, 2048.0), (1.0, 2**-7, 128.0), (0.5, 0.125, 1.0), (1.0, 2**-7, 128.0)]),
    ("Cross", [(50.0, 1.0, 2048.0), (1.0, 2**-7, 128.0), (1.5, 1.0625, 3.0), (1.0, 2**-7, 128.0)]),
    ("Herschel-Bulkley", [(10.0, 0.125, 2048.0), (1.0, 2**-7, 1024.0), (0.5, 0.125, 1.5), (1.0, 0.5, 2.0)]),
]


def prepare():
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns(".git", ".idea", "docker"))
    traj = np.load(os.path.join(SRC, "data/traj.npy"))
    force = np.load(os.path.join(SRC, "data/force.npy"))
    np.save(os.path.join(WORK, "data/traj.npy"), traj[START:START + FRAMES])
    np.save(os.path.join(WORK, "data/force.npy"), force[START:START + FRAMES])
    with open(os.path.join(SRC, "config/arguments.json")) as fh:
        args = json.load(fh)
    s = args["simulation_setting"]
    s["n_model_particles_generated"] = PARTICLES
    s["n_grid"] = GRID
    s["frames_per_clip"] = FRAMES  # -> one clip of FRAMES-1 steps
    with open(os.path.join(WORK, "config/arguments.json"), "w") as fh:
        json.dump(args, fh, indent=4)
    init = os.path.join(WORK, "src/simulator/initialization.py")
    subprocess.check_call(["sed", "-i",
                           "-e", "s/arch=ti.cuda/arch=ti.%s/" % ARCH,
                           "-e", "s/device_memory_GB=20.3/device_memory_GB=%s/" % MEM_GB,
                           "-e", "s/kernel_profiler=True/kernel_profiler=False/",
                           init])
    if FIX_ETA:
        # upstream declares `eta = 0` (an i32 local in Taichi), so the viscosity
        # is truncated to an integer and d(loss)/d(parameters) is exactly 0.
        subprocess.check_call(["sed", "-i", "s/^        eta = 0$/        eta = 0.0/",
                               os.path.join(WORK, "src/simulator/simulation_functions.py")])
    return force[START:START + FRAMES]


def main():
    os.makedirs(OUT, exist_ok=True)
    print("[demo] frames=%d (start %d) particles=%d grid=%d epochs=%d arch=%s mem=%sGB fix_eta=%s"
          % (FRAMES, START, PARTICLES, GRID, EPOCHS, ARCH, MEM_GB, FIX_ETA))
    measured = prepare()
    np.random.seed(SEED)
    sys.path.insert(0, WORK)
    os.chdir(WORK)
    t0 = time.time()
    import src.gradient_descent_module as gd  # noqa: E402  (runs ti.init + scene setup)
    import taichi as ti

    print("[demo] max_steps=%d n_clips=%d n_particles=%d" % (gd.max_steps, gd.n_clips, gd.n_particles))
    gd.initialize_objects()

    def set_params(model, triples):
        gd.model_index[None] = model
        for j, (v, lo, hi) in enumerate(triples):
            gd.constitutive_parameters[j] = v
            gd.parameters_lower_bound[j] = lo
            gd.parameters_upper_bound[j] = hi

    # ---------------- stage 1: upstream fitting on measured force -----------
    gd.operator_forces_seq.from_numpy(measured.astype(np.float32))
    results = []
    ok1 = True
    for m, (name, triples) in enumerate(MODELS):
        set_params(m, triples)
        ts = time.time()
        params = gd.parameters_fitting(EPOCHS)
        l = float(gd.loss[None])
        results.append({"model": name, "parameters": [float(p) for p in params], "loss": l,
                        "seconds": round(time.time() - ts, 1)})
        print("[demo] stage1 %-17s loss=%.6g params=%s (%.0fs)"
              % (name, l, ["%.4g" % p for p in params], time.time() - ts))
        ok1 &= math.isfinite(l)
    best = min(range(3), key=lambda i: results[i]["loss"])
    print("[demo] stage1 best model by loss: %s" % results[best]["model"])
    mean_meas = float(np.mean(np.abs(measured[:-1])))
    print("[demo] stage1 mean |measured force| in window = %.6g" % mean_meas)

    # simulated force profile of the best model (what force_calculation_and_animation saves)
    set_params(best, [(p, lo, hi) for p, (_, lo, hi) in zip(results[best]["parameters"], MODELS[best][1])])
    gd.initialize_objects()
    gd.loss[None] = 0
    for f in range(gd.max_steps - 1):
        gd.forward(f)
    gd.compute_loss()
    fx = gd.total_operator_dv.to_numpy()[:, 0] * gd.operator_p_vol * gd.operator_density / gd.dt
    np.save(os.path.join(OUT, "force_profile_x.npy"), fx)
    np.save(os.path.join(OUT, "measured_force_window.npy"), measured)

    # ---------------- stage 2: synthetic identifiability ---------------------
    true_eta0, init_eta0 = 300.0, 60.0
    fixed = [(true_eta0, 1.0, 2048.0), (1.0, 2**-7, 128.0), (0.5, 0.125, 1.0), (1.0, 2**-7, 128.0)]
    set_params(0, fixed)
    gd.operator_forces_seq.from_numpy(np.zeros(gd.n_simulation_frames, np.float32))
    gd.initialize_objects()
    gd.loss[None] = 0
    for f in range(gd.max_steps - 1):
        gd.forward(f)
    gd.compute_loss()
    target = gd.total_operator_dv.to_numpy()[:, 0] * gd.operator_p_vol * gd.operator_density / gd.dt
    print("[demo] stage2 synthetic target: Carreau eta0=%.1f, mean |Fx|=%.4g N" % (true_eta0, np.mean(np.abs(target[:-1]))))
    gd.operator_forces_seq.from_numpy(target.astype(np.float32))

    log_eta = math.log(init_eta0)
    lr = 0.3
    m_, v_ = 0.0, 0.0
    hist = []
    for it in range(SYN_ITERS):
        gd.constitutive_parameters[0] = math.exp(log_eta)
        gd.initialize_ti_field()
        with ti.ad.Tape(loss=gd.loss):
            gd.loss[None] = 0
            for f in range(gd.max_steps - 1):
                gd.forward(f)
            gd.compute_loss()
        l = float(gd.loss[None])
        g = float(gd.constitutive_parameters.grad[0]) * math.exp(log_eta)  # d loss / d log eta0
        hist.append((math.exp(log_eta), l, g))
        print("[demo] stage2 iter %2d eta0=%8.3f loss=%.5g dL/dlog(eta0)=%.4g" % (it, math.exp(log_eta), l, g))
        if not math.isfinite(g):
            break
        # Adam on log(eta0)
        m_ = 0.9 * m_ + 0.1 * g
        v_ = 0.999 * v_ + 0.001 * g * g
        mh, vh = m_ / (1 - 0.9 ** (it + 1)), v_ / (1 - 0.999 ** (it + 1))
        log_eta -= lr * mh / (math.sqrt(vh) + 1e-12)
        log_eta = min(max(log_eta, math.log(1.0)), math.log(2000.0))
    best_it = min(range(len(hist)), key=lambda i: hist[i][1])
    rec = hist[best_it][0]
    rel = abs(rec - true_eta0) / true_eta0
    print("[demo] stage2 recovered eta0=%.2f (true %.1f, start %.1f) rel.err=%.1f%%; loss %.4g -> %.4g"
          % (rec, true_eta0, init_eta0, 100 * rel, hist[0][1], hist[best_it][1]))
    ok2 = rel < 0.15 and hist[best_it][1] < 0.2 * hist[0][1]

    summary = {"settings": {"frames": FRAMES, "start": START, "particles": PARTICLES, "grid": GRID,
                            "epochs": EPOCHS, "arch": ARCH, "fix_eta": FIX_ETA},
               "stage1": results, "best_model": results[best]["model"],
               "stage2": {"true_eta0": true_eta0, "init_eta0": init_eta0, "recovered_eta0": rec,
                          "rel_err": rel, "history": hist},
               "total_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "parameters_and_losses_result.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("[demo] total %.0fs; results in %s" % (time.time() - t0, OUT))
    print("[demo] RESULT: %s" % ("PASS" if ok1 and ok2 else "FAIL"))
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    sys.exit(main())
