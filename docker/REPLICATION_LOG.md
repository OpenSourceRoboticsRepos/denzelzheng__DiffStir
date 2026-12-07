---
venue: IROS
year: 2024
repo: denzelzheng__DiffStir
url: https://github.com/denzelzheng/DiffStir
commit: c57adb9
paper: Differentiable Fluid Physics Parameter Identification By Stirring and For Stirring
languages: Python (Taichi)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/demo/run_demo.py
base_image: python:3.10-slim
gpu_required: optional
data: bundled (data/traj.npy rod trajectory + data/force.npy measured force, 8000 samples)
demo: "reduced, headless run of the upstream differentiable MPM: gradient-based fitting of Carreau/Cross/Herschel-Bulkley parameters on a window of the measured force + synthetic eta0 recovery check"
run_command: docker build --progress=plain -t osrr/denzelzheng__diffstir:demo . && docker run --rm --gpus all --cpus=3 --name osrr_diffstir -v $PWD/out:/out osrr/denzelzheng__diffstir:demo
result: partial
result_detail: "Diff. MPM + Tape gradients run on GPU (6500 particles, 2000 steps); synthetic Carreau eta0 recovered 317 vs 300 (5.7%), loss 0.457->0.011; real-force fit not meaningful (sim force ~1 N vs measured ~0.008); needed 2 code bug fixes"
fixes: pin taichi 1.2.1 (old vec(i) syntax); patch eta = 0 -> 0.0 in working copy (i32 local zeroed all gradients); fill loss target operator_forces_seq (never set upstream); replace all-ones placeholder parameter config with explicit init/bounds; f32-exact bounds to avoid infinite lr-halving loop; data window + fewer steps/particles; skip input()/Open3D viz
image_size: 2.1 GB
build_minutes: 2
work_minutes: 50
date: "2026-12-07"
---

## Summary

DiffStir is a differentiable 3D MLS-MPM simulator (Taichi, CUDA) of a rod stirring a
non-Newtonian liquid in a cup. The recorded rod trajectory drives the rod; the simulated
reaction force is compared with the measured force, and the parameters of three viscosity
models (Carreau, Cross, Herschel-Bulkley) are fitted by gradient descent through the
simulation (`ti.ad.Tape`), selecting the model with the lowest loss. There are no neural
networks; the optimisation is over physical parameters.

The released code (one commit, "Code refactoring") does not work as shipped. It needs
Taichi <= 1.2, and the viscosity local `eta = 0` is an integer. That makes every parameter
gradient exactly zero. The loss target is never filled, the parameter config is an all-ones
placeholder, and the bound check can loop forever. After working-copy fixes inside Docker
(upstream files untouched), the differentiable pipeline runs on the GPU. It recovers a known
viscosity from a synthetic force signal (5.7 % error). Fitting the real measured force does
not give meaningful parameters: the simulated force is about 100x larger than the recorded
one, whose units are undocumented. No paper-table values could be reproduced, so the result
is `partial`.

## Repository

- `main.py`: for each of the 3 models, `parameters_fitting(35)` (clip 0 uses 3x epochs, and
  only the first clip is fitted because `return` sits inside the clip loop). It writes
  `output/parameters_and_losses_result.json`, re-simulates the best model, saves
  `output/force_profile_{x,z}.npy`, then waits on `input()` and opens an Open3D window.
- `src/simulator/initialization.py`: runs at import. It calls
  `ti.init(arch=ti.cuda, device_memory_GB=20.3)`, samples particles with unseeded
  `np.random`, and allocates per-step fields for all 8000 steps (hence the ~20 GB requirement).
- `src/simulator/simulation_functions.py`: P2G with the 3 viscosity models, grid op, G2P,
  custom SVD gradient, and `compute_loss` (mean |Fx_sim - F_measured|).
- `src/gradient_descent_module.py`: heuristic per-parameter learning rates and bounds.
- Data: `data/traj.npy` (8000x3, circular rod path of radius 3 cm at about 5.7 cm/s, 1 kHz) and
  `data/force.npy` (8000 values, 0 to 0.0235, zero for the first 977 samples).

## Steps

1. Read the code. Upstream has no Dockerfile or requirements file (`.idea` points to an
   anaconda interpreter). I wrote a `Dockerfile` based on `python:3.10-slim` with numpy 1.26.4,
   taichi, open3d 0.18 (needed only because it is imported) and matplotlib. No CUDA toolkit is
   needed because Taichi JITs through the driver.
2. With taichi 1.7.3, compilation fails:
   `w[i](0) ... TypeError: 'Expr' object is not callable`. I tested 1.0.4, 1.1.3, 1.2.1, 1.4.1
   and 1.5.0 on CPU: the `vec(i)` call syntax works up to 1.2.1, which also has
   `ti.ad.Tape`/`grad_replaced`. Pinned `taichi==1.2.1`.
3. I wrote `docker/demo/run_demo.py`. It copies the repo to `/tmp/work`, cuts traj/force to a
   window (default steps 2000 to 2600, because the force log is zero before about 977), sets
   the particle count, and uses sed on the copy to set the device pool (4 GB) and arch. It
   seeds `np.random`, fills `operator_forces_seq` with the measured force (upstream never does
   this for clip 0, so its target is 0), and sets explicit initial values and bounds per model.
   This replaces `config/constitutive_parameters_config.npy`, which is a (3,3,4) int64 array of
   ones, i.e. lower bound == upper bound. `main.py` also assigns `constitutive_parameters[i]`
   inside a `j` loop.
4. First run (100 steps): Taichi warned `Local store may lose precision: i32 <- f32` at
   `eta = ...`. In the synthetic check, `dL/dlog(eta0)=0` at every iteration, and stage 1
   parameters never moved. Cause: `eta = 0` declares an i32 local, so viscosity is truncated
   to an integer and all gradients vanish. The demo now patches the copy with
   `eta = 0` -> `eta = 0.0` (`DEMO_FIX_ETA=1`; set it to 0 to reproduce the bug). Gradients
   are then non-zero and the synthetic eta0 converges.
5. The first full run (1000 steps) hung at 100 % CPU. In `single_parameter_fitting1`, once
   `eta_inf` is clamped to f32(0.01) = 0.0099999998 < 0.01 (a python float), the
   `while ...: lr *= 0.5` loop never ends. I changed the bounds to values exactly
   representable in f32 (2^-7, 0.125, 128, 2048, ...) and stopped the container.
6. Default run (3000 particles, grid 71, 600 steps, 4 epochs, so 12 per model; 15 synthetic
   iterations): 64 s, PASS. Larger run closer to upstream (6500 particles as upstream, grid
   71, 2000 steps, 10 epochs so 30 per model, 20 synthetic iterations, 10 GB pool): 235 s,
   PASS. GPU peaked at 59 C and 264 W with 10.9 GB in use. Host load average was about 1.0
   during both runs. GPU was checked to be free before each run.

## Result

Larger run (`DEMO_PARTICLES=6500 DEMO_FRAMES=2000 DEMO_EPOCHS=10 DEMO_SYN_ITERS=20 DEMO_MEM_GB=10`):

```
[demo] frames=2000 (start 2000) particles=6500 grid=71 epochs=10 arch=cuda mem=10GB fix_eta=True
[demo] stage1 Carreau           loss=1.05719 params=['8.406', '0.008069', '0.1472', '120'] (90s)
[demo] stage1 Cross             loss=1.05611 params=['9.072', '0.007814', '2.608', '98.7'] (53s)
[demo] stage1 Herschel-Bulkley  loss=1.07261 params=['1.935', '0.2242', '0.1473', '1'] (53s)
[demo] stage1 best model by loss: Cross
[demo] stage1 mean |measured force| in window = 0.00800169
[demo] stage2 synthetic target: Carreau eta0=300.0, mean |Fx|=1.833 N
[demo] stage2 iter  0 eta0=  60.000 loss=0.45657 dL/dlog(eta0)=-0.2433
[demo] stage2 iter  5 eta0= 270.705 loss=0.025579 dL/dlog(eta0)=-0.3859
[demo] stage2 iter 16 eta0= 317.198 loss=0.011026 dL/dlog(eta0)=0.3264
[demo] stage2 recovered eta0=317.20 (true 300.0, start 60.0) rel.err=5.7%; loss 0.4566 -> 0.01103
[demo] total 235s; results in /out
[demo] RESULT: PASS
```

Stage 1 loss went from 1.389 (first epoch, Carreau) to 1.057, and from 1.155 to 1.073 for HB.
Default run (600 steps, 3000 particles) gave: Cross best (loss 1.549, against Carreau 1.555
and HB 1.558), synthetic eta0 recovered 269.9 vs 300 (10 % error), loss 0.616 -> 0.038,
RESULT: PASS, 64 s.

Comparison with the paper: the paper's identified parameters and losses are not in the
repository, and the stage-1 fit cannot be compared meaningfully. The simulated rod force
(about 1-2 N) is two orders of magnitude above the recorded force (mean 0.008 in the window).
The optimiser can only push viscosities toward their lower bounds, and the loss stays close
to the mean simulated |Fx|. The released data or code is missing a scale or offset step, or
a different force definition.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/denzelzheng__DiffStir.git
cd denzelzheng__DiffStir
docker build --progress=plain -t osrr/denzelzheng__diffstir:demo .
mkdir -p out
docker run --rm --gpus all --cpus=3 --name osrr_diffstir -v $PWD/out:/out osrr/denzelzheng__diffstir:demo
# larger run (~4 min on RTX 3090, ~11 GB GPU memory):
docker run --rm --gpus all --cpus=3 --name osrr_diffstir -v $PWD/out:/out \
  -e DEMO_PARTICLES=6500 -e DEMO_FRAMES=2000 -e DEMO_EPOCHS=10 -e DEMO_SYN_ITERS=20 -e DEMO_MEM_GB=10 \
  osrr/denzelzheng__diffstir:demo
# CPU-only (slow): add -e DEMO_ARCH=cpu -e DEMO_FRAMES=100 and drop --gpus
```

Outputs go to `out/`: `parameters_and_losses_result.json`, `force_profile_x.npy` (best
model) and `measured_force_window.npy`.

## Limitations / notes

- Reductions compared with upstream `main.py`: 600 steps (default) or 2000 steps instead of
  8000; 3000 or 6500 liquid particles (upstream: 6500); 12 or 30 epochs per model instead of
  105 (35x3); Taichi pool 4 or 10 GB instead of 20.3 GB. The window starts at step 2000 and
  the fluid starts at rest there. The Open3D animation and `input()` prompt are skipped.
- Four upstream bugs were worked around in the working copy or demo settings, without
  editing tracked files: the integer `eta`, the empty loss target, the placeholder parameter
  config, and the infinite loop at the f32/float64 bound. Without the `eta` fix the method
  produces zero gradients.
- Upstream `python main.py` was not run, for three reasons: it needs a GPU with more than
  21 GB free, it is interactive, and with the shipped config it would not optimise anything.
- A CPU path exists (`DEMO_ARCH=cpu`) but was not timed.
- The synthetic check uses a simple Adam on log(eta0) written for the demo, not the upstream
  step heuristic. Upstream `parameters_fitting` is exercised in stage 1.
