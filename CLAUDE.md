# CLAUDE.md

## What this is

DiffStir (IROS 2024, "Differentiable Fluid Physics Parameter Identification By
Stirring and For Stirring"). A differentiable 3D MLS-MPM simulator in Taichi of
a rod (operator) stirring a non-Newtonian liquid in a cylindrical cup. The
recorded rod trajectory (`data/traj.npy`, 8000 x 3, 1 kHz) drives the rod; the
simulated reaction force on the rod is compared with the measured force
(`data/force.npy`, 8000) and the constitutive parameters are fitted by
gradient descent through the simulation (`ti.ad.Tape`) for three viscosity
models (Carreau, Cross, Herschel-Bulkley); the model with the lowest loss is
selected.

No neural networks: the "learning" is physical-parameter optimisation.

## Layout

- `main.py` - loops over the 3 models, `parameters_fitting(35)`, writes
  `output/parameters_and_losses_result.json`, then re-simulates the best model,
  saves `output/force_profile_{x,z}.npy` and waits for `input()` before an
  Open3D animation (interactive).
- `src/simulator/initialization.py` - runs at import: `ti.init(arch=ti.cuda,
  device_memory_GB=20.3)`, reads `config/arguments.json`, samples liquid / cup /
  rod particles (unseeded `np.random`), allocates all per-step fields
  (`max_steps = len(traj)`), i.e. memory scales with steps x particles.
- `src/simulator/simulation_functions.py` - P2G (with the 3 viscosity models
  selected by `model_index`), grid boundary op, G2P, custom SVD backward,
  `compute_loss` (|Fx_sim - F_measured| averaged over steps), `forward` /
  `backward` (grad_replaced).
- `src/gradient_descent_module.py` - per-parameter step-size heuristics and
  `parameters_fitting(epochs)` (only the first clip is fitted: `return` is
  inside the clip loop; clip 0 uses 3 x epochs).
- `src/force_calculation_and_animation_module.py` - re-simulation + Open3D viz.
- `config/constitutive_parameters_config.npy` - (3,3,4) int64 of all ones
  (initial value, lower, upper bound per model/parameter): a placeholder.

## Known issues in the released code

- `eta = 0` in `p2g` makes `eta` an i32 Taichi local: viscosity is truncated to
  an integer and all parameter gradients are exactly zero (Taichi warns
  "Local store may lose precision: i32 <- f32").
- `operator_forces_seq` (the loss target) is never filled for the first clip,
  so the loss target is zero.
- `config/constitutive_parameters_config.npy` is all ones (lower == upper);
  `main.py` assigns `constitutive_parameters[i]` inside a `j` loop.
- `single_parameter_fitting1` compares the f32 parameter with python-float
  bounds; once a parameter is clamped to e.g. f32(0.01) < 0.01 its
  `while ...: lr *= 0.5` loop never ends (demo uses f32-exact bounds).
- Uses the `vec(i)` component call syntax removed after Taichi 1.2 -> pin
  `taichi==1.2.1`.
- Measured force magnitudes (~1e-3..2e-2) are ~3 orders below the simulated
  rod force (~2 N); units/scale of `force.npy` are undocumented.

## Docker

```
docker build --progress=plain -t osrr/denzelzheng__diffstir:demo .
docker run --rm --gpus all --cpus=3 --name osrr_diffstir -v $PWD/out:/out osrr/denzelzheng__diffstir:demo
```

`docker/demo/run_demo.py` copies the repo to `/tmp/work`, cuts the data to a
window (`DEMO_START`=2000, `DEMO_FRAMES`=600), uses `DEMO_PARTICLES`=3000
liquid particles, 4 GB Taichi pool, patches `eta = 0.0` (`DEMO_FIX_ETA=1`),
fills the force target and sets explicit initial values / bounds; then
(1) runs upstream `parameters_fitting(DEMO_EPOCHS)` for the 3 models on the
measured force and selects the best by loss, and (2) a synthetic check:
force generated with Carreau eta0=300, eta0 recovered from 60 by Adam on
log(eta0) through the differentiable simulator. Prints `[demo] RESULT: PASS`
if all losses are finite and eta0 is recovered within 15 %.
CPU path: `-e DEMO_ARCH=cpu` (slow). Full upstream `python main.py` needs a
GPU with >= 21 GB free and an interactive terminal.
