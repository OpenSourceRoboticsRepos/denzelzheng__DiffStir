# =============================================================================
# DiffStir (IROS 2024) -- differentiable MLS-MPM (Taichi) fluid parameter
# identification by stirring.  Python 3.10 + taichi 1.2.1 (last release accepting the old vec(i) indexing syntax used upstream) (CUDA backend via the
# host driver; no CUDA toolkit needed) + open3d 0.18 (imported by upstream).
#
# BUILD (from the repo root):
#   docker build --progress=plain -t osrr/denzelzheng__diffstir:demo .
#
# RUN (GPU, default = reduced headless demo, prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --gpus all --cpus=3 --name osrr_diffstir osrr/denzelzheng__diffstir:demo
#   Tunables (env): DEMO_FRAMES (sim steps, default 600), DEMO_PARTICLES (liquid
#   particles, default 3000), DEMO_GRID (default 71), DEMO_EPOCHS (default 4),
#   DEMO_ARCH (cuda|cpu, default cuda), DEMO_MEM_GB (taichi device pool, 4).
#   Results are written to /out (mount -v $PWD/out:/out to keep them).
#   CPU-only path: -e DEMO_ARCH=cpu (slow; use small DEMO_FRAMES).
#   DEMO_FIX_ETA=1 (default) patches the working copy: upstream `eta = 0` is an
#   i32 Taichi local, which truncates viscosity and zeroes all parameter
#   gradients; DEMO_FIX_ETA=0 reproduces the unpatched (zero-gradient) behaviour.
#
# The upstream main.py (full 8000-step clip, 6500 particles, 20.3 GB device
# pool, interactive input() + Open3D window at the end) is NOT the default; it
# can be started with `docker run -it --gpus all ... python main.py` on a
# GPU with >= 21 GB free.  See docker/demo/run_demo.py for what is reduced.
# =============================================================================
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libgomp1 libglib2.0-0 libx11-6 libxext6 libxrender1 libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==1.26.4 taichi==1.2.1 open3d==0.18.0 matplotlib==3.8.4

WORKDIR /opt/DiffStir
COPY . /opt/DiffStir
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
CMD ["python", "/opt/DiffStir/docker/demo/run_demo.py"]
