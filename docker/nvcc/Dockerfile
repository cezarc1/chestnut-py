# The CUDA compiler NVIDIA compute builds its kernels with (chestnut_runtime/nv_kernels.py).
# Ubuntu 22.04 and NVIDIA's cuda-nvcc-12-8, about 640 MB. No GPU is needed to compile.
# Build it once, from the repository's root:
#   docker build -t chestnut-nvcc:12.8 docker/nvcc
# Kernels then compile with `docker run --rm --network none`; the result is cached on disk.
FROM ubuntu:22.04
# NVIDIA's package repository is per architecture: sbsa for arm64 (Apple silicon), x86_64 for amd64.
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates && \
  arch="$(dpkg --print-architecture | sed -e 's/arm64/sbsa/' -e 's/amd64/x86_64/')" && \
  wget "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/${arch}/cuda-keyring_1.1-1_all.deb" && \
  dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && \
  apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-12-8 && \
  rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
