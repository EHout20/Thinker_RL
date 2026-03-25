# Thinker_RL — Ubuntu 22.04 + Python 3.10. Mount the repo at /work and run bash setup.sh.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3.10-dev \
    python3-pip \
    git \
    build-essential \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Ensure `python3` and `python` point at 3.10 for scripts that call `python3`
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

WORKDIR /work

# Repo is expected via: docker run -v "$PWD":/work ...
# Run: bash setup.sh   then: ./venv/bin/python test_thinker.py
CMD ["/bin/bash"]
