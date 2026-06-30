FROM python:3.6-slim-buster

ENV DEBIAN_FRONTEND=noninteractive \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

# Debian Buster is EOL — repos moved to archive.debian.org.
# -o Acquire::Check-Valid-Until=false because archived Release files are expired.
RUN echo "deb http://archive.debian.org/debian buster main" > /etc/apt/sources.list && \
    echo "deb http://archive.debian.org/debian-security buster/updates main" >> /etc/apt/sources.list && \
    apt-get -o Acquire::Check-Valid-Until=false update && \
    apt-get install -y --no-install-recommends \
        libgomp1 libgl1 libglib2.0-0 libsm6 libxrender1 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Build tools compatible with Python 3.6 and old setup.py.
# Do NOT run "pip install --upgrade pip" after this (pip>=22 drops Python 3.6).
RUN pip install --no-cache-dir "pip==21.3.1" "setuptools==57.5.0" "wheel==0.37.1"

# Pinned versions from README + anti-breakage pins for TF1
# (protobuf/h5py/gast). tensorflow = CPU; NEVER tensorflow-gpu.
RUN pip install --no-cache-dir \
        numpy==1.19.1 \
        scipy==1.5.4 \
        pandas==0.25.2 \
        matplotlib==3.3.4 \
        "gym[atari,classic_control]==0.15.3" \
        "protobuf<3.20" \
        "h5py<3.0.0" \
        gast==0.2.2 \
        "opencv-python==4.2.0.34" \
        tensorflow==1.9.0 \
        stable-baselines==2.10.1

WORKDIR /work
CMD ["/bin/bash"]
