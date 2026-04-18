FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y wget git build-essential liblmdb-dev libffi-dev python3-dev && rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh &&     bash /tmp/miniconda.sh -b -p /opt/conda &&     rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:$PATH

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main &&     conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

RUN conda create -n im2recipe python=3.7 -y
RUN conda run -n im2recipe pip install --upgrade cython pip setuptools wheel cffi
RUN conda run -n im2recipe pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
RUN conda run -n im2recipe pip install lmdb==1.3.0
RUN conda run -n im2recipe pip install Pillow nltk pyarrow --prefer-binary
RUN conda run -n im2recipe pip install mlflow --prefer-binary
RUN conda run -n im2recipe pip install git+https://github.com/iamalbert/pytorch-wordemb.git

WORKDIR /workspace
ENV MLFLOW_TRACKING_URI=http://129.114.108.202:8000/

CMD ["/opt/conda/bin/conda", "run", "--no-capture-output", "-n", "im2recipe", "python", "train.py"]
