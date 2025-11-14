# README!

### --- Description:
#
# This file creates an docker image for kav prediction framework
# Check compatibility for your hardware, i.e GPU (see below)
#

# --- Includes:
#	- Ubuntu 22.04 (with July 2023 updates)
#	- CUDA 12.1.1
#	- CUDNN 8.9.3
#   - TensorRT 8.6.1.6
#	- Pytorch 2.1.0

# --- Define your target gpus compute capability
#   	GTX 1000er		-> 6.1 (pascal)
#   	Titan V 	    -> 7.0 (volta)
#		RTX 2000er	 	-> 7.5 (turing)
#		A100 			-> 8.0 (ampere)
#   	RTX 3000er		-> 8.6 (ampere)
#   	RTX 4000er		-> 8.9 (lovelace)
#   	H100    		-> 9.0 (hopper)

# Define cuda compute capability
ARG TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9"

# Define base image
FROM nvcr.io/nvidia/cuda:11.7.1-cudnn8-devel-ubuntu22.04
RUN echo 'root:root' | chpasswd

# Additional apt installations
ENV DEBIAN_FRONTEND noninteractive
RUN apt-get update && apt-get install -y acl build-essential ca-certificates git wget sudo openssh-server htop nload ffmpeg

# Set ssh daemon to allow root login
RUN sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config
SHELL ["/bin/bash", "--login", "-c"]

# The place for your repositories and data
RUN mkdir -p /workspace/repos && mkdir /workspace/data && mkdir /workspace/myr

# Set workspace path
WORKDIR /workspace/repos

# Copy entrypoint script and additional python packages
COPY entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh
COPY requirements.txt /workspace
#RUN python -m pip install --upgrade pip