FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

# BUILD
# docker build . -t cnw --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -f docker/Dockerfile

# RUN
# docker run --rm --gpus=all --shm-size 8G -v $(pwd):/opt/project -ti cnw
# docker run --rm --gpus device=0 --shm-size 8G -v $(pwd):/opt/project -ti cnw
# docker run --rm --gpus '"device=2,3"' --shm-size 8G -v $(pwd):/opt/project -ti cnw
# docker run --rm --shm-size 64G --user "$(id -u):$(id -g)" -v $(pwd):/opt/project --gpus '"device=0,1,2,3"' -v /home/jlaue/checkpoints:/opt/checkpoints -v /home/jlaue/data:/data -ti cnw
# docker run --rm --gpus '"device=0,1,2,3"' --shm-size 64G --user "$(id -u):$(id -g)" -v $(pwd):/opt/project -v /home/hkruse/rescaled_data_julian:/data -ti cnw


# Make RUN commands use `bash --login`:
SHELL ["/bin/bash", "--login", "-c"]

ARG USER_ID
ARG GROUP_ID

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Berlin

# Dependencies
RUN apt-get -y update
RUN apt-get -y upgrade && \
    apt-get -y install texlive-latex-extra texlive-fonts-recommended dvipng cm-super && \
    apt-get -y install tzdata && \
    apt-get -y install git

RUN apt-get -y install python3-pip

RUN pip3 install --upgrade pip

# create user
#RUN addgroup --gid $GROUP_ID user
#RUN adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID user
#USER user

# install all packages
# COPY requirements.txt .
RUN pip3 install pandas==1.4.3 seaborn==0.11.2 matplotlib==3.5.2 "itk>=5.2.1" simpleitk==2.1.1.2 coloredlogs==15.0.1 openpyxl==3.0.10 humanfriendly==10.0 hanging_threads==2.0.5 tensorflow-addons==0.17.1 tabulate==0.8.10 yappi==1.3.5 absl-py==1.1.0 click==8.0.4 medmnist==2.1.0 monai==0.9.0 "pytorch-lightning>=1.6.4" ray==1.13.0 wandb==0.13.7 hyperopt==0.2.7 dataclasses-json==0.5.7 torchio==0.18.79 latex==0.7.0 torch-summary==1.4.5 numba==0.56.0 rich==12.5.1 nibabel==4.0.2 nltk einops peft --extra-index-url https://download.pytorch.org/whl/cu113 torch --user jupyterlab notebook
# RUN git clone https://github.com/StanfordMIMI/Merlin.git
RUN pip3 install transformers==4.44.0
# RUN pip3 install merlin-vlm
RUN pip3 install monai==0.9.0
RUN pip3 install albumentations
RUN pip3 install numpy==1.26.4
RUN pip3 install scipy==1.11.4
RUN pip3 install scikit-learn==1.4.2
RUN pip3 install wandb --upgrade