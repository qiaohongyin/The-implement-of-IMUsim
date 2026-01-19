# -- Main Stage --
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1
LABEL maintener.name="Yukihiro Kadono" \
      maintener.emal="kadono.yukihiro@ist.osaka-u.ac.jp"

# -- Install Packages --
USER root
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    build-essential \
    iputils-ping \
    iproute2 \
    sudo \
    vim \
    nfs-common cifs-utils rpcbind && \
    curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python3 get-pip.py && \
    rm get-pip.py

RUN apt-get install -y tzdata && \
    ln -sf /usr/share/zoneinfo/Asia/Tokyo /etc/localtime
ENV TZ=Asia/Tokyo

# -- Add User (ID: kadono, PW: kadono) --
ARG USERNAME=kadono
ARG GROUPNAME=kadono
ARG UID=1026
ARG GID=1026
ENV HOME /home/${USERNAME}
ENV SHELL /bin/bash
RUN groupadd -g ${GID} ${GROUPNAME} \
    && useradd -m -s /bin/bash -u ${UID} -g ${GID} ${USERNAME} \
    && gpasswd -a ${USERNAME} sudo \
    && echo "${USERNAME}:kadono" | chpasswd
USER ${USERNAME}
WORKDIR /home/kadono
ENV HARDS_LOG_LEVEL DEBUG
ENV PATH ${PATH}:/home/kadono/.local/bin

# -- Use `sudo` without Password. --
USER root
COPY ./docker/sudoers /root/sudoers
RUN apt-get install -y sudo \
    && cp -f /root/sudoers /etc/sudoers \
    && usermod -aG sudo ${USERNAME}

# -- Setup Directories --
USER ${USERNAME}
WORKDIR ${HOME}
VOLUME /volumes/cafe-storage

# -- NAS Settings --
COPY ./docker/fstab /etc/

# -- Python Setting with UV --
RUN pip install --upgrade pip && \
    pip install uv

RUN echo 'alias python=python3' >> ~/.bashrc && \
    echo 'alias uv="uv"' >> ~/.bashrc

# Set UV cache location for user
ENV UV_CACHE_DIR=/home/${USERNAME}/.cache/uv \
    UV_LINK_MODE=copy
RUN mkdir -p ${UV_CACHE_DIR}

CMD [ "bash" ]
