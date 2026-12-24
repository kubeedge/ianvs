# Sandbox image for the pcb-aoi example (see sandbox.yaml next to this file). The sandbox
# cannot build it from the example's files, because of the FPN_TensorFlow wheel the
# example's model needs (resources/algorithms):
# - its dependencies install only on Python 3.6: it pins dataclasses~=0.8, which exists
#   only for Python 3.6, and tensorflow~=1.14.0, which has no wheels after Python 3.7.
#   This image installs it without them, on Python 3.7, with TensorFlow 1.14 and the
#   protobuf 3 and older numpy it needs;
# - its modules import each other as top-level packages (`from libs...`), so its folder
#   must be on PYTHONPATH, which a built image does not set.
# Build it from the Ianvs root:
#   docker build -f tests/simulation/pcb_aoi/Dockerfile -t ianvs-sandbox-pcb-aoi:tf1.14 .
FROM python:3.7-slim
WORKDIR /opt/ianvs
COPY requirements.txt /opt/ianvs/
COPY resources/third_party /opt/ianvs/resources/third_party
COPY resources/algorithms/FPN_TensorFlow-0.1-py3-none-any.whl /opt/ianvs/wheels/
# only the newest Sedna wheel, as in the built image: pip cannot install two versions.
# OpenCV headless, as the slim image has no libGL, and under 4.0 like examples/pcb-aoi
RUN pip install --no-cache-dir "$(ls resources/third_party/sedna-*.whl | sort -V | tail -n 1)" \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir tensorflow==1.14.0 protobuf==3.20.3 numpy==1.19.5 \
        opencv-python-headless==3.4.18.65 "Pillow~=8.1.1" \
    && pip install --no-cache-dir --no-deps wheels/FPN_TensorFlow-0.1-py3-none-any.whl
COPY core /opt/ianvs/core
ENV PYTHONPATH=/opt/ianvs:/usr/local/lib/python3.7/site-packages/FPN_TensorFlow
