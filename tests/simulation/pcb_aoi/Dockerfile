# Sandbox image for the pcb-aoi example (see sandbox.yaml next to this file). Build it
# from the Ianvs root:
#   mkdir -p examples/resources/algorithms
#   git show 97faf5c:examples/resources/algorithms/FPN_TensorFlow-0.1-py3-none-any.whl \
#       > examples/resources/algorithms/FPN_TensorFlow-0.1-py3-none-any.whl
#   docker build -f tests/simulation/pcb_aoi/Dockerfile -t ianvs-sandbox-pcb-aoi:tf1.14 .
#
# Same recipe as the image the Simulation Job Administrator builds, plus one thing a
# built image cannot have: FPN_TensorFlow imports its own modules as top-level
# packages (`from libs...`), so its package directory must be on PYTHONPATH.
# TensorFlow 1.14 has no wheels for the default python:3.9, hence python:3.7.
FROM python:3.7-slim
WORKDIR /opt/ianvs
COPY requirements.txt /opt/ianvs/
COPY resources/third_party /opt/ianvs/resources/third_party
COPY tests/simulation/pcb_aoi/requirements.txt /opt/ianvs/requirements-pcb-aoi.txt
COPY examples/resources/algorithms/FPN_TensorFlow-0.1-py3-none-any.whl /opt/ianvs/wheels/
# only the newest Sedna wheel, as in the built image: pip cannot install two versions
RUN pip install --no-cache-dir "$(ls resources/third_party/sedna-*.whl | sort -V | tail -n 1)" \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-pcb-aoi.txt \
    && pip install --no-cache-dir --no-deps wheels/FPN_TensorFlow-0.1-py3-none-any.whl
COPY core /opt/ianvs/core
ENV PYTHONPATH=/opt/ianvs:/usr/local/lib/python3.7/site-packages/FPN_TensorFlow
