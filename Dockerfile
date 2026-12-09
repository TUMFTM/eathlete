FROM maven:3.9.9-eclipse-temurin-21 AS java21

FROM gurobi/python:13.0.2_3.12

ENV GUROBI_HOME=/opt/gurobi
ENV PATH="${GUROBI_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${GUROBI_HOME}/lib"
ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# MATSim jar is compiled for Java 21.
COPY --from=java21 /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends smbclient libexpat1 nftables \
    && java -version 2>&1 | grep 'version "21' \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY eathlete /app/eathlete
COPY scripts /app/scripts
COPY sql /app/sql

RUN test -f /app/eathlete/fleet_simulation/eathlete-matsim.jar

RUN mkdir -p \
    /app/ci_artifacts \
    /app/data/cache \
    /app/data/processed/fleet_simulation/input \
    /app/data/processed/fleet_simulation/output \
    /app/data/processed/highway_network \
    /app/data/processed/hub_location \
    /app/data/processed/hub_network

CMD ["python", "-c", "print('fleet simulation image ready')"]
