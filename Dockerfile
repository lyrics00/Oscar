FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless

# Bake model downloads into the image so cold starts don't fetch them
RUN python -c "from rembg import new_session; new_session('isnet-general-use')" \
    && python -c "from ultralytics import SAM; SAM('sam_b.pt')"

COPY analysis analysis
COPY detection detection
COPY pipelines pipelines
COPY segmentation segmentation
COPY server server
COPY runs/detect/waste_yolo26n/weights/best.pt runs/detect/waste_yolo26n/weights/best.pt

ENV PORT=8080
CMD exec uvicorn server.main:app --host 0.0.0.0 --port ${PORT}
