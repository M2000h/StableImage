FROM python:3.12-bullseye
LABEL authors="Maksim Shakura"

RUN apt-get update && apt-get install -y git git-lfs libgomp1

WORKDIR /app

RUN git lfs install

RUN git clone https://huggingface.co/onnx-community/stable-diffusion-v1-5-ONNX

COPY requirements.txt /app/requirements.txt
RUN pip3 install -r /app/requirements.txt

COPY . /app

ENV PYTHONPATH "${PYTHONPATH}:/app"

CMD ["python", "main.py"]
