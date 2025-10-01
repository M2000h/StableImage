# 🖼 Stable Images

My simple telegram bot implementation of stable diffusion net

## 🛠️ Build and run

### Production

```shell
docker compouse up --build -d
```

### Local

```shell
 git clone https://huggingface.co/onnx-community/stable-diffusion-v1-5-ONNX
```

```shell
pip3 install -r /app/requirements.txt
```

```shell
python main.py
```

## 🔐 Environment

In the `.env` file, or through the `-e` flags, you must set the required variables from
tables below.

| Variable    | Default        | Description        |
|-------------|----------------|--------------------|
| `BOT_TOKEN` | **(required)** | Telegram bot token |
