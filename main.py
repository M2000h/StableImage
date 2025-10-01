from diffusers import OnnxStableDiffusionPipeline
from environs import Env
from PIL import Image
import threading
import telebot
import time
import io

env = Env()
env.read_env(".env")

bot = telebot.TeleBot(env.str("BOT_TOKEN"), parse_mode=None)

pipe = OnnxStableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5-ONNX",
    provider="CPUExecutionProvider",
)

GEN_LOCK = threading.Lock()

LAST_EDIT_TS = 0.0
EDIT_EVERY_SEC = 1.5
EDIT_EVERY_STEPS = 2


def make_progress_cb(chat_id: int, msg_id: int, total_steps: int):
    """
    ProgressBar callback wrapper.
    Args:
        chat_id: Telegram chat ID.
        msg_id: Telegram message ID.
        total_steps: Total generation steps.

    Returns:
        Callback function.
    """
    def _cb(step: int, timestep: int, latents) -> None:
        global LAST_EDIT_TS
        now = time.time()
        if (now - LAST_EDIT_TS) < EDIT_EVERY_SEC and (step % EDIT_EVERY_STEPS) != 0:
            return
        LAST_EDIT_TS = now
        pct = int((step + 1) * 100 / max(total_steps, 1))
        try:
            bot.edit_message_text(
                chat_id=chat_id,
                message_id=msg_id,
                text=f"Генерирую… {pct}%"
            )
        except Exception:
            pass

    return _cb

@bot.message_handler(commands=["start", "help"])
def cmd_start(msg: telebot.types.Message) -> None:
    bot.reply_to(msg, "Hi! Send me a prompt to generate an image.")


@bot.message_handler(content_types=["text"])
def generate_image(msg: telebot.types.Message) -> None:
    prompt = msg.text.strip()
    if not prompt:
        bot.reply_to(msg, "Give please text prompt 🙂")
        return

    sent = bot.reply_to(msg, "Generating image, it can take a while... ⏳")

    t0 = time.time()
    try:
        with GEN_LOCK:
            image: Image.Image = pipe(
                prompt,
                num_inference_steps=24,
                guidance_scale=7.0,
                height=512,
                width=512,
                callback=make_progress_cb(sent.chat.id, sent.message_id, 24),
                callback_steps=1,

            ).images[0]
    except Exception as e:
        bot.edit_message_text(
            chat_id=sent.chat.id,
            message_id=sent.message_id,
            text=f"Ошибка генерации: {e}"
        )
        return

    bio = io.BytesIO()
    bio.name = "result.png"
    image.save(bio, format="PNG")
    bio.seek(0)
    elapsed = time.time() - t0
    caption = f"✅ Готово за {elapsed:.1f} с\nPrompt: {prompt[:200]}"
    bot.edit_message_text(chat_id=sent.chat.id, message_id=sent.message_id, text="Отправляю результат…")
    bot.send_photo(chat_id=msg.chat.id, photo=bio, caption=caption)


if __name__ == "__main__":
    bot.infinity_polling(skip_pending=True)
