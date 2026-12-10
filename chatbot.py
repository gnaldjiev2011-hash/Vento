import base64
import io
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from huggingface_hub import InferenceClient

    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

try:
    from g4f.client import Client as G4FClient

    G4F_AVAILABLE = True
except ImportError:
    G4F_AVAILABLE = False

try:
    from ddgs import DDGS

    DDGS_AVAILABLE = True
except ImportError:
    try:
        from duckduckgo_search import DDGS

        DDGS_AVAILABLE = True
    except ImportError:
        DDGS_AVAILABLE = False

# =========================================================
# КОНФИГУРАЦИЯ НА СТРАНИЦАТА И БАЗОВИ НАСТРОЙКИ
# =========================================================
st.set_page_config(
    page_title="Училищен AI Асистент",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
<style>
.hero{padding:1.5rem 1.75rem;border-radius:20px;margin-bottom:1.2rem;
  background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%);color:#fff;
  box-shadow:0 10px 30px rgba(79,70,229,.25)}
.hero h1{margin:0;padding:0;font-size:2.1rem;color:#fff}
.hero p{margin:.35rem 0 .6rem;opacity:.92;font-size:1.05rem}
.chip{display:inline-block;padding:.22rem .7rem;margin:.2rem .3rem 0 0;border-radius:999px;
  font-size:.82rem;background:rgba(255,255,255,.2)}
.pill{padding:.55rem .8rem;border-radius:12px;font-size:.9rem;margin-bottom:.6rem}
.pill.ok{background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.4)}
.pill.warn{background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.45)}
.welcome{padding:1rem 1.2rem;border-radius:14px;border:1px dashed rgba(124,58,237,.45);
  background:rgba(124,58,237,.06);margin-bottom:1rem}
div[data-testid="stTabs"] button p{font-size:1.02rem;font-weight:600}
</style>
<div class="hero">
  <h1>🎓 Училищен AI Асистент</h1>
  <p>Отговаря на въпроси, проверява домашни и подрежда оценки — на чист български.</p>
  <span class="chip">🧠 Deep Analysis</span><span class="chip">📸 Чете снимки</span>
  <span class="chip">📊 Подрежда оценки</span><span class="chip">🇧🇬 Само български</span>
</div>
""",
    unsafe_allow_html=True,
)

if not (HF_AVAILABLE or G4F_AVAILABLE):
    st.error(
        "Липсват библиотеките за връзка с модели. Добави `huggingface_hub` и `g4f` "
        "във файла `requirements.txt` и натисни **Reboot app** в Streamlit Cloud."
    )
    st.stop()


def get_secret(name: str) -> str | None:
    """Чете ключ от Streamlit Secrets, а ако няма — от променливите на средата."""
    try:
        value = st.secrets.get(name)
        if value:
            return str(value)
    except Exception:
        pass
    return os.environ.get(name)


for key, default in (
    ("chat_history", []),
    ("hw_result", None),
    ("shot_result", None),
    ("sorted_df", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

HF_SECRET = get_secret("HF_TOKEN")
g4f_client = G4FClient() if G4F_AVAILABLE else None

MODEL_LABELS = {
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": "🧠 DeepSeek R1 — мисли на глас",
    "Qwen/Qwen2.5-72B-Instruct": "⚡ Qwen 2.5 — бърз и точен",
    "deepseek-r1": "🧠 DeepSeek R1 (безплатен сървър)",
    "gpt-4o": "💬 GPT-4o (безплатен сървър)",
    "gpt-4.1": "💬 GPT-4.1 (безплатен сървър)",
    "Qwen/Qwen2.5-VL-7B-Instruct": "👁️ Qwen Vision (Hugging Face)",
    "auto": "🎲 Автоматичен избор",
}


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)

BULGARIAN_SYSTEM_RULE = (
    "Ти си интелигентен училищен асистент и винаги общуваш САМО на правилен книжовен български език. "
    "Никога не използвай руски език, руски думи или руски изрази — дори вътрешните ти "
    "разсъждения в <think>...</think> и крайният отговор трябва да бъдат изцяло на български. "
    "Винаги подразбирай и отговаряй на български език."
)
BG_NOTE = "(Отговори задължително само на български език.)"

BLOCK_PHRASES = [
    "регистрирайте се",
    "sign up",
    "register",
    "log in",
    "login",
    "rate limit",
    "too many requests",
    "api key",
    "unauthorized",
    "forbidden",
]

# ПОПРАВКА: грешките вече не се „поглъщат“ тихо — събираме ги и ги показваме.
ERROR_LOG: list[str] = []


def log_error(source: str, model: str, exc: Exception) -> None:
    ERROR_LOG.append(f"{source} / {model}: {type(exc).__name__}: {str(exc)[:200]}")


def show_error_log() -> None:
    if ERROR_LOG:
        with st.expander(f"🛠️ Технически подробности ({len(ERROR_LOG)} неуспешни опита)"):
            for line in ERROR_LOG:
                st.code(line, language=None)


# =========================================================
# СТРАНИЧНО МЕНЮ (SIDEBAR)
# =========================================================
with st.sidebar:
    st.markdown("### 🔌 Връзка")
    hf_token = HF_SECRET
    if HF_AVAILABLE and not hf_token:
        typed_token = st.text_input(
            "🔑 Hugging Face токен (по избор)",
            type="password",
            placeholder="hf_...",
            help="Пази се само докато страницата е отворена. За постоянно го сложи в Secrets.",
        )
        hf_token = typed_token.strip() or None

    if hf_token:
        st.markdown('<div class="pill ok">🟢 Hugging Face е свързан</div>', unsafe_allow_html=True)
    elif G4F_AVAILABLE:
        st.markdown(
            '<div class="pill warn">🟡 Работи през безплатните сървъри. '
            "С токен ще е по-стабилно.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="pill warn">🟠 Нужен е Hugging Face токен, за да работи AI-то.</div>',
            unsafe_allow_html=True,
        )

    if not hf_token:
        with st.expander("Как да взема токен? (2 минути)"):
            st.markdown(
                "1. Влез в **huggingface.co** (регистрацията е безплатна).\n"
                "2. Отвори **Settings → Access Tokens → Create new token**, тип **Read**.\n"
                "3. Копирай токена (започва с `hf_`) и го постави в полето отгоре.\n\n"
                "**За да не го въвеждаш всеки път:** Streamlit Cloud → твоето приложение → "
                "**⋮ → Settings → Secrets** и напиши:\n"
                "```toml\nHF_TOKEN = \"hf_твоят_токен\"\n```"
            )

    st.markdown("### 🤖 Модели")
    model_name = st.selectbox(
        "За чат и проверка на текст",
        list(MODEL_LABELS)[:4] + ["auto"],
        format_func=label,
    )
    vision_model = st.selectbox(
        "За четене на снимки",
        ["gpt-4o", "gpt-4.1", "Qwen/Qwen2.5-VL-7B-Instruct", "auto"],
        format_func=label,
    )

    with st.expander("⚙️ Разширени настройки"):
        engine_mode = st.selectbox(
            "Кой сървър да се пробва първо:",
            [
                "Автоматичен (HF + g4f + резерв)",
                "Hugging Face Inference",
                "g4f (gpt4free)",
            ],
        )
        auto_bg_fix = st.toggle(
            "🇧🇬 Автоматичен контрол за български",
            value=True,
            help="Ако отговорът кривне към руски, го пренаписва на български.",
        )
        show_animations = st.toggle("✨ Малки анимации", value=True)
        time_limit = st.slider(
            "⏱️ Максимално време за мислене (секунди)",
            min_value=30,
            max_value=120,
            value=120,
            step=10,
            help="Ако AI-то не отговори за това време, спира и ти казва.",
        )

    st.divider()
    if st.button("🗑️ Изчисти чата", width="stretch"):
        st.session_state.chat_history = []
    st.caption(
        "🔒 Текстовете и снимките се изпращат към външни AI сървъри — не качвай излишни лични данни. "
        "Подреждането от текст работи изцяло локално."
    )

hf_client = InferenceClient(token=hf_token, timeout=time_limit) if HF_AVAILABLE else None


# =========================================================
# ЛИМИТ НА ВРЕМЕТО: AI-то има най-много time_limit секунди общо
# =========================================================
_DEADLINE = {"end": 0.0, "timed_out": False}


def start_timer() -> None:
    _DEADLINE["end"] = time.monotonic() + time_limit
    _DEADLINE["timed_out"] = False


def time_left() -> float:
    return _DEADLINE["end"] - time.monotonic()


def time_up() -> bool:
    if time_left() <= 1:
        _DEADLINE["timed_out"] = True
        return True
    return False


def timed(fn, *args, **kwargs):
    """Пуска заявката отделно и я спира, ако мине крайният срок."""
    left = time_left()
    if left <= 1:
        _DEADLINE["timed_out"] = True
        raise TimeoutError("времето изтече")
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args, **kwargs)
    executor.shutdown(wait=False)  # не чакаме бавния сървър
    try:
        return future.result(timeout=left)
    except FuturesTimeout:
        _DEADLINE["timed_out"] = True
        raise TimeoutError(f"няма отговор за {time_limit} сек") from None


def timeout_message() -> str:
    return (
        f"⏱️ AI-то мисли повече от {time_limit} секунди, затова го спрях.\n\n"
        "**Какво да пробваш:** избери по-бърз модел от менюто вляво "
        "(например „⚡ Qwen 2.5 — бърз и точен“), съкрати въпроса или опитай пак след малко."
    )


def hf_usable() -> bool:
    """Без токен Hugging Face почти винаги отказва — пропускаме го, ако има друг сървър."""
    return hf_client is not None and (bool(hf_token) or g4f_client is None)

# =========================================================
# ПОМОЩНИ ФУНКЦИИ ЗА ПРОВЕРКА, ЕЗИК И DEEP ANALYSIS
# =========================================================
def is_blocked_or_empty(text: str) -> bool:
    """Проверява дали текстът е празен или е кратко съобщение за регистрация/лимит.

    ПОПРАВКА: преди всеки отговор, който споменава напр. „register“ или „API key“
    (нормално за информатика), се изхвърляше като „блокиран“. Сега проверяваме
    само кратки отговори, защото истинските съобщения за лимит са кратки.
    """
    if not text or not text.strip():
        return True
    if len(text) > 400:
        return False
    lower = text.lower()
    return any(phrase in lower for phrase in BLOCK_PHRASES)


# ПОПРАВКА: „ъ“, „как“, „ученик“, „оценка“, „работа“ са и български думи/букви,
# затова почти всеки нормален български отговор се смяташе за руски.
RUSSIAN_ONLY_CHARS = re.compile(r"[ыэёЫЭЁ]")
RUSSIAN_ONLY_WORDS = re.compile(
    r"\b(что|это|для|почему|если|тоже|очень|можно|нужно|который|которые|только|"
    r"также|сейчас|здесь|потому|домашняя|задание|ответ)\b"
)


def looks_russian(text: str) -> bool:
    """Засича дали в текста има букви или думи, които ги има САМО в руски."""
    if not text:
        return False
    chars = len(RUSSIAN_ONLY_CHARS.findall(text))
    words = len(RUSSIAN_ONLY_WORDS.findall(text.lower()))
    return chars >= 3 or words >= 2 or (chars >= 1 and words >= 1)


def parse_deep_analysis(response_text: str):
    """Отделя разсъжденията (<think>) от крайния отговор.

    ПОПРАВКА: DeepSeek-R1 често връща само затварящия таг </think> без отварящия.
    Тогава разсъжденията се показваха като част от отговора.
    """
    if not response_text:
        return (
            None,
            "Няма получен отговор. Опитай отново или смени модела в страничното меню.",
        )

    if "</think>" in response_text:
        before, after = response_text.split("</think>", 1)
        thinking = before.replace("<think>", "").strip()
        return (thinking or None), after.strip()

    if "<think>" in response_text:  # моделът е прекъснат по средата на мисленето
        thinking = response_text.split("<think>", 1)[1].strip()
        return (thinking or None), (
            "Моделът не успя да довърши отговора. Опитай отново или избери друг модел."
        )

    return None, response_text.strip()


def _add_bg_note(content):
    if isinstance(content, str):
        return f"{content}\n\n{BG_NOTE}"
    if isinstance(content, list):
        updated, added = [], False
        for part in content:
            if part.get("type") == "text" and not added:
                updated.append({"type": "text", "text": f"{part['text']}\n\n{BG_NOTE}"})
                added = True
            else:
                updated.append(part)
        return updated
    return content


def _prepare_messages(messages: list[dict]) -> list[dict]:
    """Подготвя съобщенията с твърдо правило за български език."""
    prepared = [{"role": "system", "content": BULGARIAN_SYSTEM_RULE}]
    prepared += [m for m in messages if m.get("role") != "system"]
    if prepared[-1]["role"] == "user":
        prepared[-1] = {"role": "user", "content": _add_bg_note(prepared[-1]["content"])}
    return prepared


def image_to_jpeg(uploaded_file, max_side: int = 1600) -> bytes:
    """Подготвя снимката за изпращане: завърта я правилно, махва прозрачност, смалява я.

    ПОПРАВКА: преди снимката се подаваше като Python обект (PIL), който не може да се
    изпрати по интернет. Сега става истински JPEG файл.
    """
    img = Image.open(io.BytesIO(uploaded_file.getvalue()))
    img = ImageOps.exif_transpose(img)  # снимки от телефон често са завъртени
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGB", img.size, "white")
        background.paste(img, mask=img.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


# =========================================================
# ФУНКЦИИ ЗА ЗАЯВКИ КЪМ ДОСТАВЧИЦИТЕ (HF, G4F, DDGS)
# =========================================================
def _call_hf(prepared_messages: list[dict], preferred_model: str) -> str:
    """Изпраща заявка към Hugging Face InferenceClient."""
    if not hf_usable():
        return ""
    hf_models = [
        preferred_model if "/" in preferred_model else "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "meta-llama/Llama-3.3-70B-Instruct",
    ]
    for m in dict.fromkeys(hf_models):
        if time_up():
            break
        try:
            completion = timed(hf_client.chat.completions.create, 
                model=m,
                messages=prepared_messages,
                max_tokens=2500,  # R1 моделите харчат много за мислене
                temperature=0.4,
            )
            content = (completion.choices[0].message.content or "").strip()
            if not is_blocked_or_empty(content):
                return content
            ERROR_LOG.append(f"HF / {m}: празен или блокиран отговор")
        except Exception as e:
            log_error("HF", m, e)
    return ""


def _call_g4f(prepared_messages: list[dict], preferred_model: str) -> str:
    """Изпраща заявка към g4f Client."""
    if not g4f_client:
        return ""
    g4f_models = [
        preferred_model if "/" not in preferred_model else "deepseek-r1",
        "gpt-4o",
        "deepseek-v3",
        "gpt-4.1",
        "auto",
    ]
    for m in dict.fromkeys(g4f_models):
        if time_up():
            break
        try:
            response = timed(g4f_client.chat.completions.create, 
                model=m,
                messages=prepared_messages,
                web_search=False,
            )
            content = (response.choices[0].message.content or "").strip()
            if not is_blocked_or_empty(content):
                return content
            ERROR_LOG.append(f"g4f / {m}: празен или блокиран отговор")
        except Exception as e:
            log_error("g4f", m, e)
    return ""


def _call_ddg_fallback(question: str) -> str:
    """Резервна уеб справка — само за чата, не за проверка на домашни."""
    if not DDGS_AVAILABLE or not question.strip():
        return ""
    try:
        results = list(DDGS().text(question.strip()[:180], max_results=4))
        snippets = "\n".join(
            f"- **{r.get('title', 'Източник')}**: {r.get('body', '')}"
            for r in results
            if r.get("body")
        )
        if not snippets:
            return ""
        return (
            "⚠️ *Безплатните AI сървъри временно върнаха ограничение, затова давам справка от уеб източници:*\n\n"
            f"{snippets}"
        )
    except Exception as e:
        log_error("DuckDuckGo", "text", e)
        return ""


def _call_text(prepared: list[dict], target_model: str) -> str:
    if engine_mode == "g4f (gpt4free)":
        return _call_g4f(prepared, target_model) or _call_hf(prepared, target_model)
    return _call_hf(prepared, target_model) or _call_g4f(prepared, target_model)


def enforce_bulgarian(text: str) -> str:
    """Ако отговорът е с руски признаци, го пренаписва на български."""
    if not auto_bg_fix or not looks_russian(text) or time_left() < 15:
        return text
    fix_msgs = [
        {
            "role": "system",
            "content": (
                "Преведи и пренапиши следния текст на 100% чист, естествен и правилен български език. "
                "Премахни напълно всякакви русизми и руски думи. Запази структурата и смисъла. "
                "Върни само пренаписания текст."
            ),
        },
        {"role": "user", "content": text},
    ]
    fixed = _call_hf(fix_msgs, "Qwen/Qwen2.5-72B-Instruct") or _call_g4f(fix_msgs, "gpt-4o")
    _, fixed_answer = parse_deep_analysis(fixed) if fixed else (None, "")
    return fixed_answer or text


def finalize(raw: str):
    """Разделя мисленето от отговора и проверява езика САМО на крайния отговор."""
    thinking, answer = parse_deep_analysis(raw)
    if answer and not answer.startswith("⚠️"):
        answer = enforce_bulgarian(answer)
    return thinking, answer


NO_ANSWER_MSG = (
    "Всички свободни публични сървъри в момента връщат временен лимит или изискват регистрация.\n\n"
    "Пробвай отново след малко или смени режима/модела в страничното меню."
)


def ask_assistant(messages: list[dict], selected_model: str | None = None, allow_web_fallback: bool = False) -> str:
    """Текстови отговори с резервни доставчици."""
    start_timer()
    target_model = selected_model or model_name
    prepared = _prepare_messages(messages)
    result = _call_text(prepared, target_model)

    # ПОПРАВКА: уеб резултати вече не се показват като „проверка на домашно“.
    if not result and _DEADLINE["timed_out"]:
        return timeout_message()
    if not result and allow_web_fallback:
        last = messages[-1].get("content", "") if messages else ""
        result = _call_ddg_fallback(last if isinstance(last, str) else "")

    return result or NO_ANSWER_MSG


def read_image_directly(uploaded_file, prompt_instruction: str) -> str:
    """Изпраща снимката към модел, който вижда изображения."""
    start_timer()
    try:
        jpeg_bytes = image_to_jpeg(uploaded_file)
    except (UnidentifiedImageError, OSError) as e:
        log_error("Снимка", uploaded_file.name, e)
        return "Файлът не може да се отвори като снимка. Пробвай с друг PNG или JPG файл."

    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
    text_part = f"{prompt_instruction}\n\n{BG_NOTE}"

    def try_hf() -> str:
        if not hf_usable():
            return ""
        hf_vision = [
            vision_model if "/" in vision_model else "Qwen/Qwen2.5-VL-7B-Instruct",
            "Qwen/Qwen2.5-VL-7B-Instruct",
        ]
        msgs = [
            {"role": "system", "content": BULGARIAN_SYSTEM_RULE},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_part},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]
        for vm in dict.fromkeys(hf_vision):
            if time_up():
                break
            try:
                completion = timed(hf_client.chat.completions.create, 
                    model=vm, messages=msgs, max_tokens=2500, temperature=0.2
                )
                content = (completion.choices[0].message.content or "").strip()
                if not is_blocked_or_empty(content):
                    return content
                ERROR_LOG.append(f"HF снимка / {vm}: празен или блокиран отговор")
            except Exception as e:
                log_error("HF снимка", vm, e)
        return ""

    def try_g4f() -> str:
        if not g4f_client:
            return ""
        g4f_vision = [
            vision_model if "/" not in vision_model else "gpt-4o",
            "gpt-4o",
            "gpt-4.1",
            "auto",
        ]
        msgs = [
            {"role": "system", "content": BULGARIAN_SYSTEM_RULE},
            {"role": "user", "content": text_part},
        ]
        for vm in dict.fromkeys(g4f_vision):
            if time_up():
                break
            # g4f приема снимката като отделен параметър, не вътре в текста.
            for image_kwargs in (
                {"images": [[jpeg_bytes, "homework.jpg"]]},
                {"image": jpeg_bytes, "image_name": "homework.jpg"},
            ):
                try:
                    response = timed(g4f_client.chat.completions.create, 
                        model=vm, messages=msgs, web_search=False, **image_kwargs
                    )
                    content = (response.choices[0].message.content or "").strip()
                    if not is_blocked_or_empty(content):
                        return content
                    ERROR_LOG.append(f"g4f снимка / {vm}: празен или блокиран отговор")
                    break
                except TypeError as e:  # старата версия на g4f не знае параметъра
                    log_error("g4f снимка", vm, e)
                    continue
                except Exception as e:
                    log_error("g4f снимка", vm, e)
                    break
        return ""

    # ПОПРАВКА: преди Qwen-VL моделът от менюто никога не се ползваше.
    hf_first = "/" in vision_model or engine_mode == "Hugging Face Inference"
    order = (try_hf, try_g4f) if hf_first else (try_g4f, try_hf)
    for attempt in order:
        result = attempt()
        if result:
            return result
    if _DEADLINE["timed_out"]:
        return timeout_message()

    return (
        "Не успях да прочета снимката в момента (сървърите за изображения върнаха грешка или лимит). "
        "Смени модела за четене на снимки от менюто вляво и опитай пак."
    )


# ПОПРАВКА: приема тире, дълго тире (–), табулация, „;“ или „|“ като разделител
# и не разваля имена с тире (Петрова-Иванова).
SEP = r"[-–—\t;|]"
STUDENT_LINE = re.compile(
    rf"^\s*(\d+)\s*[.)]?\s*{SEP}?\s*(.+?)\s*{SEP}\s*(\d+(?:[.,]\d+)?)\s*$"
)


def parse_students_from_text(raw_text: str) -> pd.DataFrame:
    """Парсира редове „Номер - Име - Оценка“ в таблица."""
    rows, seen_numbers = [], set()
    for idx, line in enumerate(raw_text.strip().splitlines(), start=1):
        clean_line = line.strip()
        if not clean_line:
            continue

        match = STUDENT_LINE.match(clean_line)
        if not match:
            st.warning(f"Ред {idx} е пропуснат (невалиден формат): `{clean_line}`")
            continue

        number = int(match.group(1))
        name = match.group(2).strip(" -–—")
        grade = float(match.group(3).replace(",", "."))

        if not name:
            st.error(f"Липсва име на ред {idx}: `{clean_line}`")
            continue
        # ПОПРАВКА: преди оценка 9 или 1 се приемаше без проблем.
        if not 2 <= grade <= 6:
            st.error(f"Оценката на ред {idx} трябва да е между 2 и 6: `{clean_line}`")
            continue
        if number in seen_numbers:
            st.warning(f"Номер {number} се повтаря (ред {idx}). Провери списъка.")
        seen_numbers.add(number)

        rows.append({"Номер": number, "Име на ученика": name, "Оценка": grade})

    return pd.DataFrame(rows)


# =========================================================
# ОСНОВНИ РАЗДЕЛИ (TABS)
# =========================================================
tab1, tab2, tab3 = st.tabs(
    [
        "🧠 Deep Analysis Чатбот",
        "📝 Проверка на довършена домашна",
        "📊 Подреждане на оценки",
    ]
)

# =========================================================
# 1. ЧАТБОТ С DEEP ANALYSIS
# =========================================================
with tab1:
    st.subheader("Чатбот за задълбочен анализ (Deep Analysis)")
    if not st.session_state.chat_history:
        st.markdown(
            '<div class="welcome">👋 <b>Здрасти!</b> Питай ме каквото искаш за училище. Например:<br>'
            "• <i>Обясни ми фотосинтезата с прости думи</i><br>"
            "• <i>Реши стъпка по стъпка: 3x + 7 = 22</i><br>"
            "• <i>Какви са причините за Освобождението на България?</i></div>",
            unsafe_allow_html=True,
        )

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            if item.get("thinking"):
                with st.expander("🔍 Deep Analysis (ход на разсъждения)"):
                    st.write(item["thinking"])
            st.markdown(item["content"])

    if user_prompt := st.chat_input("Задай въпрос за дълбок анализ..."):
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            status = st.status("🧠 Извършвам Deep Analysis...", expanded=True)
            status.write("Анализирам въпроса и проверявам логиката...")
            try:
                # ПОПРАВКА: пращаме само последните 12 съобщения, за да не препълним модела.
                payload = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_history[-12:]
                ]
                raw_output = ask_assistant(payload, model_name, allow_web_fallback=True)
                thinking, final_text = finalize(raw_output)
                status.update(label="✅ Анализът е готов!", state="complete", expanded=False)
            except Exception as e:
                log_error("Чат", model_name, e)
                thinking, final_text = None, "Възникна неочаквана грешка. Опитай отново."
                status.update(label="❌ Грешка", state="error", expanded=False)

            if thinking:
                with st.expander("🔍 Deep Analysis (ход на разсъждения)", expanded=True):
                    st.write(thinking)
            st.markdown(final_text)
            show_error_log()

            st.session_state.chat_history.append(
                {"role": "assistant", "thinking": thinking, "content": final_text}
            )

# =========================================================
# 2. ПРОВЕРКА НА ДОВЪРШЕНА ДОМАШНА РАБОТА
# =========================================================
with tab2:
    st.subheader("Проверка на довършена домашна работа")

    col_left, col_right = st.columns(2)
    with col_left:
        school_subject = st.text_input(
            "Учебен предмет (по избор):", placeholder="напр. Математика, БЕЛ, История"
        )
        assignment_prompt = st.text_area(
            "Условие на домашната работа / критерии:",
            height=130,
            placeholder="Постави условието на задачата или темата...",
        )
    with col_right:
        completed_homework = st.text_area(
            "Довършена домашна работа на ученика (текст):",
            height=210,
            placeholder="Постави тук готовото решение или текст на ученика...",
        )

    hw_image = st.file_uploader(
        "📸 Качи снимка на довършената домашна работа (моделът ще я прочете директно):",
        type=["png", "jpg", "jpeg", "webp"],
        key="hw_image",
    )
    if hw_image is not None:
        st.image(hw_image, caption="Качена снимка на домашната работа")

    if st.button("Провери довършената работа", type="primary"):
        if hw_image is None and not completed_homework.strip():
            st.warning("Моля, въведи довършената домашна работа или качи снимка на домашната.")
        else:
            status = st.status("📝 Проверявам довършената работа...", expanded=True)
            status.write("Чета и сверявам отговорите с условието...")

            extra_hw_block = (
                f'Текст от ученика: "{completed_homework.strip()}"'
                if completed_homework.strip()
                else ""
            )
            image_hint = "Домашната работа е на приложената снимка." if hw_image is not None else ""

            instructions_text = f"""
Провери обстойно следната ДОВЪРШЕНА домашна работа на български език.
Предмет: {school_subject.strip() or "Не е посочен"}
Условие / критерии: {assignment_prompt.strip() or "Не е посочено конкретно условие"}
{image_hint}
{extra_hw_block}

Структурирай проверката ясно на български език:
1. **Оценка на изпълнението** (доколко е пълна и довършена работата спрямо условието).
2. **Открити грешки и пропуски** (конкретни грешки — логически, изчислителни, езикови или фактологически).
3. **Как да се коригират грешките** (ясни насоки, без да решаваш наново вместо ученика, ако не е нужно).
4. **Предложение за оценка** (по скалата от 2 до 6 с кратка мотивировка).
""".strip()

            try:
                if hw_image is not None:
                    raw_review = read_image_directly(hw_image, instructions_text)
                else:
                    raw_review = ask_assistant(
                        [{"role": "user", "content": instructions_text}], model_name
                    )
                st.session_state.hw_result = finalize(raw_review)
                status.update(label="✅ Проверката приключи!", state="complete", expanded=False)
                if show_animations:
                    st.toast("Домашната работа е проверена!", icon="🎓")
            except Exception as e:
                log_error("Домашна", model_name, e)
                st.session_state.hw_result = (None, "Възникна неочаквана грешка. Опитай отново.")
                status.update(label="❌ Грешка", state="error", expanded=False)

    # ПОПРАВКА: резултатът вече не изчезва при всяко натискане на друг бутон.
    if st.session_state.hw_result:
        thinking, review_text = st.session_state.hw_result
        if thinking:
            with st.expander("🔍 Deep Analysis при проверката"):
                st.write(thinking)
        st.markdown(review_text)
        show_error_log()

# =========================================================
# 3. ПОДРЕЖДАНЕ НА УЧЕНИЦИ ПО ОЦЕНКИ И НОМЕР
# =========================================================
with tab3:
    st.subheader("Подреждане на ученици по оценки и номер")
    st.markdown(
        "Качи скрийншот с ученици и оценки за **директно четене и подреждане**, "
        "или въведи текст във формат: **`Номер - Име и фамилия - Оценка`**"
    )

    screenshot_file = st.file_uploader(
        "🖼️ Качи скрийншот с данни за ученици и оценки:",
        type=["png", "jpg", "jpeg", "webp"],
        key="grades_screenshot",
    )

    if screenshot_file is not None:
        st.image(screenshot_file, caption="Качен скрийншот с оценки")
        if st.button("Прочети и подреди от скрийншота", type="primary"):
            status = st.status("📊 Чета скрийншота с оценки...", expanded=True)
            status.write("Разпознавам учениците, номерата и оценките от изображението...")

            screenshot_prompt = """
Прочети директно този скрийншот с ученици и оценки.
Направи пълна проверка и подреди учениците на български език в три ясни раздела:
1. **От най-висока към най-ниска оценка**
2. **От най-ниска към най-висока оценка**
3. **По номер на ученика (с името на ученика)**

Ако има неясноти в картинката, отбележи ги ясно.
""".strip()
            try:
                raw_sorted = read_image_directly(screenshot_file, screenshot_prompt)
                st.session_state.shot_result = finalize(raw_sorted)
                status.update(label="✅ Скрийншотът е обработен!", state="complete", expanded=False)
                if show_animations:
                    st.balloons()
                    st.toast("Списъците от скрийншота са подредени!", icon="📊")
            except Exception as e:
                log_error("Скрийншот", vision_model, e)
                st.session_state.shot_result = (None, "Възникна неочаквана грешка. Опитай отново.")
                status.update(label="❌ Грешка", state="error", expanded=False)

        if st.session_state.shot_result:
            thinking, sorted_text = st.session_state.shot_result
            if thinking:
                with st.expander("🔍 Deep Analysis при четене на скрийншота"):
                    st.write(thinking)
            st.markdown(sorted_text)
            show_error_log()

    st.divider()
    st.markdown("#### Алтернативно: ръчно подреждане от текст")

    default_students = """1 - Иван Петров - 5.50
2 - Мария Георгиева - 6.00
3 - Георги Димитров - 4.25
4 - Елена Стоянова - 5.75
5 - Николай Колев - 3.50"""

    students_input = st.text_area("Данни за учениците:", value=default_students, height=160)

    if st.button("Подреди списъците от текст"):
        df = parse_students_from_text(students_input)
        st.session_state.sorted_df = df if not df.empty else None
        if df.empty:
            st.info("Няма валидни данни за подреждане.")
        elif show_animations:
            st.balloons()
            st.toast("Списъците са подредени успешно!", icon="✅")

    df = st.session_state.sorted_df
    if df is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### 📉 От най-висока към най-ниска")
            st.dataframe(
                df.sort_values(by=["Оценка", "Номер"], ascending=[False, True]),
                hide_index=True,
                width="stretch",
            )
        with col2:
            st.markdown("### 📈 От най-ниска към най-висока")
            st.dataframe(
                df.sort_values(by=["Оценка", "Номер"], ascending=[True, True]),
                hide_index=True,
                width="stretch",
            )
        with col3:
            st.markdown("### 🔢 По номер на ученика")
            st.dataframe(df.sort_values(by="Номер"), hide_index=True, width="stretch")
