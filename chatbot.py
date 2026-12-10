import base64
import io
import os
import re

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

st.title("🎓 Училищен AI Асистент")
st.caption("Deep Analysis • Проверка на домашни • Директно четене на снимки")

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


# ПОПРАВКА: Hugging Face вече изисква безплатен токен (HF_TOKEN).
HF_TOKEN = get_secret("HF_TOKEN")
hf_client = InferenceClient(token=HF_TOKEN) if HF_AVAILABLE else None
g4f_client = G4FClient() if G4F_AVAILABLE else None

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
    st.header("⚙️ Настройки на модела")
    engine_mode = st.selectbox(
        "Основен метод (без API ключ):",
        [
            "Автоматичен (HF + g4f + резерв)",
            "Hugging Face Inference",
            "g4f (gpt4free)",
        ],
        index=0,
    )
    model_name = st.selectbox(
        "Текстов / Deep Analysis модел:",
        [
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            "Qwen/Qwen2.5-72B-Instruct",
            "deepseek-r1",
            "gpt-4o",
            "auto",
        ],
        index=0,
        help="При автоматичен режим системата сама превключва при грешка или лимит.",
    )
    vision_model = st.selectbox(
        "Модел за директно четене на снимки:",
        ["gpt-4o", "gpt-4.1", "Qwen/Qwen2.5-VL-7B-Instruct", "auto"],
        index=0,
    )
    auto_bg_fix = st.toggle(
        "🇧🇬 Автоматичен контрол за български",
        value=True,
        help="Проверява дали отговорът не е кривнал към руски и го пренаписва на български.",
    )
    show_animations = st.toggle("✨ Малки анимации", value=True)
    st.divider()
    if HF_AVAILABLE and not HF_TOKEN:
        st.warning(
            "Няма зададен `HF_TOKEN`. Hugging Face най-вероятно ще отказва заявки. "
            "Направи безплатен токен на huggingface.co → Settings → Access Tokens и го сложи "
            "в Streamlit Cloud → App settings → Secrets като `HF_TOKEN = \"...\"`."
        )
    st.info("Чете качените снимки и скрийншотове директно без извличане на текст.")
    st.caption(
        "🔒 Внимание: текстовете и снимките се изпращат към външни AI сървъри. "
        "Не качвай лични данни на ученици, ако не е необходимо. "
        "Подреждането от текст (раздел 3) работи изцяло локално, без AI."
    )
    if st.button("🗑️ Изчисти чата"):
        st.session_state.chat_history = []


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
    if not hf_client:
        return ""
    hf_models = [
        preferred_model if "/" in preferred_model else "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "meta-llama/Llama-3.3-70B-Instruct",
    ]
    for m in dict.fromkeys(hf_models):
        try:
            completion = hf_client.chat.completions.create(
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
        try:
            response = g4f_client.chat.completions.create(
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
    if not auto_bg_fix or not looks_russian(text):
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
    target_model = selected_model or model_name
    prepared = _prepare_messages(messages)
    result = _call_text(prepared, target_model)

    # ПОПРАВКА: уеб резултати вече не се показват като „проверка на домашно“.
    if not result and allow_web_fallback:
        last = messages[-1].get("content", "") if messages else ""
        result = _call_ddg_fallback(last if isinstance(last, str) else "")

    return result or NO_ANSWER_MSG


def read_image_directly(uploaded_file, prompt_instruction: str) -> str:
    """Изпраща снимката към модел, който вижда изображения."""
    try:
        jpeg_bytes = image_to_jpeg(uploaded_file)
    except (UnidentifiedImageError, OSError) as e:
        log_error("Снимка", uploaded_file.name, e)
        return "Файлът не може да се отвори като снимка. Пробвай с друг PNG или JPG файл."

    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
    text_part = f"{prompt_instruction}\n\n{BG_NOTE}"

    def try_hf() -> str:
        if not hf_client:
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
            try:
                completion = hf_client.chat.completions.create(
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
            # g4f приема снимката като отделен параметър, не вътре в текста.
            for image_kwargs in (
                {"images": [[jpeg_bytes, "homework.jpg"]]},
                {"image": jpeg_bytes, "image_name": "homework.jpg"},
            ):
                try:
                    response = g4f_client.chat.completions.create(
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
for key, default in (
    ("chat_history", []),
    ("hw_result", None),
    ("shot_result", None),
    ("sorted_df", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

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
            st.info("Няма валидни данни за подреждане.")
