import io
import re
import pandas as pd
from PIL import Image
import streamlit as st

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

hf_client = InferenceClient() if HF_AVAILABLE else None
g4f_client = G4FClient() if G4F_AVAILABLE else None

BULGARIAN_SYSTEM_RULE = (
    "Ти си интелигентен училищен асистент и винаги общуваш САМО на правилен книжовен български език. "
    "Никога не използвай руски език, руски думи или руски изрази — дори вътрешните ти "
    "разсъждения в <think>...</think> и крайният отговор трябва да бъдат изцяло на български. "
    "Винаги подразбирай и отговаряй на български език."
)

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
    st.info("Чете качените снимки и скрийншотове директно без извличане на текст.")


# =========================================================
# ПОМОЩНИ ФУНКЦИИ ЗА ПРОВЕРКА, ЕЗИК И DEEP ANALYSIS
# =========================================================
def is_blocked_or_empty(text: str) -> bool:
    """Проверява дали текстът е празен или съдържа съобщение за регистрация/лимит."""
    if not text or not text.strip():
        return True
    lower = text.lower()
    return any(phrase in lower for phrase in BLOCK_PHRASES)


def looks_russian(text: str) -> bool:
    """Засича дали в текста има характерни руски букви или думи."""
    if not text:
        return False
    russian_chars = re.findall(r"[ыэёъЫЭЁЪ]", text)
    russian_words = re.findall(
        r"\b(что|это|как|для|почему|если|тоже|очень|можно|нужно|ученик|оценка|домашняя|работа)\b",
        text.lower(),
    )
    return len(russian_chars) >= 2 or len(russian_words) >= 2


def parse_deep_analysis(response_text: str):
    """Отделя <think>...</think> блока за Deep Analysis от крайния отговор."""
    if not response_text:
        return (
            None,
            "Няма получен отговор. Опитай отново или смени модела в страничното меню.",
        )

    think_match = re.search(r"<think>(.*?)</think>", response_text, flags=re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()
        final_answer = re.sub(
            r"<think>.*?</think>", "", response_text, flags=re.DOTALL
        ).strip()
        return thinking, final_answer

    return None, response_text


def _prepare_messages(messages: list[dict]) -> list[dict]:
    """Подготвя списъка от съобщения с твърдо правило за български език."""
    prepared = [{"role": "system", "content": BULGARIAN_SYSTEM_RULE}]
    for msg in messages:
        if msg.get("role") == "system":
            continue
        prepared.append(msg)

    if prepared and prepared[-1]["role"] == "user":
        last_user = prepared[-1]
        content = last_user.get("content")
        if isinstance(content, str):
            prepared[-1] = {
                "role": "user",
                "content": f"{content}\n\n(Отговори задължително само на български език.)",
            }
        elif isinstance(content, list):
            updated_parts = []
            added_bg_note = False
            for part in content:
                if part.get("type") == "text" and not added_bg_note:
                    updated_parts.append(
                        {
                            "type": "text",
                            "text": f"{part['text']}\n\n(Отговори задължително само на български език.)",
                        }
                    )
                    added_bg_note = True
                else:
                    updated_parts.append(part)
            prepared[-1] = {"role": "user", "content": updated_parts}
    return prepared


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
    for m in list(dict.fromkeys(hf_models)):
        try:
            completion = hf_client.chat.completions.create(
                model=m,
                messages=prepared_messages,
                max_tokens=1500,
                temperature=0.4,
            )
            content = (completion.choices[0].message.content or "").strip()
            if not is_blocked_or_empty(content):
                return content
        except Exception:
            continue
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
    for m in list(dict.fromkeys(g4f_models)):
        try:
            response = g4f_client.chat.completions.create(
                model=m,
                messages=prepared_messages,
                web_search=False,
            )
            content = (response.choices[0].message.content or "").strip()
            if not is_blocked_or_empty(content):
                return content
        except Exception:
            continue
    return ""


def _call_ddg_fallback(prepared_messages: list[dict]) -> str:
    """Резервен източник за текстови справки при пълна блокировка на AI endpoints."""
    if not DDGS_AVAILABLE:
        return ""
    last_user_text = ""
    for msg in reversed(prepared_messages):
        if msg.get("role") == "user":
            c = msg.get("content")
            if isinstance(c, str):
                last_user_text = c.replace(
                    "(Отговори задължително само на български език.)", ""
                ).strip()
                break
            elif isinstance(c, list):
                for part in c:
                    if part.get("type") == "text":
                        last_user_text = part["text"].replace(
                            "(Отговори задължително само на български език.)", ""
                        ).strip()
                        break
                break
    if not last_user_text:
        return ""

    try:
        results = list(DDGS().text(last_user_text[:180], max_results=4))
        if not results:
            return ""
        snippets = "\n".join(
            f"- **{r.get('title', 'Източник')}**: {r.get('body', '')}"
            for r in results
            if r.get("body")
        )
        if not snippets:
            return ""
        return (
            "⚠️ *Безплатните директни AI сървъри временно върнаха ограничение, затова давам справка от уеб източници:*\n\n"
            f"{snippets}"
        )
    except Exception:
        return ""


def enforce_bulgarian(text: str) -> str:
    """Ако моделът е върнал текст с руски признаци, го пренаписва на български."""
    if not auto_bg_fix or not looks_russian(text):
        return text

    fix_msgs = [
        {
            "role": "system",
            "content": (
                "Преведи и пренапиши следния текст на 100% чист, естествен и правилен български език. "
                "Премахни напълно всякакви русизми и руски думи. Запази структурата и смисъла."
            ),
        },
        {"role": "user", "content": text},
    ]
    fixed = _call_hf(fix_msgs, "Qwen/Qwen2.5-72B-Instruct") or _call_g4f(
        fix_msgs, "gpt-4o"
    )
    return fixed if fixed else text


def ask_assistant(messages: list[dict], selected_model: str | None = None) -> str:
    """Основна функция за текстови отговори и Deep Analysis с резервни доставчици."""
    target_model = selected_model or model_name
    prepared = _prepare_messages(messages)

    result = ""
    if engine_mode == "Hugging Face Inference":
        result = _call_hf(prepared, target_model) or _call_g4f(prepared, target_model)
    elif engine_mode == "g4f (gpt4free)":
        result = _call_g4f(prepared, target_model) or _call_hf(prepared, target_model)
    else:
        result = _call_hf(prepared, target_model) or _call_g4f(prepared, target_model)

    if not result:
        result = _call_ddg_fallback(prepared)

    if not result:
        return (
            "Всички свободни публични endpoints в момента връщат временен лимит или изискват регистрация.\n\n"
            "Пробвай отново след малко или смени режима/модела в страничното меню."
        )

    return enforce_bulgarian(result)


def read_image_directly(uploaded_file, prompt_instruction: str) -> str:
    """Изпраща снимката директно към модела за четене и анализ без междинно извличане на текст."""
    image_bytes = uploaded_file.getvalue()
    pil_image = Image.open(io.BytesIO(image_bytes))

    v_candidates = [
        vision_model if "/" not in vision_model else "gpt-4o",
        "gpt-4o",
        "gpt-4.1",
        "auto",
    ]

    if g4f_client:
        for vm in list(dict.fromkeys(v_candidates)):
            try:
                response = g4f_client.chat.completions.create(
                    model=vm,
                    messages=[
                        {"role": "system", "content": BULGARIAN_SYSTEM_RULE},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"{prompt_instruction}\n\n(Отговори задължително само на български език.)",
                                },
                                {"type": "image_url", "image_url": {"url": pil_image}},
                            ],
                        },
                    ],
                    web_search=False,
                )
                content = (response.choices[0].message.content or "").strip()
                if not is_blocked_or_empty(content):
                    return enforce_bulgarian(content)
            except Exception:
                continue

    return (
        "Не успях да прочета снимката директно в момента (доставчикът за изображения върна грешка или лимит). "
        "Смени модела за директно четене на снимки от менюто вляво (например на `gpt-4.1` или `auto`) и опитай пак."
    )


def parse_students_from_text(raw_text: str) -> pd.DataFrame:
    """Парсира текст във формат 'Номер - Име - Оценка' в DataFrame."""
    parsed_rows = []
    for idx, line in enumerate(raw_text.strip().splitlines(), start=1):
        clean_line = line.strip()
        if not clean_line:
            continue

        parts = [p.strip() for p in clean_line.split("-")]
        if len(parts) < 3:
            st.warning(f"Ред {idx} е пропуснат (невалиден формат): `{clean_line}`")
            continue

        num_digits = re.sub(r"\D", "", parts[0])
        student_name = " - ".join(parts[1:-1]).strip()
        grade_raw = parts[-1].replace(",", ".").strip()

        if not num_digits or not student_name:
            st.error(f"Липсва номер или име на ред {idx}: `{clean_line}`")
            continue

        try:
            student_num = int(num_digits)
            grade_val = float(grade_raw)
            parsed_rows.append(
                {
                    "Номер": student_num,
                    "Име на ученика": student_name,
                    "Оценка": grade_val,
                }
            )
        except ValueError:
            st.error(f"Невалидна оценка на ред {idx}: `{clean_line}`")

    return pd.DataFrame(parsed_rows) if parsed_rows else pd.DataFrame()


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

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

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

            payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history
            ]

            raw_output = ask_assistant(payload, model_name)
            thinking, final_text = parse_deep_analysis(raw_output)
            status.update(
                label="✅ Анализът е готов!", state="complete", expanded=False
            )

            if thinking:
                with st.expander(
                    "🔍 Deep Analysis (ход на разсъждения)", expanded=True
                ):
                    st.write(thinking)
            st.markdown(final_text)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "thinking": thinking,
                    "content": final_text,
                }
            )

# =========================================================
# 2. ПРОВЕРКА НА ДОВЪРШЕНА ДОМАШНА РАБОТА (ДИРЕКТНО ЧЕТЕНЕ НА СНИМКА ИЛИ ТЕКСТ)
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
    )
    if hw_image is not None:
        st.image(
            hw_image,
            caption="Качена снимка на домашната работа",
            use_container_width=True,
        )

    if st.button("Провери довършената работа", type="primary"):
        if hw_image is None and not completed_homework.strip():
            st.warning(
                "Моля, въведи довършената домашна работа или качи снимка на домашната."
            )
        else:
            status = st.status("📝 Проверявам довършената работа...", expanded=True)
            status.write("Четa и сверявам отговорите с условието...")

            extra_hw_block = (
                f'Допълнителен текст от ученика: "{completed_homework.strip()}"'
                if completed_homework.strip()
                else ""
            )

            instructions_text = f"""
            Провери обстойно следната ДОВЪРШЕНА домашна работа на български език.
            Предмет: {school_subject.strip() or "Не е посочен"}
            Условие / критерии: {assignment_prompt.strip() or "Не е посочено конкретно условие"}
            {extra_hw_block}

            Структурирай проверката ясно на български език:
            1. **Оценка на изпълнението** (доколко е пълна и довършена работата спрямо условието).
            2. **Открити грешки и пропуски** (конкретни грешки — логически, изчислителни, езикови или фактологически).
            3. **Как да се коригират грешките** (ясни насоки без да решаваш вместо ученика наново, ако не е нужно).
            4. **Предложение за оценка** (по скалата от 2 до 6 с кратка мотивировка).
            """

            if hw_image is not None:
                raw_review = read_image_directly(hw_image, instructions_text)
            else:
                raw_review = ask_assistant(
                    [{"role": "user", "content": instructions_text}], model_name
                )

            thinking, review_text = parse_deep_analysis(raw_review)
            status.update(
                label="✅ Проверката приключи!", state="complete", expanded=False
            )

            if show_animations:
                st.toast("Домашната работа е проверена!", icon="🎓")

            if thinking:
                with st.expander("🔍 Deep Analysis при проверката"):
                    st.write(thinking)
            st.markdown(review_text)

# =========================================================
# 3. ПОДРЕЖДАНЕ НА УЧЕНИЦИ ПО ОЦЕНКИ И НОМЕР (ДИРЕКТНО ЧЕТЕНЕ НА СКРИЙНШОТ ИЛИ ТЕКСТ)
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
    )

    if screenshot_file is not None:
        st.image(
            screenshot_file,
            caption="Качен скрийншот с оценки",
            use_container_width=True,
        )
        if st.button("Прочети и подреди от скрийншота", type="primary"):
            status = st.status("📊 Четa скрийншота с оценки...", expanded=True)
            status.write(
                "Разпознавам учениците, номерата и оценките директно от изображението..."
            )

            screenshot_prompt = """
            Прочети директно този скрийншот с ученици и оценки.
            Направи пълна проверка и подреди учениците на български език в три ясни раздела:
            1. **От най-висока към най-ниска оценка**
            2. **От най-ниска към най-висока оценка**
            3. **По номер на ученика (с името на ученика)**

            Ако има неясноти в картинката, отбележи ги ясно.
            """

            raw_sorted = read_image_directly(screenshot_file, screenshot_prompt)
            thinking, sorted_text = parse_deep_analysis(raw_sorted)
            status.update(
                label="✅ Скрийншотът е обработен!", state="complete", expanded=False
            )

            if show_animations:
                st.balloons()
                st.toast("Списъците от скрийншота са подредени!", icon="📊")

            if thinking:
                with st.expander("🔍 Deep Analysis при четене на скрийншота"):
                    st.write(thinking)
            st.markdown(sorted_text)

    st.divider()
    st.markdown("#### Алтернативно: ръчно подреждане от текст")

    default_students = """1 - Иван Петров - 5.50
2 - Мария Георгиева - 6.00
3 - Георги Димитров - 4.25
4 - Елена Стоянова - 5.75
5 - Николай Колев - 3.50"""

    students_input = st.text_area(
        "Данни за учениците:",
        value=default_students,
        height=160,
    )

    if st.button("Подреди списъците от текст"):
        df = parse_students_from_text(students_input)
        if not df.empty:
            if show_animations:
                st.balloons()
                st.toast("Списъците са подредени успешно!", icon="✅")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("### 📉 От най-висока към най-ниска")
                by_high = df.sort_values(
                    by=["Оценка", "Номер"], ascending=[False, True]
                )
                st.dataframe(by_high, hide_index=True, use_container_width=True)

            with col2:
                st.markdown("### 📈 От най-ниска към най-висока")
                by_low = df.sort_values(
                    by=["Оценка", "Номер"], ascending=[True, True]
                )
                st.dataframe(by_low, hide_index=True, use_container_width=True)

            with col3:
                st.markdown("### 🔢 По номер на ученика")
                by_num = df.sort_values(by="Номер", ascending=True)
                st.dataframe(by_num, hide_index=True, use_container_width=True)
        else:
            st.info("Няма валидни данни за подреждане.")
