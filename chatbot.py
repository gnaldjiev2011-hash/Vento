import io
import re
import pandas as pd
from PIL import Image
import streamlit as st

try:
    from g4f.client import Client

    G4F_AVAILABLE = True
except ImportError:
    G4F_AVAILABLE = False

try:
    import pytesseract

    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

st.set_page_config(
    page_title="Училищен AI Асистент (g4f)",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Училищен AI Асистент с `g4f`")
st.caption("Deep Analysis • Проверка на домашни • Снимки и скрийншотове")

if not G4F_AVAILABLE:
    st.error(
        "Липсва библиотеката `g4f`. Увери се, че `g4f` е записан във файла `requirements.txt` "
        "и натисни **Reboot app** в Streamlit Cloud."
    )
    st.stop()

client = Client()

BULGARIAN_SYSTEM_RULE = (
    "Ти си интелигентен асистент и винаги общуваш САМО на правилен книжовен български език. "
    "Никога не използвай руски език, руски думи или руски изрази — дори вътрешните ти "
    "разсъждения в <think>...</think> и крайният отговор трябва да бъдат изцяло на български. "
    "Винаги подразбирай и отговаряй на български език."
)

with st.sidebar:
    st.header("⚙️ Настройки на модела")
    model_name = st.selectbox(
        "Текстов / Deep Analysis модел:",
        ["deepseek-r1", "deepseek-v3", "gpt-4o", "gpt-4.1", "auto"],
        index=0,
        help="`deepseek-r1` е подходящ за Deep Analysis и разсъждения стъпка по стъпка.",
    )
    vision_model = st.selectbox(
        "Модел за снимки и скрийншотове:",
        ["gpt-4o", "gpt-4.1", "auto"],
        index=0,
        help="Използва се при качване на снимка от ученик или скрийншот от учител.",
    )
    auto_bg_fix = st.toggle(
        "🇧🇬 Автоматичен контрол за български",
        value=True,
        help="Проверява дали отговорът не е кривнал към руски и го пренаписва на български.",
    )
    show_animations = st.toggle("✨ Малки анимации", value=True)
    st.divider()
    st.info(
        "Файлът `requirements.txt` трябва да съдържа: `streamlit`, `g4f`, `pandas`, `pillow`, `pytesseract`."
    )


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


def enforce_bulgarian(text: str, selected_model: str) -> str:
    """Ако моделът е върнал текст на руски, го пренаписва на чист български език."""
    if not auto_bg_fix or not looks_russian(text):
        return text

    fix_messages = [
        {
            "role": "system",
            "content": (
                "Преведи и пренапиши следния текст на 100% чист, естествен и правилен български език. "
                "Премахни напълно всякакви русизми и руски думи. Запази структурата и смисъла."
            ),
        },
        {"role": "user", "content": text},
    ]
    try:
        resp = client.chat.completions.create(
            model=selected_model,
            messages=fix_messages,
            web_search=False,
        )
        cleaned = (resp.choices[0].message.content or "").strip()
        return cleaned if cleaned else text
    except Exception:
        return text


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


def run_g4f_chat(messages: list[dict], selected_model: str | None = None) -> str:
    """Изпраща заявка към g4f Client с приоритет за български език."""
    target_model = selected_model or model_name

    prepared_messages = [{"role": "system", "content": BULGARIAN_SYSTEM_RULE}]
    for msg in messages:
        if msg.get("role") == "system":
            continue
        prepared_messages.append(msg)

    if prepared_messages and prepared_messages[-1]["role"] == "user":
        last_user = prepared_messages[-1]
        if isinstance(last_user["content"], str):
            prepared_messages[-1] = {
                "role": "user",
                "content": f"{last_user['content']}\n\n(Отговори задължително само на български език.)",
            }

    try:
        response = client.chat.completions.create(
            model=target_model,
            messages=prepared_messages,
            web_search=False,
        )
        raw_text = response.choices[0].message.content or ""
        return enforce_bulgarian(raw_text, target_model)
    except Exception as exc:
        return (
            f"Грешка при заявката към `g4f` (`{target_model}`): {exc}\n\n"
            "Смени модела в страничното меню (например на `gpt-4o` или `auto`) и опитай пак."
        )


def extract_text_from_image(
    uploaded_file, prompt_instruction: str, fallback_lang: str = "bul+eng"
) -> str:
    """Извлича текст от качен файл (снимка на домашна или скрийншот с оценки)."""
    image_bytes = uploaded_file.getvalue()
    pil_image = Image.open(io.BytesIO(image_bytes))

    try:
        response = client.chat.completions.create(
            model=vision_model,
            messages=[
                {
                    "role": "system",
                    "content": BULGARIAN_SYSTEM_RULE,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_instruction},
                        {"type": "image_url", "image_url": {"url": pil_image}},
                    ],
                },
            ],
            web_search=False,
        )
        content = (response.choices[0].message.content or "").strip()
        if content:
            return enforce_bulgarian(content, vision_model)
    except Exception:
        pass

    if OCR_AVAILABLE:
        try:
            ocr_text = pytesseract.image_to_string(pil_image, lang=fallback_lang)
            return ocr_text.strip()
        except Exception:
            try:
                ocr_text = pytesseract.image_to_string(pil_image)
                return ocr_text.strip()
            except Exception:
                return ""

    return ""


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

            raw_output = run_g4f_chat(payload, model_name)
            thinking, final_text = parse_deep_analysis(raw_output)
            status.update(label="✅ Анализът е готов!", state="complete", expanded=False)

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
# 2. ПРОВЕРКА НА ДОВЪРШЕНА ДОМАШНА РАБОТА (ТЕКСТ ИЛИ СНИМКА)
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
        hw_image = st.file_uploader(
            "📸 Или качи снимка на довършената домашна работа:",
            type=["png", "jpg", "jpeg", "webp"],
        )
        if hw_image is not None:
            st.image(
                hw_image,
                caption="Качена снимка на домашната работа",
                use_container_width=True,
            )
            if st.button("📥 Извлечи текст от снимката"):
                with st.spinner("Разчитам снимката на домашната работа..."):
                    extracted_hw = extract_text_from_image(
                        hw_image,
                        "Препиши точно и пълно целия текст и решения от тази снимка на ученическа домашна работа на български език.",
                    )
                if extracted_hw:
                    st.session_state["hw_text_input"] = extracted_hw
                    if show_animations:
                        st.toast("Текстът от снимката е импортиран!", icon="📸")
                else:
                    st.warning(
                        "Не успях да извлека текст автоматично. Можеш да го въведеш ръчно вдясно."
                    )

    with col_right:
        if "hw_text_input" not in st.session_state:
            st.session_state["hw_text_input"] = ""

        completed_homework = st.text_area(
            "Довършена домашна работа на ученика:",
            key="hw_text_input",
            height=290,
            placeholder="Постави тук готовото решение или текст на ученика (или го импортирай от снимка вляво)...",
        )

    if st.button("Провери довършената работа", type="primary"):
        if not completed_homework.strip():
            st.warning(
                "Моля, въведи довършената домашна работа или качи снимка и извлечи текста."
            )
        else:
            status = st.status("📝 Проверявам довършената работа...", expanded=True)
            status.write("Сверявам отговорите с условието и търся пропуски...")

            review_prompt = f"""
            Провери обстойно следната ДОВЪРШЕНА домашна работа на български език.
            Предмет: {school_subject.strip() or "Не е посочен"}
            Условие / критерии: {assignment_prompt.strip() or "Не е посочено конкретно условие"}

            Довършена работа на ученика:
            \"\"\"{completed_homework.strip()}\"\"\"

            Структурирай проверката ясно на български език:
            1. **Оценка на изпълнението** (доколко е пълна и довършена работата спрямо условието).
            2. **Открити грешки и пропуски** (конкретни грешки — логически, изчислителни, езикови или фактологически).
            3. **Как да се коригират грешките** (ясни насоки без да решаваш вместо ученика наново, ако не е нужно).
            4. **Предложение за оценка** (по скалата от 2 до 6 с кратка мотивировка).
            """

            raw_review = run_g4f_chat([{"role": "user", "content": review_prompt}], model_name)
            thinking, review_text = parse_deep_analysis(raw_review)
            status.update(label="✅ Проверката приключи!", state="complete", expanded=False)

            if show_animations:
                st.toast("Домашната работа е проверена!", icon="🎓")

            if thinking:
                with st.expander("🔍 Deep Analysis при проверката"):
                    st.write(thinking)
            st.markdown(review_text)

# =========================================================
# 3. ПОДРЕЖДАНЕ НА УЧЕНИЦИ ПО ОЦЕНКИ И НОМЕР (ТЕКСТ ИЛИ СКРИЙНШОТ)
# =========================================================
with tab3:
    st.subheader("Подреждане на ученици по оценки и номер")
    st.markdown(
        "Качи скрийншот от учителския дневник/таблица или въведи данните във формат: "
        "**`Номер - Име и фамилия - Оценка`**"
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
        if st.button("📥 Импортирай учениците от скрийншота"):
            with st.spinner("Разчитам скрийншота и подготвям списъка..."):
                imported_lines = extract_text_from_image(
                    screenshot_file,
                    "Извлечи от този скрийншот списъка с ученици и оценки. "
                    "Върни само редове на български език във формат: Номер - Име и фамилия - Оценка "
                    "(например: 1 - Иван Петров - 5.50). Без излишен текст и обяснения.",
                )
            if imported_lines:
                st.session_state["students_raw_text"] = imported_lines
                if show_animations:
                    st.toast("Данните от скрийншота са импортирани!", icon="📊")
                st.rerun()
            else:
                st.warning(
                    "Не успях да разпозная редове от скрийншота. Провери качеството на изображението или попълни полето ръчно."
                )

    default_students = """1 - Иван Петров - 5.50
2 - Мария Георгиева - 6.00
3 - Георги Димитров - 4.25
4 - Елена Стоянова - 5.75
5 - Николай Колев - 3.50"""

    if "students_raw_text" not in st.session_state:
        st.session_state["students_raw_text"] = default_students

    students_input = st.text_area(
        "Данни за учениците:",
        key="students_raw_text",
        height=180,
    )

    if st.button("Подреди списъците", type="primary"):
        parsed_rows = []
        for idx, line in enumerate(students_input.strip().splitlines(), start=1):
            clean_line = line.strip()
            if not clean_line:
                continue

            parts = [p.strip() for p in clean_line.split("-")]
            if len(parts) < 3:
                st.warning(
                    f"Ред {idx} е пропуснат (невалиден формат): `{clean_line}`"
                )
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

        if parsed_rows:
            if show_animations:
                st.balloons()
                st.toast("Списъците са подредени успешно!", icon="✅")

            df = pd.DataFrame(parsed_rows)
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("### 📉 От най-висока към най-ниска")
                by_high = df.sort_values(
                    by=["Оценка", "Номер"], ascending=[False, True]
                )
                st.dataframe(by_high, hide_index=True, use_container_width=True)

            with col2:
                st.markdown("### 📈 От най-ниска към най-висока")
                by_low = df.sort_values(by=["Оценка", "Номер"], ascending=[True, True])
                st.dataframe(by_low, hide_index=True, use_container_width=True)

            with col3:
                st.markdown("### 🔢 По номер на ученика")
                by_num = df.sort_values(by="Номер", ascending=True)
                st.dataframe(by_num, hide_index=True, use_container_width=True)
        else:
            st.info("Няма валидни данни за подреждане.")
