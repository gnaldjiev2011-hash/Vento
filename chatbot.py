import re
from g4f.client import Client
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Училищен AI Асистент (g4f)", layout="wide")
st.title("🎓 Училищен AI Асистент с `g4f`")

# Инициализиране на g4f клиента (без API ключ)
client = Client()

with st.sidebar:
    st.header("Настройки на модела")
    model_name = st.selectbox(
        "Избери модел:",
        ["deepseek-r1", "deepseek-v3", "gpt-4o", "gpt-4.1", "auto"],
        index=0,
        help="deepseek-r1 е подходящ за Deep Analysis и стъпково разсъждение.",
    )
    st.caption(
        "Забележка: Безплатните доставчици в g4f се променят динамично. Ако даден модел върне грешка, смени го от списъка."
    )


def parse_deep_analysis(response_text: str):
    """Отделя <think>...</think> блока за Deep Analysis от финалния отговор."""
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


def run_g4f_chat(messages: list[dict]) -> str:
    """Изпраща заявки към g4f Client."""
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            web_search=False,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        return f"Грешка при заявката към `g4f`: {exc}\n\nСмени модела (например на `gpt-4o` или `auto`) и опитай пак."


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
            with st.spinner("Извършвам Deep Analysis..."):
                payload = [
                    {
                        "role": "system",
                        "content": (
                            "Ти си аналитичен асистент на български език. "
                            "Прави задълбочен разбор стъпка по стъпка, провери логиката, "
                            "изведи ключови изводи и дай ясен краен отговор."
                        ),
                    }
                ] + [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_history
                ]

                raw_output = run_g4f_chat(payload)
                thinking, final_text = parse_deep_analysis(raw_output)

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
            height=150,
            placeholder="Постави условието на задачата или темата...",
        )
    with col_right:
        completed_homework = st.text_area(
            "Довършена домашна работа на ученика:",
            height=218,
            placeholder="Постави тук готовото решение или текст на ученика...",
        )

    if st.button("Провери довършената работа", type="primary"):
        if not completed_homework.strip():
            st.warning("Моля, въведи довършената домашна работа на ученика.")
        else:
            with st.spinner("Анализирам и проверявам домашната работа..."):
                review_prompt = f"""
                Провери обстойно следната ДОВЪРШЕНА домашна работа на български език.
                Предмет: {school_subject.strip() or "Не е посочен"}
                Условие / критерии: {assignment_prompt.strip() or "Не е посочено конкретно условие"}

                Довършена работа на ученика:
                \"\"\"{completed_homework.strip()}\"\"\"

                Структурирай проверката ясно:
                1. **Оценка на изпълнението** (доколко е пълна и довършена работата спрямо условието).
                2. **Открити грешки и пропуски** (конкретни грешки — логически, изчислителни, езикови или фактологически).
                3. **Как да се коригират грешките** (ясни насоки без да решаваш вместо ученика наново, ако не е нужно).
                4. **Предложение за оценка** (по скалата от 2 до 6 с кратка мотивировка).
                """

                raw_review = run_g4f_chat([{"role": "user", "content": review_prompt}])
                thinking, review_text = parse_deep_analysis(raw_review)

                if thinking:
                    with st.expander("🔍 Deep Analysis при проверката"):
                        st.write(thinking)
                st.markdown(review_text)

# =========================================================
# 3. ПОДРЕЖДАНЕ НА УЧЕНИЦИ ПО ОЦЕНКИ И НОМЕР
# =========================================================
with tab3:
    st.subheader("Подреждане на ученици по оценки и номер")
    st.markdown(
        "Въведи всеки ученик на нов ред във формат: **`Номер - Име и фамилия - Оценка`**"
    )

    default_students = """1 - Иван Петров - 5.50
2 - Мария Георгиева - 6.00
3 - Георги Димитров - 4.25
4 - Елена Стоянова - 5.75
5 - Николай Колев - 3.50"""

    students_input = st.text_area(
        "Данни за учениците:", value=default_students, height=180
    )

    if st.button("Подреди списъците"):
        parsed_rows = []
        for idx, line in enumerate(students_input.strip().splitlines(), start=1):
            clean_line = line.strip()
            if not clean_line:
                continue

            parts = [p.strip() for p in clean_line.split("-")]
            if len(parts) < 3:
                st.warning(f"Ред {idx} е пропуснат (невалиден формат): `{clean_line}`")
                continue

            # Първата част е номер, последната е оценка, а всичко между тях е името на ученика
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
