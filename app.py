"""Streamlit interface for the local syllabus and question-paper assistant."""

import os
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from assistant_engine import TOPIC_COLUMNS, Ollama, answer, build_analysis, predict, requested_units
from documents import Input


SUBJECTS = {
    "AI": "Artificial Intelligence",
    "CN": "Computer Networks",
    "SE": "Software Engineering",
    "PM": "Project Management",
}
RESOURCE_DIR = Path(__file__).resolve().parent / "Resources"
SAMPLES = {
    "AI": ("25-26", "ai", None),
    "CN": ("15-16", "cn", None),
    "SE": ("12-13", "sepm", {"Unit 1", "Unit 2", "Unit 3", "Unit 4"}),
    "PM": ("12-13", "sepm", {"Unit 5"}),
}
FORMATS = ["pdf", "docx", "txt", "md"]
PRIORITY_NOTE = (
    "Priority uses the share of analyzed papers with a verified match. High ≥70%, "
    "Medium >40% and <70%, Low >0% and ≤40%. Unobserved means zero matches. "
    "Historical frequency gives no guarantee about future exams."
)


def sample_inputs(subject):
    pages, group, units = SAMPLES[subject]
    syllabus = RESOURCE_DIR / "syllabus.pdf"
    papers = []
    for number in (1, 2):
        path = RESOURCE_DIR / f"qp_{group}{number}.pdf"
        papers.append(Input(
            path.name, path.read_bytes(),
            ocr="force" if group == "ai" else "auto",
            spread=group == "ai" and number == 1, combined=group == "sepm",
        ))
    return Input(syllabus.name, syllabus.read_bytes(), pages, ocr="auto" if group == "cn" else "force"), papers, units


def uploaded_inputs(subject):
    prefix = f"upload-{subject}"
    syllabus = st.file_uploader("Syllabus", type=FORMATS, key=f"{prefix}-syllabus")
    papers = st.file_uploader(
        "Previous-year papers · 3–5 files", type=FORMATS, accept_multiple_files=True, key=f"{prefix}-papers",
    )
    syllabus_is_pdf = syllabus is None or syllabus.name.lower().endswith(".pdf")
    left, right = st.columns(2)
    pages = left.text_input(
        "Syllabus PDF pages (optional)", placeholder="e.g. 12-13", disabled=not syllabus_is_pdf,
        help="Enter the physical PDF page numbers for this subject when uploading a shared syllabus.",
        key=f"{prefix}-pages",
    )
    with right:
        extraction = st.selectbox(
            "PDF text extraction", ["Automatic OCR", "Force OCR", "PDF text only"], key=f"{prefix}-ocr",
        )
    selected_spreads = st.multiselect(
        "Scanned papers with two facing pages per image",
        [i for i, paper in enumerate(papers) if paper.name.lower().endswith(".pdf")],
        format_func=lambda i: papers[i].name, key=f"{prefix}-spread",
    )
    if syllabus is None:
        return None
    modes = {"Automatic OCR": "auto", "Force OCR": "force", "PDF text only": "never"}
    mode = modes[extraction]
    return (
        Input(syllabus.name, syllabus.getvalue(), pages if syllabus_is_pdf else "", mode),
        [
            Input(p.name, p.getvalue(), ocr="force" if i in selected_spreads else mode, spread=i in selected_spreads)
            for i, p in enumerate(papers)
        ],
        None,
    )


def show_points(points):
    for count, (markdown, sources) in enumerate(points, 1):
        st.markdown(markdown)
        unique = {}
        for source in sources:
            unique.setdefault(source.citation, source)
        if unique:
            citations = list(unique)
            st.caption("Source" + ("s" if len(citations) > 1 else "") + " · " + " | ".join(citations[:4])
                       + (f" · +{len(citations) - 4} more" if len(citations) > 4 else ""))
            with st.expander(f"View source excerpts{f' for point {count}' if len(points) > 1 else ''}"):
                for label, source in unique.items():
                    st.text(label)
                    st.text(source.text[:650])


def show_overview(analysis):
    values = analysis.table
    cols = st.columns(4)
    cols[0].metric("Syllabus units", values["Unit"].nunique())
    cols[1].metric("Indexed topics", len(values))
    cols[2].metric("Papers analyzed", len(analysis.paper_sources))
    cols[3].metric("Topics with matches", int((values["Total Occurrences"] > 0).sum()))
    st.subheader("Subject overview")
    unit_topics = values.drop_duplicates("Unit")[["Unit", "Topic"]].itertuples(index=False, name=None)
    overview = ", ".join(f"{topic} ({unit})" for unit, topic in unit_topics)
    st.write(f"The uploaded {analysis.subject} syllabus covers {overview}.")
    st.caption("Syllabus sources · " + " | ".join(dict.fromkeys(s.citation for s in analysis.sections)))
    for source in analysis.intro:
        preamble = re.search(r"\bpreamble\s*:\s*(.*)", source.text, re.I | re.S)
        if preamble:
            with st.expander("Course preamble"):
                st.text(preamble[1].strip())
                st.caption(source.citation)
            break
    recurring, gaps = st.columns(2)
    with recurring:
        st.subheader("Recurring topics")
        repeated = values[values["papers"] >= 2]
        if repeated.empty:
            st.write("No topic was matched in multiple papers.")
        else:
            for topic, unit, coverage in repeated[["Topic", "Unit", "Papers Appeared In"]].head(6).itertuples(index=False, name=None):
                st.write(f"**{topic}** · {unit} · {coverage} papers")
    with gaps:
        st.subheader("Syllabus topics to revisit")
        low = values[values["Priority"].isin(["Low", "Unobserved"])].tail(6)
        if low.empty:
            st.write("Across the indexed syllabus, every topic appeared in more than 40% of the papers.")
        else:
            for topic, unit, coverage in low[["Topic", "Unit", "Papers Appeared In"]].itertuples(index=False, name=None):
                st.write(f"**{topic}** · {unit} · {coverage} papers")
    st.subheader("Preparation insights")
    top = analysis.units.sort_values("Mapped Questions", ascending=False).iloc[0]
    if top["Mapped Questions"]:
        leaders = analysis.units.loc[analysis.units["Mapped Questions"] == top["Mapped Questions"], "Unit"].tolist()
        st.write(f"The most mapped questions were in {', '.join(leaders)} ({int(top['Mapped Questions'])} each). "
                 "Use recurring topics for past-paper practice and cover the rest of the syllabus in a separate pass.")
    else:
        st.write("Use the syllabus breakdown to guide revision and check the paper extracts before interpreting frequency.")
    st.caption(PRIORITY_NOTE)
    if analysis.warnings:
        with st.expander("Document processing notes", expanded=True):
            for message in analysis.warnings:
                st.write(message)


def show_syllabus(analysis):
    for unit in dict.fromkeys(section.unit for section in analysis.sections):
        with st.expander(unit, expanded=True):
            topics = [topic for topic in analysis.topics if topic.unit == unit]
            st.write(" · ".join(topic.name for topic in topics) or "No topics verified")
            for section in analysis.sections:
                if section.unit == unit:
                    st.text(section.text)
                    st.caption(section.citation)


def show_frequency(analysis, subject):
    st.caption(PRIORITY_NOTE + " One occurrence is one question or subquestion matched to one topic.")
    units = st.multiselect("Syllabus units", analysis.table["Unit"].unique(), key=f"freq-unit-{subject}")
    table = analysis.table
    if units:
        table = table[table["Unit"].isin(units)]
    st.dataframe(table[TOPIC_COLUMNS], hide_index=True, width="stretch")
    st.download_button("Download frequency CSV", table[TOPIC_COLUMNS].to_csv(index=False),
                       file_name=f"{subject}_topic_frequency.csv", mime="text/csv")
    st.subheader("Questions by syllabus unit")
    unit_table = analysis.units if not units else analysis.units[analysis.units["Unit"].isin(units)]
    st.bar_chart(unit_table, x="Unit", y="Mapped Questions", sort=False, color="#6556B8")
    st.dataframe(unit_table, hide_index=True, width="stretch")
    st.caption("The same question can count in multiple units if it covers topics in each.")
    st.subheader("Paper and session comparison")
    st.dataframe(analysis.patterns, hide_index=True, width="stretch")
    mapped = table[table["Total Occurrences"] > 0]
    if not mapped.empty:
        labels = {row.topic_id: f"{row.Topic} · {row.Unit}" for row in mapped.itertuples()}
        st.subheader("Inspect historical question matches")
        chosen = st.selectbox("Topic", labels, format_func=labels.get, key=f"frequency-topic-{subject}")
        chosen_topic = next(topic for topic in analysis.topics if topic.id == chosen)
        st.caption(f"Syllabus · {chosen_topic.source.citation}")
        for key in analysis.links.loc[analysis.links["topic_id"] == chosen, "question_id"]:
            prompt = analysis.questions[key]
            with st.expander(f"{prompt.session} · {prompt.sources[0].name} · {prompt.label}"):
                st.text(prompt.text)
                st.caption(" | ".join(source.citation for source in prompt.sources))


def show_predictions(local, analysis, subject, revision):
    st.subheader("AI-Generated / Predicted Questions")
    st.caption("Practice prompts generated from the syllabus and paper patterns. They carry no guarantee of appearing in an exam.")
    with st.form(f"predictions-form-{subject}"):
        left, right = st.columns(2)
        unit = left.selectbox("Study scope", ["All units", *analysis.table["Unit"].unique()])
        count = right.number_input("Number of questions", 1, 10, 5)
        submit = st.form_submit_button("Generate practice questions", type="primary")
    if submit:
        try:
            with st.spinner("Generating grounded practice questions…"):
                result = predict(local, analysis, unit, count)
                st.session_state[f"predictions-{revision}-{subject}"] = (len(result), count, [
                    (prompt, [topic.source]) for prompt, topic in result
                ])
        except ValueError as error:
            st.error(str(error))
    stored = st.session_state.get(f"predictions-{revision}-{subject}")
    if stored:
        generated, asked, points = stored
        if generated < asked:
            st.info(f"The local model returned {generated} distinct, syllabus-linked question(s) out of {asked} requested.")
        show_points([(f"**{index}.** {prompt}", sources) for index, (prompt, sources) in enumerate(points, 1)])


def show_chat(local, analysis, subject, revision):
    st.subheader("Ask your documents")
    st.caption("Ask about the syllabus, past-paper patterns, and topic coverage. Source excerpts appear with each answer.")
    history = st.session_state.setdefault(f"chat-{revision}-{subject}", [])
    for question, points in history:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            show_points(points)
    query = st.chat_input("e.g. Which topics are repeated most often in Unit 2?", key=f"input-{subject}", max_chars=1200)
    if query:
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your documents…"):
                    if re.search(r"\b(?:generate|predict|create|give)\b.*\b(?:likely|practice|predicted|exam.style)\b.*\bquestions?\b", query, re.I):
                        unit_scope = requested_units(query)
                        count_match = re.search(r"\b(\d{1,2})\b", query)
                        count = min(10, max(1, int(count_match[1]))) if count_match and not query[:count_match.start()].rstrip().lower().endswith(("unit", "module")) else 5
                        units = sorted(unit_scope) if unit_scope else []
                        if units and (len(units) != 1 or units[0] not in set(analysis.table["Unit"])):
                            points = [("Choose one indexed syllabus unit or ask for questions across all units.", [])]
                        else:
                            generated = predict(local, analysis, units[0] if units else "All units", count)
                            points = [("**AI-Generated / Predicted Questions**", [])]
                            points += [(f"**{i}.** {prompt}", [topic.source]) for i, (prompt, topic) in enumerate(generated, 1)]
                            if len(generated) < count:
                                points.append((f"Verified {len(generated)} distinct practice prompt(s) out of {count} requested.", []))
                    else:
                        points = answer(local, analysis, query, [question for question, _ in history[-2:]])
                show_points(points)
                history.append((query, points))
            except ValueError as error:
                st.error(str(error))


def generate_general_response(query):
    """Generate helpful response for general questions"""
    query_lower = query.lower()
    
    if any(word in query_lower for word in ["how", "use", "work"]):
        return "**How to use:** Select 3 subjects, click 'Analyze documents', then explore sections for overview, syllabus, topic frequency, practice questions, and document chat."
    elif any(word in query_lower for word in ["study", "prepare", "exam"]):
        return "**Study tips:** Focus on high-priority topics (≥70% frequency), use practice questions, review low-frequency topics, and use document chat to ask specific questions about your syllabus."
    elif any(word in query_lower for word in ["frequency", "priority"]):
        return "**Topic frequency:** High (≥70%), Medium (40-70%), Low (≤40%), Unobserved (0%). Focus on high-priority recurring topics but don't ignore other syllabus content."
    else:
        return "**I can help with:** App usage, study tips, understanding topic frequency, generating practice questions, and exam preparation strategies. Ask me a specific question!"


def main():
    st.set_page_config(page_title="Syllabus & Question-Paper Assistant", page_icon="📚", layout="wide")
    st.markdown(
        """<style>
        .block-container {max-width: 1160px; padding-top: 2.3rem; padding-bottom: 4rem;}
        .study-header {padding: 2.1rem 2.35rem; margin-bottom: 1.45rem; border-radius: 1.25rem;
          color: #fff; background: linear-gradient(120deg,#231b4b 0%,#3c2b70 62%,#5650a3 100%);}
        .study-header h1 {color: #fff; letter-spacing: -.035em; font-size: clamp(1.85rem,4vw,3.15rem);
          line-height: 1.11; padding: 0; margin: 0 0 .65rem;}
        .study-header p {color: #e7e2fa; margin: 0; line-height: 1.45;}
        div[data-testid="stMetric"] {border: 1px solid #8b78d04d; border-radius: .85rem; padding: .85rem 1rem;}
        </style>
        <div class="study-header"><h1>Syllabus &amp; Question-Paper Assistant</h1>
        <p>Trace recurring exam topics to your syllabus and ask questions backed by your documents.</p></div>""",
        unsafe_allow_html=True,
    )
    
    # Add helper chatbox
    with st.expander("💬 Ask AI Assistant for Help", expanded=False):
        st.write("Have a question about using this app or study strategies? Ask me!")
        general_query = st.text_area(
            "Your question:",
            placeholder="E.g., How do I use topic frequency? What study techniques work best?",
            key="general_chat",
            height=80
        )
        if st.button("Get Answer", key="general_ask"):
            if general_query:
                response = generate_general_response(general_query)
                st.info(response)
    
    with st.sidebar:
        st.header("Study setup")
        selected = st.multiselect(
            "Choose any three subjects", list(SUBJECTS), default=["AI", "CN", "SE"],
            format_func=SUBJECTS.get, max_selections=3,
        )
        default_docs = 0 if (RESOURCE_DIR / "syllabus.pdf").is_file() else 1
        mode = st.radio("Documents", ["Bundled sample", "Upload my documents"], index=default_docs)
        with st.expander("Local models"):
            chat = st.text_input("Ollama chat model", os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b"))
            embedding = st.text_input("Ollama embedding model", os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
            port = st.number_input("Ollama loopback port", 1, 65535, 11434)
            language = st.text_input("Tesseract language", os.getenv("TESSERACT_LANGUAGE", "eng"))
        st.caption("Documents and indexes stay in this local Streamlit session. Rebuild the dashboard after changing the study setup.")

    existing = st.session_state.get("workspace")
    if len(selected) != 3:
        st.info("Select three subjects in Study setup to continue.")
    else:
        inputs = {}
        if mode == "Bundled sample":
            st.caption("The sample includes two papers per course group. Software Engineering and Project Management share papers and are scoped to their respective syllabus units.")
        else:
            with st.expander("Upload syllabus and papers", expanded=not existing):
                for code in selected:
                    st.subheader(SUBJECTS[code])
                    inputs[code] = uploaded_inputs(code)
        if st.button("Analyze documents", type="primary"):
            built = {}
            status = st.empty()
            try:
                if mode == "Bundled sample":
                    inputs = {code: sample_inputs(code) for code in selected}
                for code in selected:
                    if inputs[code] is None:
                        raise ValueError(f"Add a syllabus and 3–5 question papers for {SUBJECTS[code]}.")
                    syllabus, papers, _ = inputs[code]
                    if mode != "Bundled sample" and not 3 <= len(papers) <= 5:
                        raise ValueError(f"Upload 3–5 question papers for {SUBJECTS[code]}.")
                    if len({paper.digest for paper in papers}) != len(papers) or syllabus.digest in {paper.digest for paper in papers}:
                        raise ValueError(f"Use distinct syllabus and paper files for {SUBJECTS[code]}.")
                local = Ollama(chat, embedding, port)
                local.check()
                for code in selected:
                    built[code] = build_analysis(
                        local, SUBJECTS[code], *inputs[code],
                        language=language.strip() or "eng", progress=status.info,
                    )
                if existing:
                    for item in existing["analyses"].values():
                        item.close()
                    for key in list(st.session_state):
                        if key.startswith(("predictions-", "chat-")):
                            del st.session_state[key]
                existing = {
                    "analyses": built, "model": (chat, embedding, port),
                    "revision": (existing["revision"] + 1) if existing else 1, "mode": mode,
                }
                st.session_state["workspace"] = existing
                status.success("The three subject dashboards are ready.")
            except Exception as error:
                for item in built.values():
                    item.close()
                status.error(str(error))
    if not existing:
        st.info("Choose your documents, then analyze them to open the subject dashboard.")
        return

    analyses = existing["analyses"]
    st.subheader("Subject dashboard")
    st.dataframe(pd.DataFrame([
        {
            "Subject": analysis.subject, "Syllabus units": analysis.table["Unit"].nunique(),
            "Papers analyzed": len(analysis.paper_sources), "Indexed topics": len(analysis.table),
            "Recurring topics": int((analysis.table["papers"] >= 2).sum()),
        }
        for analysis in analyses.values()
    ]), hide_index=True, width="stretch")
    code = st.radio("Open subject", list(analyses), format_func=SUBJECTS.get, horizontal=True)
    section = st.radio(
        "Subject view",
        ["Overview", "Syllabus", "Topic frequency", "Practice questions", "Document chat"],
        horizontal=True, label_visibility="collapsed",
    )
    analysis = analyses[code]
    local = Ollama(*existing["model"])
    if section == "Overview":
        show_overview(analysis)
    elif section == "Syllabus":
        show_syllabus(analysis)
    elif section == "Topic frequency":
        show_frequency(analysis, code)
    elif section == "Practice questions":
        show_predictions(local, analysis, code, existing["revision"])
    else:
        show_chat(local, analysis, code, existing["revision"])


if __name__ == "__main__":
    main()
