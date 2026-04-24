import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from openai import OpenAI

# ---------- Configuration ----------

DB_PATH = Path("data/coaching.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Conflict Coach",
    page_icon=None,
    layout="centered",
    initial_sidebar_state="collapsed",
)

MODEL_CHAT = os.environ.get("CONFLICT_COACH_CHAT_MODEL", "gpt-5.4")
MODEL_TRANSCRIBE = os.environ.get("CONFLICT_COACH_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")


# ---------- Database ----------

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                framework TEXT,
                initial_issue TEXT,
                clarifying_questions TEXT,
                clarifying_answers TEXT,
                strategy TEXT,
                micro_training TEXT,
                user_reframe TEXT,
                reframe_evaluation TEXT
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                rating TEXT NOT NULL,
                comment TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload TEXT
            );
            """
        )


def log_event(event_type: str, payload: dict | None = None):
    sid = st.session_state.get("session_id")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO events (session_id, created_at, event_type, payload) VALUES (?, ?, ?, ?)",
            (sid, datetime.utcnow().isoformat(), event_type, json.dumps(payload or {})),
        )


def upsert_session(**fields):
    sid = st.session_state.session_id
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT session_id FROM sessions WHERE session_id = ?", (sid,)
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO sessions (session_id, created_at) VALUES (?, ?)",
                (sid, datetime.utcnow().isoformat()),
            )
        if fields:
            cols = ", ".join(f"{k} = ?" for k in fields.keys())
            vals = list(fields.values()) + [sid]
            conn.execute(f"UPDATE sessions SET {cols} WHERE session_id = ?", vals)


def save_feedback(rating: str, comment: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO feedback (session_id, created_at, rating, comment) VALUES (?, ?, ?, ?)",
            (st.session_state.session_id, datetime.utcnow().isoformat(), rating, comment),
        )


# ---------- OpenAI client ----------

@st.cache_resource
def get_client() -> OpenAI | None:
    # Prefer the Replit-managed OpenAI integration if available; fall back
    # to a user-supplied OPENAI_API_KEY.
    base_url = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL")
    integration_key = os.environ.get("AI_INTEGRATIONS_OPENAI_API_KEY")
    if base_url and integration_key:
        return OpenAI(api_key=integration_key, base_url=base_url)
    user_key = os.environ.get("OPENAI_API_KEY")
    if user_key:
        return OpenAI(api_key=user_key)
    return None


def chat_json(system: str, user: str, schema_hint: str) -> dict:
    """Call the chat API and return parsed JSON."""
    client = get_client()
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    resp = client.chat.completions.create(
        model=MODEL_CHAT,
        response_format={"type": "json_object"},
        max_completion_tokens=8192,
        messages=[
            {"role": "system", "content": system + "\n\nReturn only valid JSON matching this shape:\n" + schema_hint},
            {"role": "user", "content": user},
        ],
    )
    return json.loads(resp.choices[0].message.content)


def transcribe_audio(file_bytes: bytes, filename: str = "audio.webm") -> str:
    client = get_client()
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    import io

    bio = io.BytesIO(file_bytes)
    bio.name = filename
    result = client.audio.transcriptions.create(
        model=MODEL_TRANSCRIBE,
        file=bio,
    )
    return result.text


# ---------- Prompts ----------

SYS_INTAKE = """You are a neutral, evidence-based workplace conflict coach.
You do NOT give advice yet. Your only job in this turn is to ask 2-3 targeted clarifying
questions that will help you understand:
1) Power dynamics (titles, reporting lines, tenure, formal vs informal authority).
2) Specific observable behaviors (what was said or done, when, in what context).
3) The user's actual goal (repair the relationship, set a boundary, escalate, exit, etc.).

Pick the SINGLE coaching framework most appropriate to this situation:
- "NVC" (Nonviolent Communication) for emotionally charged interpersonal ruptures.
- "SBI" (Situation-Behavior-Impact) for direct feedback to a peer or report.
- "SCARF" (Status, Certainty, Autonomy, Relatedness, Fairness) for status/threat-driven dynamics,
  cross-team friction, or change-management conflicts.

Tone: professional, grounded, objective. No fluff, no validation theater, no emojis."""

SCHEMA_INTAKE = """{
  "framework": "NVC" | "SBI" | "SCARF",
  "framework_rationale": "one sentence on why this framework fits",
  "questions": ["q1", "q2", "q3"]   // 2 or 3 questions, each one short and specific
}"""

SYS_STRATEGY = """You are a neutral, evidence-based workplace conflict coach.
You have an issue description and the user's answers to your clarifying questions.

Produce a strategy STRICTLY rooted in the chosen framework (NVC, SBI, or SCARF).
No generic advice. No "consider talking to HR" filler. No emojis. No therapeutic platitudes.

Output sections:
1) Diagnosis: 2-4 sentences naming the dynamic in framework terms.
2) Framework breakdown: structured per the framework.
   - NVC: observation, feeling, need, request.
   - SBI: situation, behavior, impact (and a clean ask).
   - SCARF: which dimensions are threatened/rewarded for each party, and the leverage point.
3) Script: a verbatim, ready-to-use script the user can speak or send.
   - 90-180 words.
   - First person, conversational, professional.
   - Includes a clear ask and a specific next step.
4) Likely responses and how to handle them: 2-3 short bullets.
5) Risks and what to avoid: 2-3 short bullets."""

SCHEMA_STRATEGY = """{
  "diagnosis": "string",
  "framework": "NVC" | "SBI" | "SCARF",
  "framework_breakdown": { "<key>": "string", ... },
  "script": "string",
  "likely_responses": ["string", ...],
  "risks": ["string", ...]
}"""

SYS_TRAINING = """You are designing a 60-second micro-training reframing exercise for the user,
tied DIRECTLY to their specific situation and the chosen framework.

Give the user:
- A "thought" they are likely having about the other person or themselves (a real, ungenerous one).
- A clear instruction to rewrite that thought using the framework's lens
  (e.g., NVC: separate observation from evaluation; SBI: replace judgment with behavior;
  SCARF: name the threatened dimension instead of the person's character).
- A short example of a strong reframe (1 sentence).

No emojis. No fluff."""

SCHEMA_TRAINING = """{
  "unhelpful_thought": "string",
  "instruction": "string",
  "example_reframe": "string"
}"""

SYS_EVALUATE = """You are evaluating the user's reframe attempt against the framework.
Be direct and specific. 2-4 sentences. Name what works, what is still evaluative/judgmental,
and one concrete edit. No emojis. No flattery."""


# ---------- State ----------

def init_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    st.session_state.setdefault("step", "intake")  # intake | clarify | strategy | training | done
    st.session_state.setdefault("issue", "")
    st.session_state.setdefault("framework", None)
    st.session_state.setdefault("framework_rationale", "")
    st.session_state.setdefault("questions", [])
    st.session_state.setdefault("answers", [])
    st.session_state.setdefault("strategy", None)
    st.session_state.setdefault("training", None)
    st.session_state.setdefault("reframe_eval", None)
    st.session_state.setdefault("feedback_saved", False)


def reset_session():
    sid = str(uuid.uuid4())
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.session_state.session_id = sid
    init_state()


# ---------- UI helpers ----------

def header():
    st.title("Conflict Coach")
    st.caption("Evidence-based coaching for difficult professional conversations.")


def require_api_key() -> bool:
    if get_client() is None:
        st.error(
            "OpenAI access is not configured. Set up the Replit OpenAI integration "
            "or add OPENAI_API_KEY in the Secrets pane and refresh."
        )
        return False
    return True


# ---------- Steps ----------

def step_intake():
    st.subheader("1. Describe the situation")
    st.write(
        "Briefly describe the conflict in your own words. Include who is involved, "
        "what happened, and where you are stuck. You can type or record."
    )

    tab_text, tab_voice = st.tabs(["Type", "Record"])

    with tab_text:
        issue = st.text_area(
            "What is going on?",
            value=st.session_state.issue,
            height=180,
            placeholder="e.g. My manager publicly corrected me in our team standup yesterday...",
            label_visibility="collapsed",
        )
        if st.button("Continue", type="primary", use_container_width=True, key="text_submit"):
            if not issue.strip():
                st.warning("Please describe the situation first.")
            elif not require_api_key():
                pass
            else:
                st.session_state.issue = issue.strip()
                run_intake()

    with tab_voice:
        st.write("Record a short voice note. We will transcribe it with Whisper.")
        audio = st.audio_input("Record your situation", label_visibility="collapsed")
        if audio is not None:
            if st.button("Transcribe and continue", type="primary", use_container_width=True, key="voice_submit"):
                if not require_api_key():
                    return
                with st.spinner("Transcribing..."):
                    try:
                        text = transcribe_audio(audio.getvalue(), filename="recording.wav")
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")
                        return
                if not text.strip():
                    st.warning("We could not hear anything. Please try again.")
                    return
                st.session_state.issue = text.strip()
                log_event("voice_transcribed", {"chars": len(text)})
                run_intake()


def run_intake():
    upsert_session(initial_issue=st.session_state.issue)
    log_event("intake_submitted", {"chars": len(st.session_state.issue)})
    with st.spinner("Reading your situation and selecting an approach..."):
        try:
            data = chat_json(SYS_INTAKE, st.session_state.issue, SCHEMA_INTAKE)
        except Exception as e:
            st.error(f"Could not generate clarifying questions: {e}")
            return
    st.session_state.framework = data.get("framework")
    st.session_state.framework_rationale = data.get("framework_rationale", "")
    st.session_state.questions = [q for q in data.get("questions", []) if q][:3]
    st.session_state.answers = ["" for _ in st.session_state.questions]
    upsert_session(
        framework=st.session_state.framework,
        clarifying_questions=json.dumps(st.session_state.questions),
    )
    st.session_state.step = "clarify"
    st.rerun()


def step_clarify():
    st.subheader("2. A few clarifying questions")
    st.caption(
        f"Framework: **{st.session_state.framework}** — {st.session_state.framework_rationale}"
    )
    with st.expander("Your situation", expanded=False):
        st.write(st.session_state.issue)

    answers = []
    for i, q in enumerate(st.session_state.questions):
        a = st.text_area(
            f"Q{i + 1}. {q}",
            value=st.session_state.answers[i] if i < len(st.session_state.answers) else "",
            key=f"answer_{i}",
            height=100,
        )
        answers.append(a)

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Back", use_container_width=True):
            st.session_state.step = "intake"
            st.rerun()
    with col2:
        if st.button("Get strategy", type="primary", use_container_width=True):
            if not all(a.strip() for a in answers):
                st.warning("Please answer each question, even briefly.")
                return
            st.session_state.answers = [a.strip() for a in answers]
            run_strategy()


def run_strategy():
    upsert_session(clarifying_answers=json.dumps(st.session_state.answers))
    log_event("clarify_submitted")
    user_payload = (
        f"Framework: {st.session_state.framework}\n\n"
        f"Issue:\n{st.session_state.issue}\n\n"
        + "\n".join(
            f"Q: {q}\nA: {a}"
            for q, a in zip(st.session_state.questions, st.session_state.answers)
        )
    )
    with st.spinner("Building your strategy..."):
        try:
            strategy = chat_json(SYS_STRATEGY, user_payload, SCHEMA_STRATEGY)
            training = chat_json(SYS_TRAINING, user_payload, SCHEMA_TRAINING)
        except Exception as e:
            st.error(f"Could not build strategy: {e}")
            return
    st.session_state.strategy = strategy
    st.session_state.training = training
    upsert_session(
        strategy=json.dumps(strategy),
        micro_training=json.dumps(training),
    )
    log_event("strategy_generated")
    st.session_state.step = "strategy"
    st.rerun()


def render_strategy(strategy: dict):
    st.markdown(f"**Framework:** {strategy.get('framework', st.session_state.framework)}")
    st.markdown("**Diagnosis**")
    st.write(strategy.get("diagnosis", ""))

    breakdown = strategy.get("framework_breakdown", {}) or {}
    if breakdown:
        st.markdown("**Framework breakdown**")
        for k, v in breakdown.items():
            st.markdown(f"- **{k.replace('_', ' ').title()}:** {v}")

    st.markdown("**Script you can use**")
    st.code(strategy.get("script", ""), language="markdown")

    likely = strategy.get("likely_responses") or []
    if likely:
        st.markdown("**Likely responses and how to handle them**")
        for b in likely:
            st.markdown(f"- {b}")

    risks = strategy.get("risks") or []
    if risks:
        st.markdown("**Risks and what to avoid**")
        for b in risks:
            st.markdown(f"- {b}")


def step_strategy():
    st.subheader("3. Your strategy")
    render_strategy(st.session_state.strategy)
    st.divider()
    if st.button("Continue to micro-training", type="primary", use_container_width=True):
        st.session_state.step = "training"
        st.rerun()


def step_training():
    st.subheader("4. Micro-training: reframe the thought")
    t = st.session_state.training or {}
    st.markdown("**Unhelpful thought you may be holding:**")
    st.info(t.get("unhelpful_thought", ""))
    st.markdown("**Your task**")
    st.write(t.get("instruction", ""))

    reframe = st.text_area(
        "Write your reframe",
        height=120,
        key="reframe_input",
        placeholder="Rewrite the thought using the framework lens...",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Back to strategy", use_container_width=True):
            st.session_state.step = "strategy"
            st.rerun()
    with col2:
        if st.button("Evaluate my reframe", type="primary", use_container_width=True):
            if not reframe.strip():
                st.warning("Write a reframe first.")
                return
            if not require_api_key():
                return
            with st.spinner("Evaluating..."):
                try:
                    client = get_client()
                    resp = client.chat.completions.create(
                        model=MODEL_CHAT,
                        max_completion_tokens=8192,
                        messages=[
                            {"role": "system", "content": SYS_EVALUATE},
                            {
                                "role": "user",
                                "content": (
                                    f"Framework: {st.session_state.framework}\n"
                                    f"Original thought: {t.get('unhelpful_thought', '')}\n"
                                    f"User reframe: {reframe.strip()}\n"
                                    f"Reference example: {t.get('example_reframe', '')}"
                                ),
                            },
                        ],
                    )
                    evaluation = resp.choices[0].message.content
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")
                    return
            st.session_state.reframe_eval = evaluation
            upsert_session(
                user_reframe=reframe.strip(),
                reframe_evaluation=evaluation,
            )
            log_event("reframe_evaluated")
            st.session_state.step = "done"
            st.rerun()


def step_done():
    st.subheader("Your strategy")
    render_strategy(st.session_state.strategy)

    st.divider()
    st.subheader("Reframe evaluation")
    t = st.session_state.training or {}
    with st.expander("Original unhelpful thought", expanded=False):
        st.write(t.get("unhelpful_thought", ""))
    st.write(st.session_state.reframe_eval or "")
    with st.expander("Reference example reframe", expanded=False):
        st.write(t.get("example_reframe", ""))

    st.divider()
    feedback_block()

    st.divider()
    if st.button("Start a new session", use_container_width=True):
        log_event("new_session_clicked")
        reset_session()
        st.rerun()


def feedback_block():
    st.subheader("Was this helpful?")
    if st.session_state.feedback_saved:
        st.success("Thank you. Your feedback was recorded.")
        return

    col1, col2 = st.columns(2)
    rating = st.session_state.get("pending_rating")
    with col1:
        if st.button("Helpful", use_container_width=True):
            st.session_state.pending_rating = "helpful"
            st.rerun()
    with col2:
        if st.button("Not helpful", use_container_width=True):
            st.session_state.pending_rating = "not_helpful"
            st.rerun()

    if rating:
        st.caption(f"Selected: {rating.replace('_', ' ')}")
        comment = st.text_area(
            "What could be better?",
            key="feedback_comment",
            height=100,
            placeholder="Optional. Tell us what to improve.",
        )
        if st.button("Submit feedback", type="primary", use_container_width=True):
            save_feedback(rating, comment.strip())
            log_event("feedback_submitted", {"rating": rating, "has_comment": bool(comment.strip())})
            st.session_state.feedback_saved = True
            st.session_state.pending_rating = None
            st.rerun()


# ---------- Sidebar (research export) ----------

def sidebar():
    with st.sidebar:
        st.markdown("### Research")
        st.caption("All sessions, events, and feedback are logged locally to SQLite.")
        if st.button("Export sessions CSV"):
            export_csv("sessions")
        if st.button("Export feedback CSV"):
            export_csv("feedback")
        if st.button("Export events CSV"):
            export_csv("events")


def export_csv(table: str):
    import pandas as pd

    with get_conn() as conn:
        df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    if df.empty:
        st.sidebar.info(f"No rows in {table} yet.")
        return
    csv = df.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        f"Download {table}.csv",
        data=csv,
        file_name=f"{table}.csv",
        mime="text/csv",
    )


# ---------- Main ----------

def progress_indicator():
    steps = ["Intake", "Clarify", "Strategy", "Training", "Review"]
    current = {"intake": 0, "clarify": 1, "strategy": 2, "training": 3, "done": 4}[
        st.session_state.step
    ]
    st.progress((current) / (len(steps) - 1), text=f"Step {current + 1} of {len(steps)}: {steps[current]}")


def main():
    init_db()
    init_state()
    header()
    sidebar()
    progress_indicator()
    st.write("")

    step = st.session_state.step
    if step == "intake":
        step_intake()
    elif step == "clarify":
        step_clarify()
    elif step == "strategy":
        step_strategy()
    elif step == "training":
        step_training()
    elif step == "done":
        step_done()


if __name__ == "__main__":
    main()
