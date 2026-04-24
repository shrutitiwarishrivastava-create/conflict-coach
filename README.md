# Conflict Coach

A professional Streamlit + OpenAI workplace conflict coaching app.

## Features

- Socratic intake (text or voice via Whisper)
- Clarifying questions about power dynamics, behaviors, and goals
- Framework-grounded feedback (NVC / SBI / SCARF) with usable scripts
- Interactive reframing micro-training
- Helpful / Not Helpful feedback with comments
- Local SQLite logging of all interactions for research

## Run locally

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-your-key-here
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (public or private).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick this repo, set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```
   OPENAI_API_KEY = "sk-your-key-here"
   ```
5. Click **Deploy**. You'll get a permanent shareable URL.
