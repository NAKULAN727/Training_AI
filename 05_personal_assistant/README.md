# Project 5: AI Personal Assistant (Groq API + Tool Calling)

## Features
- **Global `.env` Integration**: Reads `GROQ_API_KEY` from `../.env`.
- **Groq Native Function Calling**: Automatically adds tasks, marks tasks complete, saves personal notes, checks local date/time, and summarizes your workspace via natural chat.
- **Persistent Workspace Store**: Tasks and notes are saved locally in `data/assistant_state.json` and stay synchronized between chat actions and the interactive Task/Note Board.

## Run Manually
1. Add `GROQ_API_KEY=gsk_...` to `../.env`.
2. Install dependencies manually:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run:
   ```powershell
   streamlit run app.py
   ```
