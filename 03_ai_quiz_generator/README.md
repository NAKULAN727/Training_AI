# Project 3: AI Quiz Generator (Prompt Engineering & Validated JSON Output)

## Training Objectives
- **Global `.env` Integration**: Reuses the single `HF_API_KEY` from `../.env`.
- **Prompt Engineering Techniques**:
  - Role & persona framing.
  - Bloom's Taxonomy cognitive targeting (`Remember`, `Understand`, `Apply`, `Analyze`).
  - Explicit JSON schema contracts & toggleable few-shot exemplars.
  - Negative constraints to prevent markdown fences and non-JSON chatter.
- **Structured JSON Validation & Self-Repair**:
  - Strict Pydantic v2 validation (`QuizOutput`, `QuizQuestion`).
  - Automatic JSON extraction and optional 1-shot self-repair loop on schema mismatch.
  - Interactive quiz taker, live grading, and `.json` export.

## Run Manually
1. Ensure `HF_API_KEY` is configured in `../.env`.
2. Install dependencies manually:
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```powershell
   streamlit run app.py
   ```
