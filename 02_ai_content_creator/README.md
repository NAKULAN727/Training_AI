# Project 2: AI Content Creator with Token Optimization

## Training Objectives
- **Global `.env` Integration**: Uses the single `HF_API_KEY` from `../.env`.
- **Pre-Flight Token Estimation**: Calculates baseline vs. optimized prompt tokens before sending the request.
- **Prompt Compression Techniques**:
  - Compact telegraphic system directives instead of verbose prose.
  - Filler phrase stripping and whitespace normalization.
  - Key-value structured user prompts.
  - Extractive relevance-scored context pruning capped to `max_input_tokens`.
  - Format-specific `max_tokens` output budgeting.
- **Live Optimization Lab**: Side-by-side prompt comparison + actual Hugging Face API `usage` token reporting.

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
