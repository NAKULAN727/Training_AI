# Project 1: AI Chatbot (Hugging Face API Key, Authentication & Conversation History)

## Training Objectives
- **Global `.env` Secret Loading**: Reads `HF_API_KEY` from the shared root `.env` (`../.env`).
- **API Authentication Verification**: Validates the token live against Hugging Face (`HfApi.whoami()`) and displays username, account type, and token role.
- **Conversation History & Context Windowing**: Maintains full multi-turn transcript in session state, sends a bounded sliding window to `InferenceClient.chat_completion(..., stream=True)`, and persists/exports sessions as JSON or Markdown.

## Architecture
- `config.py`: Resolves and loads the shared root `.env`.
- `auth.py`: Masks and authenticates Hugging Face access tokens.
- `chat_engine.py`: Sliding-window prompt builder, streaming inference, and JSON/Markdown persistence.
- `app.py`: Interactive Streamlit chat application.

## Run Manually
1. Ensure your token is set in `../.env` (`HF_API_KEY=hf_...`).
2. Install dependencies manually in your terminal:
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```powershell
   streamlit run app.py
   ```
