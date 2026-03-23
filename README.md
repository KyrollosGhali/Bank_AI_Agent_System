# Bank AI Agent System

A customer service chatbot for banking workflows built with LangChain, langchain-groq, LangGraph, and Streamlit.

## Features

- Greets customer and asks for name first.
- Welcomes customer by name and asks for today request.
- Supports tool-based services:
  - Update client information.
  - Create transaction:
    - Updates client balance in bank_clients.csv.
    - Adds a new row in client_transactions.csv.
  - Update password with verification:
    - Verify using previous password.
    - If forgotten, verify by exact last 3 transaction IDs in order.
- Conversation ending flow:
  - Detects user intent to end the chat.
  - Asks for rating from 1 to 5.
  - Saves rating in client_handles.csv under rating column.
- Saves all chat messages in per-handle CSV files under chat_logs.

## Project Structure

- Agent.py: Agent logic, LangGraph flow, tools, CSV datastore, chat logging.
- app.py: Streamlit application.
- bank_clients.csv: Main client profile and balance data.
- client_transactions.csv: Transactions history.
- client_handles.csv: Handle/email data and rating.
- .env: Environment variables.

## Requirements

- Python 3.12 recommended.
- Groq API key.

## Installation

1. Create virtual environment:

```bash
py -3.12 -m venv venv
```

2. Activate environment:

PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

CMD:

```cmd
venv\Scripts\activate.bat
```

3. Install dependencies:

```bash
pip install streamlit langchain langchain-groq langgraph python-dotenv
```

4. Add environment variable in .env:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Run

```bash
streamlit run app.py
```

## Usage Notes

- Click New Chat in the app to reset and start a fresh conversation.
- If the user ends conversation (for example: bye, end, stop), the bot asks for rating 1-5.
- If customer_id is available, rating is stored for that client in client_handles.csv.
- Chat logs are created automatically if not found.

## Data Safety Notes

- CSV files are updated directly by tools.
- Keep backups of CSV data before large tests.
- Use test rows for experiments when possible.
