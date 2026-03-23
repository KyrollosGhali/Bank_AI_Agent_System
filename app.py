from pathlib import Path

import streamlit as st

from Agent import BankSupportAgent


st.set_page_config(page_title="Bank AI Agent", page_icon="🏦", layout="centered")
st.title("Bank Customer Service Chatbot")
st.caption("Built with LangChain + LangGraph + Groq")

def get_agent() -> BankSupportAgent:
	return BankSupportAgent(base_dir=Path(__file__).resolve().parent)


def reset_chat_session() -> None:
	st.session_state.agent_state = st.session_state.agent.initial_state()
	st.session_state.chat_messages = []
	new_state, replies = st.session_state.agent.bootstrap(st.session_state.agent_state)
	st.session_state.agent_state = new_state
	for reply in replies:
		st.session_state.chat_messages.append({"role": "assistant", "content": reply})
		st.session_state.agent.log_turn(st.session_state.agent_state, "assistant", reply)


def ensure_session_initialized() -> None:
	if "agent" not in st.session_state:
		st.session_state.agent = get_agent()

	if "agent_state" not in st.session_state:
		st.session_state.agent_state = st.session_state.agent.initial_state()

	if "chat_messages" not in st.session_state:
		st.session_state.chat_messages = []

	if not st.session_state.chat_messages:
		new_state, replies = st.session_state.agent.bootstrap(st.session_state.agent_state)
		st.session_state.agent_state = new_state
		for reply in replies:
			st.session_state.chat_messages.append({"role": "assistant", "content": reply})
			st.session_state.agent.log_turn(st.session_state.agent_state, "assistant", reply)


ensure_session_initialized()

col_left, col_right = st.columns([3, 1])
with col_right:
	if st.button("New Chat", use_container_width=True):
		reset_chat_session()
		st.rerun()

for msg in st.session_state.chat_messages:
	with st.chat_message(msg["role"]):
		st.markdown(msg["content"])


user_input = st.chat_input("Type your message...")
if user_input:
	st.session_state.chat_messages.append({"role": "user", "content": user_input})
	st.session_state.agent.log_turn(st.session_state.agent_state, "user", user_input)

	with st.chat_message("user"):
		st.markdown(user_input)

	new_state, replies = st.session_state.agent.handle_user_message(
		st.session_state.agent_state,
		user_input,
	)
	st.session_state.agent_state = new_state

	if not replies:
		replies = ["I am here to help. Could you please clarify your request?"]

	for reply in replies:
		st.session_state.chat_messages.append({"role": "assistant", "content": reply})
		st.session_state.agent.log_turn(st.session_state.agent_state, "assistant", reply)
		with st.chat_message("assistant"):
			st.markdown(reply)
