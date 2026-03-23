import csv
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict


@dataclass
class Paths:
	base_dir: Path
	clients_csv: Path
	handles_csv: Path
	transactions_csv: Path
	logs_dir: Path


class AgentState(TypedDict):
	messages: Annotated[list[Any], add_messages]
	phase: str
	customer_name: str
	customer_id: Optional[int]
	customer_handle: str


class ChatCSVLogger:
	def __init__(self, logs_dir: Path) -> None:
		self.logs_dir = logs_dir
		self.logs_dir.mkdir(parents=True, exist_ok=True)

	def _sanitize_handle(self, handle: str) -> str:
		raw = (handle or "unknown").strip()
		raw = raw if raw else "unknown"
		safe = re.sub(r"[^A-Za-z0-9_@-]+", "_", raw)
		return safe.lower()

	def log_message(self, handle: str, speaker: str, message: str) -> Path:
		safe_handle = self._sanitize_handle(handle)
		file_path = self.logs_dir / f"{safe_handle}.csv"
		is_new = not file_path.exists()

		with file_path.open("a", newline="", encoding="utf-8") as f:
			writer = csv.writer(f)
			if is_new:
				writer.writerow(["timestamp", "handle", "speaker", "message"])
			writer.writerow(
				[
					datetime.now().isoformat(timespec="seconds"),
					handle or "unknown",
					speaker,
					message,
				]
			)

		return file_path


class BankDataStore:
	def __init__(self, paths: Paths) -> None:
		self.paths = paths

	def _read_csv(self, file_path: Path) -> list[dict[str, str]]:
		if not file_path.exists():
			return []
		with file_path.open("r", newline="", encoding="utf-8") as f:
			return list(csv.DictReader(f))

	def _write_csv(self, file_path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
		with file_path.open("w", newline="", encoding="utf-8") as f:
			writer = csv.DictWriter(f, fieldnames=fieldnames)
			writer.writeheader()
			writer.writerows(rows)

	def _ensure_handles_schema(self, rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
		fieldnames = ["client_id", "handle", "email", "rating"]
		normalized: list[dict[str, str]] = []
		for row in rows:
			normalized.append(
				{
					"client_id": str(row.get("client_id", "")),
					"handle": str(row.get("handle", "")),
					"email": str(row.get("email", "")),
					"rating": str(row.get("rating", "")),
				}
			)
		return normalized, fieldnames

	def find_customer(self, name_or_username: str) -> Optional[dict[str, str]]:
		query = name_or_username.strip().lower()
		if not query:
			return None

		customers = self._read_csv(self.paths.clients_csv)
		exact = [
			c
			for c in customers
			if c["name"].strip().lower() == query or c["username"].strip().lower() == query
		]
		if exact:
			return exact[0]

		partial = [
			c
			for c in customers
			if query in c["name"].strip().lower() or query in c["username"].strip().lower()
		]
		if partial:
			return partial[0]

		return None

	def get_handle_by_client_id(self, client_id: int) -> str:
		handles = self._read_csv(self.paths.handles_csv)
		for row in handles:
			if str(row.get("client_id", "")).strip() == str(client_id):
				return row.get("handle", "unknown")
		return "unknown"

	def update_client_info(self, client_id: int, field: str, new_value: str) -> str:
		field = field.strip()
		if not field:
			return "Field name is required."

		bank_fields = {"name", "username", "password", "IBAN", "account_type", "balance"}
		handle_fields = {"handle", "email"}

		if field not in bank_fields and field not in handle_fields:
			return f"Unsupported field: {field}."

		if field in bank_fields:
			rows = self._read_csv(self.paths.clients_csv)
			updated = False
			for row in rows:
				if str(row.get("client_id", "")) == str(client_id):
					row[field] = str(new_value)
					updated = True
					break
			if not updated:
				return f"Client {client_id} not found in bank_clients.csv."
			fieldnames = ["client_id", "name", "username", "password", "IBAN", "account_type", "balance"]
			self._write_csv(self.paths.clients_csv, rows, fieldnames)
			return f"Client {client_id} updated successfully in bank_clients.csv (field: {field})."

		rows = self._read_csv(self.paths.handles_csv)
		rows, fieldnames = self._ensure_handles_schema(rows)
		updated = False
		for row in rows:
			if str(row.get("client_id", "")) == str(client_id):
				row[field] = str(new_value)
				updated = True
				break
		if not updated:
			rows.append(
				{
					"client_id": str(client_id),
					"handle": "unknown" if field != "handle" else str(new_value),
					"email": "unknown@example.com" if field != "email" else str(new_value),
					"rating": "",
				}
			)
		self._write_csv(self.paths.handles_csv, rows, fieldnames)
		return f"Client {client_id} updated successfully in client_handles.csv (field: {field})."

	def save_client_rating(self, client_id: int, rating: int) -> str:
		if rating < 1 or rating > 5:
			return "Rating must be between 1 and 5."

		rows = self._read_csv(self.paths.handles_csv)
		rows, fieldnames = self._ensure_handles_schema(rows)

		updated = False
		for row in rows:
			if str(row.get("client_id", "")) == str(client_id):
				row["rating"] = str(rating)
				updated = True
				break

		if not updated:
			rows.append(
				{
					"client_id": str(client_id),
					"handle": "unknown",
					"email": "unknown@example.com",
					"rating": str(rating),
				}
			)

		self._write_csv(self.paths.handles_csv, rows, fieldnames)
		return f"Rating {rating}/5 saved for client {client_id}."

	def _next_transaction_id(self, client_id: int, tx_rows: list[dict[str, str]]) -> str:
		prefix = f"T{int(client_id):02d}"
		values = []
		for row in tx_rows:
			txid = row.get("transaction_id", "")
			if txid.startswith(prefix):
				number = txid[len(prefix) :]
				if number.isdigit():
					values.append(int(number))
		next_number = (max(values) + 1) if values else 0
		return f"{prefix}{next_number:03d}"

	def _apply_balance_delta(self, current_balance: float, tx_type: str, amount: float) -> float:
		debit_types = {"withdrawal", "payment", "transfer"}
		tx_type = tx_type.lower().strip()
		if tx_type in debit_types:
			return current_balance - amount
		return current_balance + amount

	def add_transaction(self, client_id: int, tx_type: str, amount: float, merchant: str) -> str:
		if amount <= 0:
			return "Amount must be greater than zero."

		clients = self._read_csv(self.paths.clients_csv)
		client_row = None
		for row in clients:
			if str(row.get("client_id", "")) == str(client_id):
				client_row = row
				break
		if client_row is None:
			return f"Client {client_id} not found in bank_clients.csv."

		old_balance = float(client_row["balance"])
		new_balance = self._apply_balance_delta(old_balance, tx_type, amount)
		if new_balance < 0:
			return f"Insufficient funds. Current balance is {old_balance:.2f}."

		client_row["balance"] = f"{new_balance:.2f}"
		self._write_csv(
			self.paths.clients_csv,
			clients,
			["client_id", "name", "username", "password", "IBAN", "account_type", "balance"],
		)

		tx_rows = self._read_csv(self.paths.transactions_csv)
		tx_id = self._next_transaction_id(client_id, tx_rows)
		tx_rows.append(
			{
				"client_id": str(client_id),
				"transaction_id": tx_id,
				"date": datetime.now().date().isoformat(),
				"type": tx_type.lower().strip(),
				"amount": f"{amount:.2f}",
				"merchant": merchant.strip() or "unknown",
			}
		)
		self._write_csv(
			self.paths.transactions_csv,
			tx_rows,
			["client_id", "transaction_id", "date", "type", "amount", "merchant"],
		)

		return (
			f"Transaction added successfully: {tx_id}. "
			f"New balance for client {client_id}: {new_balance:.2f}."
		)

	def get_last_three_transaction_ids(self, client_id: int) -> list[str]:
		tx_rows = [
			r
			for r in self._read_csv(self.paths.transactions_csv)
			if str(r.get("client_id", "")) == str(client_id)
		]
		tx_rows.sort(key=lambda r: r.get("date", ""), reverse=True)
		return [r.get("transaction_id", "") for r in tx_rows[:3]]

	def reset_password(
		self,
		client_id: int,
		new_password: str,
		previous_password: Optional[str] = None,
		remembered_transactions: Optional[list[str]] = None,
	) -> str:
		clients = self._read_csv(self.paths.clients_csv)
		client_row = None
		for row in clients:
			if str(row.get("client_id", "")) == str(client_id):
				client_row = row
				break

		if client_row is None:
			return f"Client {client_id} not found."

		verified = False
		if previous_password and previous_password == client_row.get("password", ""):
			verified = True

		if not verified and remembered_transactions:
			given = [t.strip().upper() for t in remembered_transactions if t and t.strip()]
			expected = [t.strip().upper() for t in self.get_last_three_transaction_ids(client_id)]
			if len(given) >= 3 and given[:3] == expected:
				verified = True

		if not verified:
			expected_preview = ", ".join(self.get_last_three_transaction_ids(client_id)) or "none"
			return (
				"Verification failed. Provide correct previous password, or the exact last 3 "
				"transaction IDs in order. "
				f"Expected format example: ['T01000','T01001','T01002']. Last 3 currently are: {expected_preview}"
			)

		client_row["password"] = new_password
		self._write_csv(
			self.paths.clients_csv,
			clients,
			["client_id", "name", "username", "password", "IBAN", "account_type", "balance"],
		)
		return f"Password updated successfully for client {client_id}."


class BankSupportAgent:
	def __init__(self, base_dir: str | Path) -> None:
		load_dotenv()

		root = Path(base_dir).resolve()
		self.paths = Paths(
			base_dir=root,
			clients_csv=root / "bank_clients.csv",
			handles_csv=root / "client_handles.csv",
			transactions_csv=root / "client_transactions.csv",
			logs_dir=root / "chat_logs",
		)
		self.store = BankDataStore(self.paths)
		self.logger = ChatCSVLogger(self.paths.logs_dir)

		self.tools = self._build_tools()

		api_key = os.getenv("GROQ_API_KEY", "").strip()
		self.llm: Optional[ChatGroq] = None
		if api_key:
			self.llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
			self.llm = self.llm.bind_tools(self.tools)

		self.graph = self._build_graph()

	def _build_tools(self) -> list[Any]:
		store = self.store

		def _parse_client_id(value: Any) -> tuple[Optional[int], Optional[str]]:
			if value is None:
				return None, "client_id is required."
			try:
				return int(str(value).strip()), None
			except (ValueError, TypeError):
				return None, f"Invalid client_id: {value}. It must be an integer."

		def _parse_amount(value: Any) -> tuple[Optional[float], Optional[str]]:
			if value is None:
				return None, "amount is required."
			try:
				clean = str(value).replace(",", "").strip()
				return float(clean), None
			except (ValueError, TypeError):
				return None, f"Invalid amount: {value}. It must be a number."

		@tool
		def find_client(name_or_username: str) -> str:
			"""Find client details using full name or username."""
			customer = store.find_customer(name_or_username)
			if not customer:
				return "No client found."
			cid = int(customer["client_id"])
			handle = store.get_handle_by_client_id(cid)
			return (
				f"Client found: id={customer['client_id']}, name={customer['name']}, "
				f"username={customer['username']}, handle={handle}, "
				f"account_type={customer['account_type']}, balance={customer['balance']}"
			)

		@tool
		def update_client_information(client_id: str, field: str, new_value: str) -> str:
			"""Update a customer field in bank_clients.csv or client_handles.csv."""
			parsed_client_id, error = _parse_client_id(client_id)
			if error:
				return error
			return store.update_client_info(parsed_client_id, field, new_value)

		@tool
		def create_transaction(client_id: str, tx_type: str, amount: str, merchant: str) -> str:
			"""Create a new transaction and update client balance."""
			parsed_client_id, client_error = _parse_client_id(client_id)
			if client_error:
				return client_error
			parsed_amount, amount_error = _parse_amount(amount)
			if amount_error:
				return amount_error
			return store.add_transaction(parsed_client_id, tx_type, parsed_amount, merchant)

		@tool
		def update_password(
			client_id: str,
			new_password: str,
			previous_password: Optional[str] = None,
			remembered_transactions: Optional[list[str]] = None,
		) -> str:
			"""
			Update password after verification.
			Use previous password if known; otherwise provide exact last 3 transaction IDs in order.
			"""
			parsed_client_id, error = _parse_client_id(client_id)
			if error:
				return error

			return store.reset_password(
				client_id=parsed_client_id,
				new_password=new_password,
				previous_password=previous_password,
				remembered_transactions=remembered_transactions,
			)

		return [find_client, update_client_information, create_transaction, update_password]

	@staticmethod
	def _extract_name(text: str) -> str:
		text = (text or "").strip()
		if not text:
			return ""

		text = re.sub(r"(?i)^(my name is|i am|i'm|this is)\s+", "", text).strip()
		text = re.sub(r"[^A-Za-z\s]", " ", text)
		text = re.sub(r"\s+", " ", text).strip()
		return text.title()

	def _system_prompt(self) -> str:
		return (
			"You are a bank customer service chatbot. "
			"Follow this behavior strictly: "
			"1) First greet and ask for customer's name. "
			"2) After name is known, welcome them by name then ask their need today. "
			"3) For actions that change data, use tools. "
			"4) For password reset, verify with previous password first; "
			"if forgotten, ask for last 3 transaction IDs in order. "
			"5) If customer asks to end conversation, ask for rating from 1 to 5. "
			"6) Be concise, clear, and professional."
		)

	@staticmethod
	def _wants_to_end_conversation(text: str) -> bool:
		value = (text or "").strip().lower()
		if not value:
			return False
		end_terms = [
			"end",
			"stop",
			"quit",
			"exit",
			"bye",
			"goodbye",
			"that's all",
			"thats all",
			"finish",
			"done",
		]
		return any(term in value for term in end_terms)

	@staticmethod
	def _extract_rating(text: str) -> Optional[int]:
		match = re.search(r"\b([1-5])\b", text or "")
		if not match:
			return None
		return int(match.group(1))

	def _phase_router(self, state: AgentState) -> dict[str, Any]:
		return {}

	def _intro_node(self, state: AgentState) -> dict[str, Any]:
		return {
			"messages": [
				AIMessage(
					content=(
						"Welcome to Bank Customer Service. "
						"Please tell me your name so I can assist you."
					)
				)
			],
			"phase": "await_name",
		}

	def _welcome_node(self, state: AgentState) -> dict[str, Any]:
		last_user_text = ""
		for msg in reversed(state.get("messages", [])):
			if isinstance(msg, HumanMessage):
				last_user_text = str(msg.content)
				break

		customer_name = self._extract_name(last_user_text)
		if not customer_name:
			return {
				"messages": [AIMessage(content="Please share your name first so I can continue.")],
				"phase": "await_name",
			}

		customer = self.store.find_customer(customer_name)
		if customer:
			cid = int(customer["client_id"])
			handle = self.store.get_handle_by_client_id(cid)
			message = (
				f"Welcome, {customer['name']} ({handle}). "
				"How can I help you today?\n"
				"Available services:\n"
				"1) Update client information\n"
				"2) Create a transaction (updates balance and transactions file)\n"
				"3) Update password with verification"
			)
			return {
				"messages": [AIMessage(content=message)],
				"phase": "service",
				"customer_name": customer["name"],
				"customer_id": cid,
				"customer_handle": handle,
			}

		message = (
			f"Welcome, {customer_name}. I could not find your customer record yet. "
			"How can I help you today? If needed, share your username or client ID."
		)
		return {
			"messages": [AIMessage(content=message)],
			"phase": "service",
			"customer_name": customer_name,
		}

	def _assistant_node(self, state: AgentState) -> dict[str, Any]:
		if self.llm is None:
			return {
				"messages": [
					AIMessage(
						content=(
							"GROQ_API_KEY is missing. Add it to .env, then restart the app to use the AI assistant."
						)
					)
				]
			}

		prompt_messages = [SystemMessage(content=self._system_prompt())] + state.get("messages", [])
		try:
			response = self.llm.invoke(prompt_messages)
			return {"messages": [response]}
		except Exception as exc:
			error_text = str(exc)
			if "tool call validation failed" in error_text.lower():
				return {
					"messages": [
						AIMessage(
							content=(
								"I could not process the request format from the model. "
								"Please restate your request like: transfer 1000 to merchant X."
							)
						)
					]
				}
			return {
				"messages": [
					AIMessage(
						content=(
							"An internal error occurred while processing your request. "
							"Please try again in a moment."
						)
					)
				]
			}

	def _route_by_phase(self, state: AgentState) -> str:
		phase = state.get("phase", "intro")
		if phase == "intro":
			return "intro_node"
		if phase == "await_name":
			return "welcome_node"
		return "assistant_node"

	def _build_graph(self):
		graph_builder = StateGraph(AgentState)
		graph_builder.add_node("phase_router", self._phase_router)
		graph_builder.add_node("intro_node", self._intro_node)
		graph_builder.add_node("welcome_node", self._welcome_node)
		graph_builder.add_node("assistant_node", self._assistant_node)
		graph_builder.add_node("tools", ToolNode(self.tools))

		graph_builder.add_edge(START, "phase_router")
		graph_builder.add_conditional_edges(
			"phase_router",
			self._route_by_phase,
			{
				"intro_node": "intro_node",
				"welcome_node": "welcome_node",
				"assistant_node": "assistant_node",
			},
		)
		graph_builder.add_edge("intro_node", END)
		graph_builder.add_edge("welcome_node", END)
		graph_builder.add_conditional_edges("assistant_node", tools_condition, {"tools": "tools", END: END})
		graph_builder.add_edge("tools", "assistant_node")

		return graph_builder.compile()

	def initial_state(self) -> AgentState:
		return {
			"messages": [],
			"phase": "intro",
			"customer_name": "",
			"customer_id": None,
			"customer_handle": "unknown",
		}

	def bootstrap(self, state: AgentState) -> tuple[AgentState, list[str]]:
		new_state = self.graph.invoke(state)
		ai_replies = [
			str(m.content)
			for m in new_state.get("messages", [])
			if isinstance(m, AIMessage) and isinstance(m.content, str) and m.content.strip()
		]
		return new_state, ai_replies[-1:] if ai_replies else []

	def handle_user_message(self, state: AgentState, user_text: str) -> tuple[AgentState, list[str]]:
		phase = state.get("phase", "intro")
		if phase == "ended":
			new_state: AgentState = {
				**state,
				"messages": state.get("messages", [])
				+ [
					HumanMessage(content=user_text),
					AIMessage(content="This session has ended. Please start a new session if you need more help."),
				],
			}
			return new_state, ["This session has ended. Please start a new session if you need more help."]

		if phase == "await_rating":
			rating = self._extract_rating(user_text)
			if rating is None:
				reply = "Please rate your experience from 1 to 5 so I can close the conversation."
				new_state = {
					**state,
					"messages": state.get("messages", [])
					+ [HumanMessage(content=user_text), AIMessage(content=reply)],
				}
				return new_state, [reply]

			client_id = state.get("customer_id")
			if client_id is None:
				reply = (
					"Thank you for your rating. I could not map your account, so rating was not saved to handling file. "
					"Conversation ended."
				)
				new_state = {
					**state,
					"phase": "ended",
					"messages": state.get("messages", [])
					+ [HumanMessage(content=user_text), AIMessage(content=reply)],
				}
				return new_state, [reply]

			save_status = self.store.save_client_rating(client_id=client_id, rating=rating)
			reply = f"Thanks for rating us {rating}/5. {save_status} Conversation ended."
			new_state = {
				**state,
				"phase": "ended",
				"messages": state.get("messages", [])
				+ [HumanMessage(content=user_text), AIMessage(content=reply)],
			}
			return new_state, [reply]

		if phase == "service" and self._wants_to_end_conversation(user_text):
			reply = "Before we close, please rate your experience from 1 to 5."
			new_state = {
				**state,
				"phase": "await_rating",
				"messages": state.get("messages", [])
				+ [HumanMessage(content=user_text), AIMessage(content=reply)],
			}
			return new_state, [reply]

		start_len = len(state.get("messages", []))
		input_state: AgentState = {
			**state,
			"messages": state.get("messages", []) + [HumanMessage(content=user_text)],
		}
		try:
			new_state = self.graph.invoke(input_state)
		except Exception:
			error_reply = "I could not complete that request due to a temporary error. Please try again."
			fallback_state: AgentState = {
				**state,
				"messages": state.get("messages", [])
				+ [HumanMessage(content=user_text), AIMessage(content=error_reply)],
			}
			return fallback_state, [error_reply]

		appended = new_state.get("messages", [])[start_len:]
		ai_replies = [
			str(m.content)
			for m in appended
			if isinstance(m, AIMessage) and isinstance(m.content, str) and m.content.strip()
		]
		return new_state, ai_replies

	def current_handle(self, state: AgentState) -> str:
		handle = state.get("customer_handle", "")
		return handle if handle else "unknown"

	def log_turn(self, state: AgentState, speaker: str, text: str) -> Path:
		return self.logger.log_message(self.current_handle(state), speaker, text)
