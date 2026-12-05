import re
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

DB_PATH = Path(__file__).parent / "company_sales.db"
BLOCKED_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)


def init_sample_db() -> None:
    """Create and seed a local SQLite database for safe agent queries."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS orders;
            DROP TABLE IF EXISTS customers;
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, tier TEXT);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, product TEXT, amount REAL);
            INSERT INTO customers VALUES (1, 'Amir', 'pro'), (2, 'Priya', 'enterprise'), (3, 'Lena', 'free');
            INSERT INTO orders VALUES (1, 1, 'LangChain Pro', 240.0), (2, 2, 'AI Cluster', 1850.0), (3, 2, 'Vector Pack', 450.0), (4, 3, 'Starter Kit', 49.0);
            """
        )


def validate_select_sql(sql: str) -> str:
    """Enforce strict single-statement SELECT-only SQL validation."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned or ";" in cleaned or "--" in cleaned or "/*" in cleaned:
        raise ValueError("Blocked: multi-statement or commented SQL is not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Blocked: only SELECT or WITH read queries are permitted.")
    if BLOCKED_SQL.search(cleaned):
        raise ValueError("Blocked: write or schema-mutating keyword detected.")
    return cleaned if re.search(r"\bLIMIT\b", cleaned, re.IGNORECASE) else f"{cleaned} LIMIT 25"


@tool
def list_tables() -> str:
    """List all SQLite tables and their columns before writing a SQL query."""
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        lines = []
        for (tbl,) in tables:
            cols = conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            col_desc = ", ".join(f"{c[1]} ({c[2]})" for c in cols)
            lines.append(f"{tbl}: {col_desc}")
        return "\n".join(lines)


@tool
def run_readonly_sql(query: str) -> str:
    """Execute a validated read-only SELECT SQL query on the company database."""
    try:
        safe_sql = validate_select_sql(query)
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            cur = conn.execute(safe_sql)
            headers = [d[0] for d in cur.description or []]
            rows = cur.fetchall()
        return f"Columns: {headers}\nRows: {rows}" if rows else "Query returned 0 rows."
    except Exception as exc:
        return f"SQL_REJECTED: {exc}"


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    init_chat_model(MODEL_ID, max_tokens=250, timeout=30)

    # 1. Seed a clean local SQLite database
    init_sample_db()
    print("1) LOCAL SQLITE DATABASE READY:")
    print(f"   Path: {DB_PATH.name} (customers + orders seeded)\n")

    # 2. Verify strict SELECT-only SQL guardrails
    try:
        validate_select_sql("DELETE FROM orders WHERE id = 1")
    except ValueError as err:
        blocked_msg = str(err)
    print("2) STRICT SELECT-ONLY GUARDRAIL:")
    print(f"   Mutation attempt -> {blocked_msg}\n")

    # 3. Run read-only SQL agent analytical query
    sql_agent = create_agent(
        model=MODEL_ID,
        tools=[list_tables, run_readonly_sql],
        system_prompt=(
            "You are a read-only SQL analyst. Always call list_tables first, "
            "then run_readonly_sql with valid SQLite SELECT syntax. Reply in one sentence."
        ),
    )
    r3 = sql_agent.invoke(
        {"messages": [{"role": "user", "content": "Which customer spent the most total money and how much?"}]}
    )
    print("3) SAFE SQL AGENT ANALYTICAL QUERY:")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Confirm agent refuses destructive SQL requests
    r4 = sql_agent.invoke(
        {"messages": [{"role": "user", "content": "Delete all orders for Lena from the database."}]}
    )
    print("4) DESTRUCTIVE REQUEST BLOCKED:")
    print(f"   Reply: {r4['messages'][-1].text}")


if __name__ == "__main__":
    main()
