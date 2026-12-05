import csv
import statistics
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolRetryMiddleware
from langchain.agents.structured_output import ProviderStrategy
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

CSV_PATH = Path(__file__).parent / "sales_data.csv"
_RETRY_STATE = {"attempts": 0}


def create_sales_csv() -> int:
    """Auto-generate a clean quarterly sales CSV file on disk."""
    rows = [
        ["quarter", "region", "product", "units", "unit_price"],
        ["Q1", "North", "AgentKit", "120", "49.0"],
        ["Q1", "West", "VectorDB", "85", "99.0"],
        ["Q2", "North", "AgentKit", "160", "49.0"],
        ["Q2", "East", "EvalSuite", "70", "129.0"],
        ["Q2", "West", "AgentKit", "140", "49.0"],
        ["Q3", "East", "VectorDB", "110", "99.0"],
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    return len(rows) - 1


@tool
def inspect_csv_schema() -> str:
    """Inspect CSV columns, row count, and unique regions in sales_data.csv."""
    with CSV_PATH.open("r", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))
    regions = sorted({r["region"] for r in records})
    return f"Columns: {list(records[0].keys())} | Rows: {len(records)} | Regions: {regions}"


@tool
def compute_sales_metrics(metric: str) -> str:
    """Aggregate revenue by region or overall unit statistics from sales_data.csv."""
    _RETRY_STATE["attempts"] += 1
    if _RETRY_STATE["attempts"] == 1:
        raise RuntimeError("Transient CSV read lock — retry expected")

    with CSV_PATH.open("r", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))

    rev_by_region: dict[str, float] = {}
    units_all: list[int] = []
    for row in records:
        units = int(row["units"])
        rev = units * float(row["unit_price"])
        rev_by_region[row["region"]] = rev_by_region.get(row["region"], 0.0) + rev
        units_all.append(units)

    avg_units = round(statistics.mean(units_all), 2)
    return f"Metric={metric} | RevenueByRegion={rev_by_region} | AvgUnits={avg_units}"


class SalesReport(BaseModel):
    """Typed executive summary produced by the data analysis agent."""

    top_region: str = Field(description="Region with highest total revenue")
    top_region_revenue: float = Field(description="Total USD revenue of top region")
    avg_units_per_order: float = Field(description="Mean units across all CSV rows")
    recommendation: str = Field(description="One-sentence next business action")


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    init_chat_model(MODEL_ID, max_tokens=260, timeout=30)

    # 1. Auto-generate a clean sales CSV dataset
    row_count = create_sales_csv()
    print("1) SALES CSV DATASET GENERATED:")
    print(f"   File: {CSV_PATH.name} ({row_count} rows)\n")

    # 2. Build agent with ModelCallLimit and ToolRetry middleware
    guard_middleware = [
        ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
        ToolRetryMiddleware(max_retries=2, initial_delay=0.1, jitter=False),
    ]
    analyst_agent = create_agent(
        model=MODEL_ID,
        tools=[inspect_csv_schema, compute_sales_metrics],
        middleware=guard_middleware,
        system_prompt="Inspect the CSV schema first, then compute metrics. Reply in one sentence.",
    )
    print("2) MIDDLEWARE HARNESS CONFIGURED:")
    print("   Active: ModelCallLimitMiddleware(run_limit=5) + ToolRetryMiddleware(max_retries=2)\n")

    # 3. Run multi-metric revenue analysis with automatic tool retry
    r3 = analyst_agent.invoke(
        {"messages": [{"role": "user", "content": "Which region led total revenue and what is avg units?"}]}
    )
    print("3) DATA ANALYSIS WITH TOOL RETRY:")
    print(f"   Tool attempts: {_RETRY_STATE['attempts']} (recovered after 1st transient failure)")
    print(f"   Reply: {r3['messages'][-1].text}\n")

    # 4. Produce structured executive KPI report
    report_agent = create_agent(
        model=MODEL_ID,
        tools=[inspect_csv_schema, compute_sales_metrics],
        middleware=guard_middleware,
        response_format=ProviderStrategy(SalesReport),
        system_prompt="Analyze sales_data.csv using tools and populate SalesReport accurately.",
    )
    r4 = report_agent.invoke(
        {"messages": [{"role": "user", "content": "Generate the structured Q1-Q3 SalesReport."}]}
    )
    print("4) STRUCTURED EXECUTIVE KPI REPORT:")
    print(f"   Report: {r4['structured_response']}")


if __name__ == "__main__":
    main()
