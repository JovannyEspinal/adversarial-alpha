import httpx
from langchain_core.tools import tool, BaseTool
from llama_index.core import VectorStoreIndex, SimpleKeywordTableIndex
from app.config import edgar_config, edgar_user_agent_headers
from app.models import FilingIndexes

FINANCIAL_CONCEPTS = {
    "revenue": "RevenueFromContractWithCustomerExcludingAssessedTax",
    "net_income": "NetIncomeLoss",
    "gross_profit": "GrossProfit",
    "operating_income": "OperatingIncomeLoss",
    "total_assets": "Assets",
    "total_liabilities": "Liabilities",
    "total_debt": "LongTermDebt",
    "cash": "CashAndCashEquivalentsAtCarryingValue",
    "shares_outstanding": "CommonStockSharesOutstanding",
    "eps": "EarningsPerShareBasic",
    "rd_expense": "ResearchAndDevelopmentExpense",
    "operating_expenses": "OperatingExpenses",
}


def _create_shared_tools(indexes: FilingIndexes, cik: str) -> list[BaseTool]:
    @tool
    def search_filing_text(query: str) -> str:
        """Search SEC filings for relevant information. Use for questions about revenue, strategy, risks, or any filing
          content."""
        return query_search_filing_text(query, indexes.vector_index)

    @tool
    def get_financial_facts(concept: str) -> str:
        """Look up financial data from SEC XBRL filings. Returns the last 12 quarterly/annual values.

        Available metrics:
          revenue, net_income, gross_profit, operating_income, total_assets, total_liabilities, total_debt, cash, shares_outstanding,
          eps, rd_expense, operating_expenses. Pass one metric name as the concept."""
        return query_get_financial_facts(cik, concept)

    return [search_filing_text, get_financial_facts]


def create_debate_tools(indexes: FilingIndexes, cik: str) -> list[BaseTool]:
    return _create_shared_tools(indexes, cik)


def create_judge_tools(indexes: FilingIndexes, cik: str) -> list[BaseTool]:
    shared_tools = _create_shared_tools(indexes, cik)

    @tool
    def verify_claim(query: str):
        """Verify if a specific claim or phrase exists in the SEC filings. Use for fact-checking statements made by bull or bear
           agents. Searches for exact keyword matches in filing text."""
        return query_verify_claim(query, indexes.keyword_table_index)

    return shared_tools + [verify_claim]

def query_search_filing_text(query: str, index: VectorStoreIndex) -> str:
    query_engine = index.as_query_engine()
    response = query_engine.query(query)
    return str(response)

def query_verify_claim(query: str, index: SimpleKeywordTableIndex) -> str:
    query_engine = index.as_query_engine()
    response = query_engine.query(query)
    return str(response)

def query_get_financial_facts(cik: str, concept: str) -> str:
    if concept not in FINANCIAL_CONCEPTS:
        return f"Unknown concept '{concept}'. Available: {', '.join(FINANCIAL_CONCEPTS.keys())}"

    url = edgar_config["xbrl_url"].format(
        cik=cik.zfill(10),
        concept=FINANCIAL_CONCEPTS[concept]
    )

    response = httpx.get(url, headers=edgar_user_agent_headers)

    if response.status_code != 200:
        return f"No XBRL data available for concept '{concept}' for this company."

    try:
        data = response.json()
    except Exception:
        return f"No XBRL data available for concept '{concept}' for this company."

    if "units" not in data:
        return f"No XBRL data available for concept '{concept}' for this company."

    units = data["units"]
    if "USD" in units:
        facts = units["USD"][-12:]
    elif "shares" in units:
        facts = units["shares"][-12:]
    else:
        return f"No data found for concept '{concept}'"

    return str(facts)
