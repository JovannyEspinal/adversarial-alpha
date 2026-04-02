from datetime import datetime, timedelta
from dataclasses import dataclass
from llama_index.core import VectorStoreIndex, SimpleKeywordTableIndex

@dataclass
class Filing:
    cik: str
    form: str
    accession_number: str
    filing_date: str
    primary_document: str
    primary_doc_description: str

def parse_filings(cik: str, recent: dict, max_years: int) -> list[Filing]:
    filings = []
    cutoff = datetime.now() - timedelta(days=max_years * 365)

    for index in range(len(recent["form"])):
        form = recent["form"][index]
        filing_date = datetime.strptime(recent["filingDate"][index], "%Y-%m-%d")

        if form in ["10-K", "10-Q"] and filing_date >= cutoff:
            filing = Filing(
                cik=cik,
                form=form,
                accession_number=recent["accessionNumber"][index],
                filing_date=recent["filingDate"][index],
                primary_document=recent["primaryDocument"][index],
                primary_doc_description=recent["primaryDocDescription"][index]
            )

            filings.append(filing)

    return filings

@dataclass
class FilingIndexes:
    vector_index: VectorStoreIndex
    keyword_table_index: SimpleKeywordTableIndex

from pydantic import BaseModel, Field


class FactEntry(BaseModel):
    """A single contested data point from the SEC filings that both bull and bear agents interpreted differently."""
    label: str = Field(description="Short uppercase label for the metric, e.g. 'REVENUE GROWTH' or 'GROSS MARGINS'")
    data_point: str = Field(description="The actual number or statement from the filing, e.g. '$391B revenue, up 6.4% YoY'")
    source: str = Field(description="Where this data was found, e.g. 'FY2024 10-K, Item 7 MD&A'")
    bull_view: str = Field(description="How the bull agent spun this data point positively — must be substantive, not empty or N/A")
    bear_view: str = Field(description="How the bear agent spun this data point negatively — must be substantive, not empty or N/A")


class JudgeVerdict(BaseModel):
    """The judge's final ruling after evaluating bull and bear arguments against SEC filing evidence."""
    verdict: str = Field(description="Overall ruling: either 'BULLISH' or 'BEARISH'")
    bull_pct: int = Field(description="Bull confidence score from 0-100, must sum to 100 with bear_pct")
    bear_pct: int = Field(description="Bear confidence score from 0-100, must sum to 100 with bull_pct")
    summary: list[str] = Field(description="2-3 paragraph executive summary explaining the ruling and key factors")
    facts: list[FactEntry] = Field(description="5-7 contested facts where both sides interpreted the same data differently")


@dataclass
class DebateResult:
    bull_argument: str
    bear_argument: str
    judge_verdict: JudgeVerdict