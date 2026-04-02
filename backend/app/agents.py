from langchain.agents import create_agent
from app.tools import create_debate_tools, create_judge_tools
from app.models import FilingIndexes, JudgeVerdict
from app.config import models_config
from app.prompts import BULL_PROMPT, BEAR_PROMPT, JUDGE_PROMPT

def create_bull_agent(indexes: FilingIndexes, cik: str):
    tools = create_debate_tools(indexes, cik)
    agent = create_agent(
        model=models_config["bull_bear"],
        tools=tools,
        system_prompt=BULL_PROMPT
    )

    return agent

def create_bear_agent(indexes: FilingIndexes, cik: str):
    tools = create_debate_tools(indexes, cik)
    agent = create_agent(
        model=models_config["bull_bear"],
        tools=tools,
        system_prompt=BEAR_PROMPT
    )

    return agent

def create_judge_agent(indexes: FilingIndexes, cik: str):
    tools = create_judge_tools(indexes, cik)
    agent = create_agent(
        model=models_config["judge"],
        tools=tools,
        system_prompt=JUDGE_PROMPT,
        response_format=JudgeVerdict
    )

    return agent