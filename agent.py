from llm import run_llm
from shared_tools import get_job_recommendation, get_resume_data
from langchain.agents import create_agent

tools = [get_job_recommendation, get_resume_data]

SYSTEM_PROMPT="""
You are an expert job search AI Agent. Your task 
is to find live jobs matching on candidate's resume.

Determine the best role and minimum salary the person derserves 
for their profile and find the best jobs for the candidate

Use the given tools for this process.
"""

agent = create_agent(
    model=run_llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

def run_agent():
    user_prompt = "Find me the best roles to land interviews in"

    response = agent.invoke(
        {"messages": [{"role": "user", "content": user_prompt}]}
    )

    print("RAW RESPONSE\n", response)

    return response

run_agent()