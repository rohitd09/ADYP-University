from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

web_search_tool = DuckDuckGoSearchRun()

import requests

@tool
def get_job_recommendation(what: str, salary_min: int):
    """
    This tool searches live Indian Job Listings (from Adzuna) by
    single keyword and minimum salary

    Inputs:
    what (str): SINGLE Keyword, space separated. This is NOT a job
    title. Sample Keywords- software, data, ai, cyber, iot

    salary_min (int): minimum ANNUAL salary in Indian Rupees (INR) in 
    numbers only. Acceptable Input: 5000000, Unaccepatble: 50 LPA
    """
    url = f"https://api.adzuna.com/v1/api/jobs/in/search/1?app_id=d80bcc66&app_key=b7699592f71dec779839a2db23cfba72&results_per_page=5&what={what}&max_days_old=3&salary_min={salary_min}&permanent=1"

    response = requests.get(url)
    return response.json()

# print(get_job_recommendation.invoke({"what": "software", "salary_min": 1000000}))
# print("\n----------------------------------------\n")
# print(get_job_recommendation.description)
# print("\n----------------------------------------\n")
# print(get_job_recommendation.args)

from rag import vector_store

@tool
def get_resume_data(query: str):
    """
    Retrieves chunks of the candidates resume via similarity search

    Input:
    query (str)- A resume TOPIC, eg Skills, Experience, Education.
    The topic shuld be resume relevant not an instruction or judgement.
    """
    response = vector_store.similarity_search(query)
    return response

res = get_resume_data.invoke({"query": "SKILLS"})
print(res)