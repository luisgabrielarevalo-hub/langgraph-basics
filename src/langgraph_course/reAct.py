from dotenv import load_dotenv
from  langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
import ollama

load_dotenv()
MODEL = "qwen3.5:9b"

@tool
def triple(number: float) -> float:
    """
    param number: a number to triple
    returns: the triple of the input number
    """
    return float(number) * 3


tools = [TavilySearch(max_results=1), triple]

llm = init_chat_model(f"ollama:{MODEL}", temperature=0).bind_tools(tools)