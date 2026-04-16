from langchain.tools import Tool
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import MessagesPlaceholder
from typing import List, Dict, Any, Callable
from config import Config

class ToolOrchestrator:
    def __init__(self, llm: ChatOpenAI = None, tools: List[Tool] = None):
        self.llm = llm or ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.TEMPERATURE
        )
        self.tools = tools or []
        self.agent_executor = None

    def add_tool(self, name: str, func: Callable, description: str):
        tool = Tool(
            name=name,
            func=func,
            description=description
        )
        self.tools.append(tool)

    def create_agent(self, system_message: str = None):
        if not self.tools:
            raise ValueError("No tools available for agent")

        prompt = MessagesPlaceholder(variable_name="chat_history", optional=True)
        
        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True
        )
        return self.agent_executor

    def execute(self, query: str, chat_history: List = None) -> Dict[str, Any]:
        if not self.agent_executor:
            self.create_agent()
        
        inputs = {"input": query}
        if chat_history:
            inputs["chat_history"] = chat_history
            
        result = self.agent_executor.invoke(inputs)
        return {
            "output": result["output"],
            "tool_calls": result.get("tool_calls", [])
        }

def search_wikipedia(query: str) -> str:
    """Search Wikipedia for information."""
    return f"Wikipedia search for: {query}"

def calculate(expression: str) -> str:
    """Calculate mathematical expressions."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"