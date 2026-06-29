import operator
from typing import TypedDict, Annotated, List, Dict
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rich.console import Console
from rich.panel import Panel

console = Console()
llm = ChatOllama(model="llama3.2", temperature=0)

# State structure for graph data persistence
class CustomerSupportState(TypedDict):
    customer_query: str
    issue_category: str            
    retrieved_context: str         
    approval_required: bool        
    final_response: str            
    chat_history: Annotated[List[Dict[str, str]], operator.add] 

# Classifier node to determine the correct department
def classify_intent(state: CustomerSupportState):
    console.print("\n[cyan]🔍 Analyzing customer query...[/cyan]")
    query = state["customer_query"]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Categorize the user's query into EXACTLY ONE of these categories: Sales, Technical Support, Billing, Account, Memory. Output ONLY the category name.
        
        EXAMPLES:
        "What are the pricing plans available for your software?" -> Sales
        "I forgot my account password." -> Account
        "My application crashes whenever I upload a file." -> Technical Support
        "I need a refund for my annual subscription." -> Billing
        "What was my previous support issue?" -> Memory"""),
        ("human", "{query}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    llm_category = chain.invoke({"query": query}).strip()
    
    # Fallback logic for robust routing
    query_lower = query.lower()
    if llm_category in ["Sales", "Technical Support", "Billing", "Account", "Memory"]:
        category = llm_category
    else:
        if "price" in query_lower or "plan" in query_lower: category = "Sales"
        elif "previous" in query_lower or "issue" in query_lower: category = "Memory"
        elif "password" in query_lower: category = "Account"
        elif "refund" in query_lower: category = "Billing"
        else: category = "Technical Support"
        
    console.print(Panel(f"Categorized as: [bold]{category}[/bold]", title="[EVIDENCE: ROUTING]", border_style="cyan", expand=False))
    
    return {"issue_category": category}