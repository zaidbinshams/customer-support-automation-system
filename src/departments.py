from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from agent import llm, CustomerSupportState
from rich.console import Console
from rich.panel import Panel

console = Console()

# Initialize RAG retrieval components
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.load_local("output/faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

def get_rag_context(query: str) -> str:
    docs = retriever.invoke(query)
    return "\n".join([d.page_content for d in docs])

# Standardized agent logic for department nodes
def sales_agent(state: CustomerSupportState):
    query = state["customer_query"]
    console.print(Panel("Searching Knowledge Base...", title="[EVIDENCE: RAG RETRIEVAL - SALES]", border_style="yellow", expand=False))
    context = get_rag_context(query)
    
    prompt = ChatPromptTemplate.from_template(
        "You are a Sales Support Agent. Answer the query using ONLY this context: {context}\nQuery: {query}"
    )
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "query": query})
    
    return {"retrieved_context": context, "final_response": response, "approval_required": False}

def tech_agent(state: CustomerSupportState):
    query = state["customer_query"]
    console.print(Panel("Searching Knowledge Base...", title="[EVIDENCE: RAG RETRIEVAL - TECH]", border_style="yellow", expand=False))
    context = get_rag_context(query)
    
    prompt = ChatPromptTemplate.from_template(
        "You are a Tech Support Agent. Answer the query using ONLY this context: {context}\nQuery: {query}"
    )
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "query": query})
    
    return {"retrieved_context": context, "final_response": response, "approval_required": False}

def account_agent(state: CustomerSupportState):
    query = state["customer_query"]
    console.print(Panel("Searching Knowledge Base...", title="[EVIDENCE: RAG RETRIEVAL - ACCOUNT]", border_style="yellow", expand=False))
    context = get_rag_context(query)
    
    prompt = ChatPromptTemplate.from_template(
        "You are an Account Support Agent. Answer the query using ONLY this context: {context}\nQuery: {query}"
    )
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "query": query})
    
    return {"retrieved_context": context, "final_response": response, "approval_required": False}

def billing_agent(state: CustomerSupportState):
    query = state["customer_query"]
    console.print(Panel("Searching Knowledge Base...", title="[EVIDENCE: RAG RETRIEVAL - BILLING]", border_style="yellow", expand=False))
    context = get_rag_context(query)
    
    prompt = ChatPromptTemplate.from_template(
        "You are a Billing Support Agent. Answer the query using ONLY this context: {context}\nQuery: {query}"
    )
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "query": query})
    
    # Flag high-risk requests for human approval
    requires_approval = False
    if "refund" in query.lower() or "cancel" in query.lower():
        requires_approval = True
        console.print("[bold red]>> [ALERT] High-risk billing request detected! Flagging for HITL.[/bold red]")
    
    return {"retrieved_context": context, "final_response": response, "approval_required": requires_approval}