import sqlite3
import os
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.panel import Panel

from agent import CustomerSupportState, classify_intent
from departments import sales_agent, tech_agent, billing_agent, account_agent

console = Console()

# Node routing logic
def router_edge(state: CustomerSupportState):
    category = state["issue_category"]
    if category == "Sales": return "sales_node"
    elif category == "Technical Support": return "tech_node"
    elif category == "Billing": return "billing_node"
    elif category == "Account": return "account_node"
    elif category == "Memory": return "memory_node"
    return "tech_node"

def post_agent_edge(state: CustomerSupportState):
    if state.get("approval_required") == True:
        return "human_approval_node"
    return END

# Custom nodes for memory and approval
def memory_recall_node(state: CustomerSupportState):
    console.print(Panel("Accessing SQLite logs to retrieve previous interactions...", title="[EVIDENCE: MEMORY RECALL]", border_style="magenta", expand=False))
    
    history = state.get("chat_history", [])
    user_messages = [msg["content"] for msg in history if msg["role"] == "user"]
    
    if len(user_messages) >= 2:
        previous_query = user_messages[-2]
        response = f"According to our session history, your previous support issue was regarding: '{previous_query}'."
    else:
        response = "I couldn't find any previous interactions in your session history."
        
    return {"final_response": response, "chat_history": [{"role": "assistant", "content": response}]}

def human_approval_node(state: CustomerSupportState):
    console.print(Panel("AWAITING HUMAN APPROVAL", title="[EVIDENCE: HUMAN-IN-THE-LOOP]", border_style="bold red", expand=False))
    
    # Pause execution for manual override
    input("\n>>> PRESS ENTER TO APPROVE THIS REFUND REQUEST: ")
    console.print("[bold green]>>> REQUEST APPROVED <<<\n[/bold green]")
    
    return {"approval_required": False, "final_response": "Your request has been approved by a manager and is being processed."}

# Build and compile graph
workflow = StateGraph(CustomerSupportState)

workflow.add_node("classifier_node", classify_intent)
workflow.add_node("sales_node", sales_agent)
workflow.add_node("tech_node", tech_agent)
workflow.add_node("billing_node", billing_agent)
workflow.add_node("account_node", account_agent)
workflow.add_node("memory_node", memory_recall_node)
workflow.add_node("human_approval_node", human_approval_node)

workflow.set_entry_point("classifier_node")
workflow.add_conditional_edges("classifier_node", router_edge)

for node in ["sales_node", "tech_node", "billing_node", "account_node"]:
    workflow.add_conditional_edges(node, post_agent_edge)

workflow.add_edge("human_approval_node", END)
workflow.add_edge("memory_node", END)

# Configure memory persistence
os.makedirs("output", exist_ok=True)
conn = sqlite3.connect("output/memory.db", check_same_thread=False)
memory_checkpointer = SqliteSaver(conn)
app = workflow.compile(checkpointer=memory_checkpointer)

# Main demonstration loop
if __name__ == "__main__":
    test_queries = [
        "What are the pricing plans available for your software?",
        "I forgot my account password.",
        "My application crashes whenever I upload a file.",
        "I need a refund for my annual subscription.",
        "What was my previous support issue?"
    ]
    
    config = {"configurable": {"thread_id": "student_test_1"}}
    
    console.print("[bold]AI CUSTOMER SUPPORT SYSTEM[/bold]")
    
    for query in test_queries:
        console.print(f"\n[bold]Customer:[/bold] {query}")
        
        inputs = {
            "customer_query": query,
            "chat_history": [{"role": "user", "content": query}]
        }
        
        output_state = app.invoke(inputs, config=config)
        
        console.print(Panel(output_state.get("final_response", ""), title="[FINAL RESPONSE]", border_style="green"))