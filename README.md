# AI-Powered Customer Support Automation System

## Overview

This project implements an intelligent, multi-agent **Customer Support Automation System** using **LangGraph**, **LangChain**, and locally hosted Large Language Models (LLMs) through **Ollama**.

Designed for the demo company **ABC Technologies**, the system automates customer support by classifying incoming requests, routing them to specialized departmental agents, retrieving contextual information from a Retrieval-Augmented Generation (RAG) pipeline, and utilizing conversation memory.

The architecture demonstrates a practical AI workflow orchestration with memory persistence, intelligent routing, retrieval augmentation, and a Human-in-the-Loop (HITL) safeguard for high-risk requests.

---

## Features

* **Multi-agent architecture** powered by LangGraph.
* **Automatic intent classification** and intelligent query routing with manual fallbacks.
* **Department-specific support agents** (Sales, Technical, Billing, Account).
* **Retrieval-Augmented Generation (RAG)** using a local FAISS vector database.
* **Local LLM inference** using Ollama (Llama 3).
* **SQLite-based conversation memory** for cross-turn context.
* **Human-in-the-Loop (HITL) approval** for sensitive customer requests (e.g., refunds).
* **Rich terminal UI** with clear evidence tags for grading and demonstration.

---

## System Architecture

The workflow follows this step-by-step pipeline:

1. The customer submits a support query.
2. The Intent Classifier identifies the query category.
3. LangGraph routes the request to the appropriate departmental agent (or directly to memory).
4. The selected agent retrieves relevant context from the FAISS knowledge base.
5. The agent drafts a response based strictly on the retrieved context.
6. The conversation history is stored in SQLite for future interactions.
7. If the request is high-risk (e.g., a refund), execution pauses until human approval is provided via the terminal.

---

## Project Structure

```text
IBM_ASSIGNMENT_2/
│
├── data/
│   ├── company_policy.txt
│   ├── faq_document.txt
│   ├── pricing_guide.txt
│   └── technical_manual.txt
│
├── output/
│   ├── faiss_index/           # Generated FAISS index files
│   └── memory.db              # SQLite database (auto-generated on run)
│
├── src/
│   ├── agent_core.py          # State definition and Intent Classifier
│   ├── build_vector_db.py     # Script to generate the FAISS index
│   ├── department_nodes.py    # RAG setup and department agent logic
│   └── workflow.py            # LangGraph compilation and main execution
│
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation