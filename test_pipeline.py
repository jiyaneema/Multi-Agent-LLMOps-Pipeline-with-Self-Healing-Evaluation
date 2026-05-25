import os
import sys
import traceback

# Windows (cp1252): allow emoji in print() below
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from dotenv import load_dotenv
load_dotenv()

print("=" * 60)
print("STEP 1: Testing imports...")
try:
    from pipeline.state import default_state, PipelineState
    print("✅ pipeline.state imported OK")
except Exception as e:
    print(f"❌ pipeline.state FAILED: {e}")
    traceback.print_exc()

try:
    from rag.loader import DocumentLoader
    print("✅ rag.loader imported OK")
except Exception as e:
    print(f"❌ rag.loader FAILED: {e}")
    traceback.print_exc()

try:
    from rag.embedder import VectorStoreManager
    print("✅ rag.embedder imported OK")
except Exception as e:
    print(f"❌ rag.embedder FAILED: {e}")
    traceback.print_exc()

try:
    from rag.retriever import RAGRetriever, DEFAULT_SYSTEM_PROMPT
    print("✅ rag.retriever imported OK")
except Exception as e:
    print(f"❌ rag.retriever FAILED: {e}")
    traceback.print_exc()

try:
    from agents.ingestion_agent import ingestion_agent, shared_vector_store
    print("✅ agents.ingestion_agent imported OK")
except Exception as e:
    print(f"❌ agents.ingestion_agent FAILED: {e}")
    traceback.print_exc()

try:
    from agents.qa_agent import qa_agent
    print("✅ agents.qa_agent imported OK")
except Exception as e:
    print(f"❌ agents.qa_agent FAILED: {e}")
    traceback.print_exc()

try:
    from agents.eval_agent import eval_agent
    print("✅ agents.eval_agent imported OK")
except Exception as e:
    print(f"❌ agents.eval_agent FAILED: {e}")
    traceback.print_exc()

try:
    from agents.healer_agent import healer_agent
    print("✅ agents.healer_agent imported OK")
except Exception as e:
    print(f"❌ agents.healer_agent FAILED: {e}")
    traceback.print_exc()

print("\n" + "=" * 60)
print("STEP 2: Testing each agent individually...")

state = default_state()
state["question"] = "What is machine learning?"
state["reference_answer"] = "Machine learning is a type of AI."
state["system_prompt"] = DEFAULT_SYSTEM_PROMPT

print("\n--- Running ingestion_agent ---")
try:
    state = ingestion_agent(state)
    print(f"✅ ingestion_agent OK — loaded {len(state['documents'])} chunks")
except Exception as e:
    print(f"❌ ingestion_agent FAILED: {e}")
    traceback.print_exc()

print("\n--- Running qa_agent ---")
try:
    state = qa_agent(state)
    print(f"✅ qa_agent OK — answer: {state['generated_answer'][:100]}...")
except Exception as e:
    print(f"❌ qa_agent FAILED: {e}")
    traceback.print_exc()

print("\n--- Running eval_agent ---")
try:
    state = eval_agent(state)
    print(f"✅ eval_agent OK — faithfulness: {state['faithfulness_score']:.2f}")
except Exception as e:
    print(f"❌ eval_agent FAILED: {e}")
    traceback.print_exc()

print("\n--- Running healer_agent (forced) ---")
state["evaluation_passed"] = False
state["faithfulness_score"] = 0.3
try:
    state = healer_agent(state)
    print(f"✅ healer_agent OK — healing attempt {state['healing_attempts']}")
except Exception as e:
    print(f"❌ healer_agent FAILED: {e}")
    traceback.print_exc()

print("\n" + "=" * 60)
print("STEP 3: Testing full graph pipeline...")
try:
    from pipeline.graph import run_pipeline
    result = run_pipeline("What is machine learning?", "ML is a subset of AI.")
    print(f"✅ Full pipeline OK!")
    print(f"   Answer: {result['generated_answer'][:80]}...")
    print(f"   Faithfulness: {result['faithfulness_score']:.2f}")
    print(f"   Passed: {result['evaluation_passed']}")
    print(f"   Logs: {result['pipeline_log']}")
except Exception as e:
    print(f"❌ Full pipeline FAILED: {e}")
    traceback.print_exc()

print("\nDONE — copy all output above and share it.")
