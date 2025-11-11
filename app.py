import streamlit as st
from langgraph.graph import StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
import csv
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

# Check if the API key is loaded
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("GROQ_API_KEY not found. Please set it in your .env file.")
    st.stop()

# Initialize the Groq model
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_api_key
)

# Define chatbot node
def chatbot_node(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

# Build LangGraph
graph_builder = StateGraph(MessagesState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge("__start__", "chatbot")
graph_builder.add_edge("chatbot", "__end__")

# Initialize memory checkpointer
memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)

# --- Streamlit UI ---
st.title("🤖 LangGraph + Groq AI Chatbot")  # Updated title
st.markdown("Ask me anything!")  # Subtitle/prompt

# Initialize session state for chat history if not already done
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # List of dicts: {"role": "user" or "ai", "content": message}

# Function to save to CSV
def save_to_csv(user_input, ai_response):
    file_path = "chat_history.csv"
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["timestamp", "user_input", "ai_response"])  # Header
        writer.writerow([datetime.now().isoformat(), user_input, ai_response])

# Conditional check for API key (simplified from the snippet)
if not groq_api_key:
    st.warning("⚠️ Enter your Groq API key to start chatting.")
else:
    # Display chat history using st.chat_message
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input (replaces text_input + button)
    if question := st.chat_input("Ask your question..."):
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Process AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Define the state and config
                    state = {"messages": [HumanMessage(content=question)]}
                    config = {"configurable": {"thread_id": "session_1"}}
                    
                    # Call the graph
                    result = graph.invoke(state, config=config)
                    
                    # Extract the latest AI response
                    ai_response = result["messages"][-1].content
                    
                    # Display and save
                    st.markdown(ai_response)
                    st.session_state.chat_history.append({"role": "assistant", "content": ai_response})
                    save_to_csv(question, ai_response)
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;'>Powered by LangGraph, LangChain, and Groq</div>",
    unsafe_allow_html=True
)

# Optional: Button to clear history (resets session state; CSV clearing not implemented)
if st.button("Clear Chat History"):
    st.session_state.chat_history = []
    st.rerun()