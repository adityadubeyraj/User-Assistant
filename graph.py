"""
LangGraph-based ChatGPT Replica Implementation - OLLAMA VERSION

This version uses Ollama which runs 100% locally - NO API KEYS NEEDED!

Features:
- Multi-turn conversation with memory
- Automatic conversation history management
- Context-aware responses
- Session persistence
- COMPLETELY FREE - runs on your computer
"""

import os
from typing import TypedDict, Annotated, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


# ============================================================================
# STATE SCHEMA DEFINITION
# ============================================================================

class AgentState(TypedDict):
    """
    State schema for the conversational agent.
    
    This replicates how ChatGPT maintains conversation state:
    - messages: Full conversation history
    - summary: Condensed summary for very long conversations
    - message_count: Track conversation length
    - conversation_id: Current conversation ID for search exclusion
    """
    messages: Annotated[Sequence[BaseMessage], "The conversation messages"]
    summary: str  # For long conversation summarization
    message_count: int  # Track number of messages
    conversation_id: str  # Current conversation ID


# ============================================================================
# GRAPH NODES
# ============================================================================

def get_llm(temperature: float = 0.7):
    """
    Initialize Ollama LLM - runs locally, no API needed!
    
    Default model: llama3.2 (3B parameters, fast and good)
    
    Other models you can use:
    - "llama3.2:1b" - Smallest, fastest (1B params)
    - "llama3.2" or "llama3.2:3b" - Balanced (3B params) - DEFAULT
    - "phi3" - Microsoft's efficient model
    - "mistral" - Good quality, 7B params
    - "llama3.1:8b" - Higher quality, slower
    
    Args:
        temperature: Controls randomness (0.0 = deterministic, 1.0 = creative)
    
    Returns:
        ChatOllama instance
    """
    return ChatOllama(
        model="llama3.2",  # Fast 3B model, perfect for chat
        temperature=temperature,
        num_predict=512,  # Max tokens to generate
    )


def chat_node(state: AgentState) -> AgentState:
    """
    Main chat processing node.
    
    This replicates ChatGPT's behavior:
    1. Takes user input from conversation history
    2. Uses all previous context to generate response
    3. Returns updated state with AI response
    """
    messages = state["messages"]
    message_count = state.get("message_count", 0)
    current_conv_id = state.get("conversation_id", None)  # Get current conversation ID
    
    # Initialize LLM
    llm = get_llm()
    
    # Load relevant past conversations (cached connection)
    relevant_conversations = []
    
    try:
        from conversation_db import ConversationDB
        # Use existing connection if available (optimization)
        if not hasattr(chat_node, '_db_cache'):
            chat_node._db_cache = ConversationDB()
        
        # Search for relevant past conversations based on current message
        if messages:
            last_user_message = next(
                (msg.content for msg in reversed(messages) if isinstance(msg, HumanMessage)),
                None
            )
            if last_user_message and len(last_user_message) > 10:
                # Use broader search - extract meaningful words
                words = last_user_message.split()
                # Filter out common words (more comprehensive)
                common_words = {'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'but', 'in', 'with', 'to', 'for', 'of', 'as', 'by', 'this', 'that', 'from', 'what', 'how', 'why', 'when', 'where', 'some', 'name', 'tell', 'about'}
                meaningful_words = [w.lower() for w in words if len(w) > 3 and w.lower() not in common_words][:10]
                
                if len(meaningful_words) >= 1:
                    # Search with multiple strategies
                    all_results = []
                    
                    # Strategy 1: Individual key terms (broader reach)
                    for word in meaningful_words[:5]:  # Top 5 keywords
                        results = chat_node._db_cache.search_conversations(
                            word,
                            limit=5,
                            exclude_conv_id=current_conv_id
                        )
                        all_results.extend(results)
                    
                    # Strategy 2: Full phrase
                    phrase_results = chat_node._db_cache.search_conversations(
                        last_user_message[:100],
                        limit=3,
                        exclude_conv_id=current_conv_id
                    )
                    all_results.extend(phrase_results)
                    
                    # Deduplicate by conversation_id
                    seen = set()
                    unique_results = []
                    for r in all_results:
                        if r['conversation_id'] not in seen:
                            seen.add(r['conversation_id'])
                            unique_results.append(r)
                    
                    relevant_conversations = unique_results[:3]
                    
                    # FALLBACK: If no results from keyword search, get recent conversations
                    if not relevant_conversations:
                        print(f"No keyword matches found for: {last_user_message[:50]}")
                        print("Fetching recent conversations as fallback...")
                        relevant_conversations = chat_node._db_cache.get_recent_conversations(
                            limit=2,
                            exclude_conv_id=current_conv_id
                        )
                    else:
                        print(f"Found {len(relevant_conversations)} relevant conversations")
                    
    except Exception as e:
        # Log error for debugging
        import traceback
        print(f"Search error: {e}")
        traceback.print_exc()
    
    # Prepare system message with relevant conversations
    system_content = "You are a helpful AI assistant. Respond naturally and conversationally, just like ChatGPT. Be concise, helpful, and maintain context from the conversation."
    
    # Add relevant past conversations (MAIN CONTEXT)
    if relevant_conversations:
        past_context = "\n\n🔍 Relevant information from past conversations:\n"
        for conv in relevant_conversations:
            past_context += f"\n**From '{conv['title']}'**:\n"
            # Show more messages for better context
            for msg in conv['matching_messages'][:4]:  # Increased from 2 to 4
                preview = msg[:200] + "..." if len(msg) > 200 else msg
                past_context += f"  • {preview}\n"
        system_content += past_context
        system_content += "\n(Use this information to answer the user's question if relevant.)"
    
    # Prepare messages for the LLM
    if state.get("summary"):
        system_msg = SystemMessage(
            content=f"Previous conversation summary: {state['summary']}\n\n{system_content}"
        )
        full_messages = [system_msg] + list(messages)
    else:
        system_msg = SystemMessage(content=system_content)
        full_messages = [system_msg] + list(messages)
    
    # Generate response
    response = llm.invoke(full_messages)
    
    # Update state with AI response
    return {
        "messages": list(messages) + [AIMessage(content=response.content)],
        "summary": state.get("summary", ""),
        "message_count": message_count + 1
    }


def memory_management_node(state: AgentState) -> AgentState:
    """
    Memory management node - summarizes old messages when conversation gets long.
    """
    messages = state["messages"]
    message_count = state.get("message_count", 0)
    
    # If conversation is getting long (>20 messages), create summary
    if message_count > 20 and message_count % 10 == 0:
        llm = get_llm(temperature=0.3)  # Lower temperature for summarization
        
        # Create summary of conversation so far
        summary_prompt = [
            SystemMessage(content="Summarize the key points of this conversation concisely."),
            *messages[:10]  # Summarize first 10 messages
        ]
        
        summary_response = llm.invoke(summary_prompt)
        
        # Keep only recent messages + summary
        return {
            "messages": list(messages[-10:]),  # Keep last 10 messages
            "summary": summary_response.content,
            "message_count": message_count
        }
    
    return state


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def create_chat_graph():
    """Create the LangGraph conversation graph."""
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("chat", chat_node)
    workflow.add_node("memory", memory_management_node)
    
    # Define the flow
    workflow.set_entry_point("chat")
    workflow.add_edge("chat", "memory")
    workflow.add_edge("memory", END)
    
    # Add memory persistence (checkpointing)
    memory = MemorySaver()
    
    # Compile the graph
    app = workflow.compile(checkpointer=memory)
    
    return app


# ============================================================================
# MAIN INTERFACE FUNCTIONS
# ============================================================================

class ChatGPTReplica:
    """
    Main class for interacting with the ChatGPT replica.
    
    Usage:
        chat = ChatGPTReplica()
        response = chat.send_message("Hello!")
        print(response)
    """
    
    def __init__(self, session_id: str = "default"):
        """Initialize the chat system."""
        self.app = create_chat_graph()
        self.session_id = session_id
        self.config = {"configurable": {"thread_id": session_id}}
        
        # Initialize state
        self.state = {
            "messages": [],
            "summary": "",
            "message_count": 0,
            "conversation_id": session_id  # Add conversation ID
        }
    
    def send_message(self, user_message: str) -> str:
        """Send a message and get a response."""
        # Add user message to state
        self.state["messages"].append(HumanMessage(content=user_message))
        
        # Run the graph
        result = self.app.invoke(self.state, self.config)
        
        # Update local state
        self.state = result
        
        # Return the last AI message
        for message in reversed(result["messages"]):
            if isinstance(message, AIMessage):
                return message.content
        
        return "I apologize, but I couldn't generate a response."
    
    def get_conversation_history(self) -> list:
        """Get the full conversation history."""
        return self.state["messages"]
    
    def reset_conversation(self):
        """Reset the conversation (start fresh)."""
        self.state = {
            "messages": [],
            "summary": "",
            "message_count": 0
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """Simple command-line interface for testing."""
    print("=" * 60)
    print("ChatGPT Replica using LangGraph + Ollama")
    print("=" * 60)
    print("Type 'quit' or 'exit' to end the conversation")
    print("Type 'reset' to start a new conversation")
    print("Type 'history' to see conversation history")
    print("=" * 60)
    print()
    
    # Check if Ollama is running
    try:
        test_llm = ChatOllama(model="llama3.2")
        test_llm.invoke([HumanMessage(content="test")])
        print("✅ Ollama is running! Ready to chat.\n")
    except Exception as e:
        print("❌ Ollama is not running!")
        print("\n📥 Quick setup:")
        print("1. Download Ollama: https://ollama.com/download")
        print("2. Install it")
        print("3. Run: ollama pull llama3.2")
        print("4. Run this script again!")
        print(f"\nError: {e}\n")
        exit(1)
    
    # Create chat instance
    chat = ChatGPTReplica(session_id="cli_session")
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
        
        # Handle commands
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye! 👋")
            break
        
        if user_input.lower() == 'reset':
            chat.reset_conversation()
            print("🔄 Conversation reset!")
            continue
        
        if user_input.lower() == 'history':
            print("\n--- Conversation History ---")
            for msg in chat.get_conversation_history():
                role = "You" if isinstance(msg, HumanMessage) else "AI"
                print(f"{role}: {msg.content}")
            print("--- End of History ---\n")
            continue
        
        # Get AI response
        try:
            print("AI: ", end="", flush=True)
            response = chat.send_message(user_input)
            print(response)
            print()
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Make sure Ollama is running: ollama serve\n")
