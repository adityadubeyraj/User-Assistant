# ChatGPT Replica using LangGraph

A complete implementation of a ChatGPT-like conversational AI system using LangGraph for state management and Google Gemini as the language model.

## Features

- **Multi-turn Conversations**: Maintains full conversation context across multiple exchanges
- **Memory Management**: Automatically summarizes long conversations to prevent token limit issues
- **Session Persistence**: Multiple independent conversation sessions with separate contexts
- **Streaming Support**: Real-time response streaming (like ChatGPT's typing effect)
- **State Management**: Robust state handling using LangGraph's StateGraph
- **Same API as rag.py**: Uses Google Gemini API configured via `.env` file

## Architecture

The system uses LangGraph to create a stateful conversation flow:

```
User Message → Chat Node → Memory Management → Response
                  ↓              ↓
            (LLM Processing) (History Cleanup)
```

### Key Components

1. **AgentState**: TypedDict defining conversation state (messages, summary, count)
2. **chat_node**: Processes messages and generates responses using Gemini
3. **memory_management_node**: Manages conversation history and summarization
4. **ChatGPTReplica**: Main class for easy interaction

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure you have a `.env` file with your Google API key (same as rag.py):
```
GOOGLE_API_KEY=your_api_key_here
```

## Usage

### Quick Start - Command Line Interface

Run the built-in CLI:
```bash
python graph.py
```

Commands:
- Type your message to chat
- `quit` or `exit` - End conversation
- `reset` - Start new conversation
- `history` - View full conversation history

### Programmatic Usage

#### Simple Chat
```python
from graph import ChatGPTReplica

# Create a chat instance
chat = ChatGPTReplica(session_id="my_session")

# Send a message
response = chat.send_message("Hello! How are you?")
print(response)
```

#### Multi-turn Conversation
```python
chat = ChatGPTReplica()

# First message
chat.send_message("I'm learning Python")

# Context-aware follow-up
response = chat.send_message("What are good practices for naming variables?")
print(response)  # Will understand we're talking about Python
```

#### Multiple Sessions
```python
# Cooking conversation
cooking_chat = ChatGPTReplica(session_id="cooking")
cooking_chat.send_message("How do I make pasta?")

# Separate coding conversation
coding_chat = ChatGPTReplica(session_id="coding")
coding_chat.send_message("How do I make a web app?")

# Each maintains its own context
```

#### Streaming Responses
```python
chat = ChatGPTReplica()

for chunk in chat.stream_message("Tell me a story"):
    print(chunk, end="", flush=True)
```

### Examples

Run the example script to see all features:
```bash
python example_chat.py
```

This demonstrates:
- Simple question-answer
- Multi-turn conversations with context
- Conversation history management
- Multiple independent sessions

## How It Replicates ChatGPT

### 1. **Conversation Memory**
- Stores full conversation history in state
- Uses history to generate context-aware responses
- Automatically summarizes old messages when conversation gets long

### 2. **Natural Interaction**
- Responds conversationally like ChatGPT
- Maintains context across multiple turns
- Can reference previous parts of the conversation

### 3. **Memory Management**
- After 20 messages, older messages are summarized
- Keeps last 10 messages for immediate context
- Prevents token limit issues in long conversations

### 4. **Session Handling**
- Each conversation has a unique session ID
- Sessions maintain independent contexts
- Can have multiple conversations simultaneously

## File Structure

```
.
├── graph.py           # Main LangGraph implementation
├── example_chat.py    # Usage examples and demonstrations
├── requirements.txt   # Python dependencies
├── rag.py            # Existing RAG implementation (uses same API key)
└── .env              # API key configuration (GOOGLE_API_KEY)
```

## API Reference

### ChatGPTReplica Class

**Constructor:**
- `ChatGPTReplica(session_id="default")` - Create a new chat instance

**Methods:**
- `send_message(user_message: str) -> str` - Send message and get response
- `stream_message(user_message: str)` - Stream response chunks
- `get_conversation_history() -> list` - Get all messages
- `reset_conversation()` - Clear history and start fresh
- `get_summary() -> str` - Get conversation summary (if available)

## Technical Details

- **LLM**: Google Gemini 1.5 Pro via `langchain-google-genai`
- **State Management**: LangGraph StateGraph with MemorySaver checkpointing
- **Memory**: Automatic summarization every 10 messages after reaching 20
- **Temperature**: 0.7 for chat, 0.3 for summarization
- **Context Window**: Keeps last 10 messages + summary for long conversations

## Differences from ChatGPT

While this implementation replicates ChatGPT's core functionality, there are some differences:

1. **LLM**: Uses Google Gemini instead of OpenAI's GPT models
2. **Moderation**: No content filtering (relies on Gemini's built-in safety)
3. **Plugins/Tools**: No tool calling yet (can be added via LangGraph nodes)
4. **Vision**: Text-only for now (as requested)

## Extending the System

The LangGraph architecture makes it easy to add features:

- **Add Tools**: Create new nodes for web search, calculations, etc.
- **Add Routing**: Use conditional edges to route to different nodes
- **Add Memory Types**: Implement different memory strategies
- **Add Multimodal**: Extend to handle images/videos

## Troubleshooting

**Error: "No module named 'langgraph'"**
- Run: `pip install -r requirements.txt`

**Error: "API key not found"**
- Make sure `.env` file exists with `GOOGLE_API_KEY=your_key`

**Slow responses**
- Gemini Pro can take a few seconds - this is normal
- Consider using `gemini-1.5-flash` for faster responses (edit `get_llm()`)

## License

This is a demonstration/educational implementation.
