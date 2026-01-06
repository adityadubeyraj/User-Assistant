"""
Streamlit ChatGPT Replica - Optimized Design

Beautiful web UI with persistent memory, multiple conversations, and branching.
"""

import streamlit as st
from datetime import datetime
from conversation_db import ConversationDB
from graph import ChatGPTReplica
from langchain_core.messages import HumanMessage, AIMessage

# Page configuration
st.set_page_config(
    page_title="ChatGPT Replica",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for minimal polish
st.markdown("""
<style>
    /* Better spacing for messages */
    .stChatMessage {
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    
    /* Smooth button transitions */
    .stButton button {
        transition: all 0.2s;
    }
    
    .stButton button:hover {
        transform: translateY(-1px);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Initialize database
@st.cache_resource
def get_db():
    return ConversationDB()

db = get_db()

# Initialize session state
if "current_conversation_id" not in st.session_state:
    convs = db.get_all_conversations()
    if not convs:
        st.session_state.current_conversation_id = db.create_conversation("New Chat")
    else:
        st.session_state.current_conversation_id = convs[0]["id"]

if "chat_instance" not in st.session_state:
    st.session_state.chat_instance = ChatGPTReplica(
        session_id=st.session_state.current_conversation_id
    )

if "current_branch" not in st.session_state:
    st.session_state.current_branch = "main"


def load_conversation(conv_id: str):
    """Load a conversation and its messages."""
    st.session_state.current_conversation_id = conv_id
    st.session_state.chat_instance = ChatGPTReplica(session_id=conv_id)
    
    messages = db.get_messages(conv_id, st.session_state.current_branch)
    st.session_state.chat_instance.state["messages"] = []
    
    for msg in messages:
        if msg["role"] == "human":
            st.session_state.chat_instance.state["messages"].append(
                HumanMessage(content=msg["content"])
            )
        elif msg["role"] == "ai":
            st.session_state.chat_instance.state["messages"].append(
                AIMessage(content=msg["content"])
            )


def generate_title(first_message: str) -> str:
    """Generate a conversation title."""
    title = first_message[:40]
    if len(first_message) > 40:
        title += "..."
    return title


# ========== SIDEBAR ==========
with st.sidebar:
    # Header
    st.markdown("### 💬 Conversations")
    
    # New chat button
    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        new_conv_id = db.create_conversation("New Chat")
        load_conversation(new_conv_id)
        st.rerun()
    
    st.divider()
    
    # Conversation list
    conversations = db.get_all_conversations()
    
    if conversations:
        for conv in conversations:
            is_current = conv["id"] == st.session_state.current_conversation_id
            
            col1, col2 = st.columns([4, 1])
            
            with col1:
                button_type = "primary" if is_current else "secondary"
                if st.button(
                    conv["title"],
                    key=f"conv_{conv['id']}",
                    use_container_width=True,
                    type=button_type
                ):
                    load_conversation(conv["id"])
                    st.rerun()
            
            with col2:
                if not is_current:
                    if st.button("🗑️", key=f"del_{conv['id']}", help="Delete conversation"):
                        db.delete_conversation(conv["id"])
                        remaining = db.get_all_conversations()
                        if remaining:
                            load_conversation(remaining[0]["id"])
                        else:
                            new_conv_id = db.create_conversation("New Chat")
                            load_conversation(new_conv_id)
                        st.rerun()
    else:
        st.info("No conversations yet. Start chatting!")
    
    st.divider()
    
    # Branches
    branches = db.get_branches(st.session_state.current_conversation_id)
    if len(branches) > 1:
        st.markdown("### 🌳 Branches")
        for branch in branches:
            is_current_branch = branch == st.session_state.current_branch
            icon = "📍" if is_current_branch else "○"
            if st.button(
                f"{icon} {branch}",
                key=f"branch_{branch}",
                use_container_width=True,
                type="primary" if is_current_branch else "secondary"
            ):
                st.session_state.current_branch = branch
                load_conversation(st.session_state.current_conversation_id)
                st.rerun()
        st.divider()
    
    # Info section
    st.caption("**📊 Stats**")
    st.caption(f"• {len(conversations)} conversations")
    st.caption(f"• {len(branches)} branches")
    st.caption("")
    st.caption("**💡 How It Works**")
    st.caption("Ask anything from past chats!")
    st.caption("AI auto-searches all conversations")


# ========== MAIN CHAT ==========
current_conv = db.get_conversation(st.session_state.current_conversation_id)

# Title
st.title(current_conv['title'])
if st.session_state.current_branch != "main":
    st.caption(f"🌿 Branch: {st.session_state.current_branch}")

# Display messages
messages = db.get_messages(
    st.session_state.current_conversation_id,
    st.session_state.current_branch
)

for idx, msg in enumerate(messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        # Branch button
        if st.button(
            "🌿 Branch from here",
            key=f"branch_from_{msg['id']}",
            help="Create alternate path from this message"
        ):
            new_branch = db.create_branch_from_message(msg["id"])
            
            messages_to_copy = messages[:idx + 1]
            for m in messages_to_copy:
                db.add_message(
                    st.session_state.current_conversation_id,
                    m["role"],
                    m["content"],
                    branch_id=new_branch
                )
            
            st.session_state.current_branch = new_branch
            load_conversation(st.session_state.current_conversation_id)
            st.rerun()

# Chat input
if prompt := st.chat_input("Message ChatGPT..."):
    # Display user message
    with st.chat_message("human"):
        st.write(prompt)
    
    # Save to database
    user_msg_id = db.add_message(
        st.session_state.current_conversation_id,
        "human",
        prompt,
        branch_id=st.session_state.current_branch
    )
    
    # Update title if first message
    if len(messages) == 0:
        title = generate_title(prompt)
        db.update_conversation_title(
            st.session_state.current_conversation_id,
            title
        )
    
    # Generate AI response
    with st.chat_message("ai"):
        with st.spinner("🤔 Thinking..."):
            response = st.session_state.chat_instance.send_message(prompt)
            st.write(response)
    
    # Save AI response
    db.add_message(
        st.session_state.current_conversation_id,
        "ai",
        response,
        parent_message_id=user_msg_id,
        branch_id=st.session_state.current_branch
    )
    
    st.rerun()

# Footer
st.markdown("---")
st.caption("🤖 Powered by Ollama + LangGraph | 100% Local & Private")
