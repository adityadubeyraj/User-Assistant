# 🤖 ChatGPT Replica - Quick Start

## 🚀 Start the App

```bash
streamlit run app.py
```

Your browser opens to: `http://localhost:8502`

## ✨ Features

✅ **Multiple Conversations** - Unlimited chats  
✅ **Persistent Memory** - Never lose anything  
✅ **Global Memory** - Remembers you across all chats  
✅ **Branching** - Create alternate conversation paths  
✅ **100% Local** - No data leaves your PC  

## 📁 Essential Files

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit web app |
| `graph.py` | LangGraph chat logic |
| `conversation_db.py` | Database manager |
| `rag.py` | Document Q&A system |
| `conversations.db` | SQLite database (auto-created) |

## 💡 How to Use

### Start Chatting
1. Type message at bottom
2. Press Enter
3. AI responds

### Create New Chat
- Click "➕ New Chat" in sidebar

### Switch Conversations
- Click any conversation title in sidebar

### Branch Conversations
- Click "🌿 Branch from here" on any message
- Create alternate conversation path

### Global Memory
Tell the AI about yourself:
- "My name is [name]"
- "I like [thing]"
- "My favorite [item] is [value]"

AI remembers in ALL conversations!

## 🧠 Memory Section
Check sidebar "🧠 Memory" to see:
- Your name
- Preferences
- Facts you've mentioned

Click ❌ to delete any memory.

## 🎯 Tips

**Best Practices:**
- One topic per conversation
- Use branching for "what if" scenarios
- Tell AI your preferences once, it remembers everywhere

**Examples:**
1. Tell name in Chat 1
2. Create Chat 2
3. Ask "What's my name?"
4. It remembers! ✨

## ⚡ Performance

- **Response time**: 2-5 seconds
- **Runs offline**: After initial Ollama setup
- **Storage**: Unlimited conversations
- **Privacy**: Everything stays local

## 🛠️ Troubleshooting

**App won't start?**
```bash
pip install streamlit
streamlit run app.py
```

**Ollama not responding?**
- Check if running: `ollama list`
- Restart: `ollama serve`

**Want to reset?**
- Delete `conversations.db`
- Restart app

---

**Enjoy your local ChatGPT! 🎉**
