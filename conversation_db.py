"""
Conversation Database Manager

Handles persistent storage of conversations and messages using SQLite.
Supports multiple conversations and branching like ChatGPT.
"""

import sqlite3
import uuid
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path


class ConversationDB:
    """Manages conversation storage with SQLite."""
    
    def __init__(self, db_path: str = "conversations.db"):
        """Initialize database connection and create tables if needed."""
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row  # Access columns by name
        self._create_tables()
    
    def _create_tables(self):
        """Create database tables if they don't exist."""
        cursor = self.conn.cursor()
        
        # Conversations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL
            )
        """)
        
        # Messages table with branching support
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                parent_message_id INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                branch_id TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (parent_message_id) REFERENCES messages(id)
            )
        """)
        
        # User memory table - GLOBAL MEMORY across all conversations
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT UNIQUE NOT NULL,
                value TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL
            )
        """)
        
        # Create indexes for better performance
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_messages 
            ON messages(conversation_id)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_parent_message 
            ON messages(parent_message_id)
        """)
        
        self.conn.commit()
    
    def create_conversation(self, title: str = "New Chat") -> str:
        """Create a new conversation and return its ID."""
        conv_id = str(uuid.uuid4())
        now = datetime.now()
        
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO conversations (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
        """, (conv_id, title, now, now))
        
        self.conn.commit()
        return conv_id
    
    def get_all_conversations(self) -> List[Dict]:
        """Get list of all conversations."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC
        """)
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_conversation(self, conv_id: str) -> Optional[Dict]:
        """Get conversation details."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE id = ?
        """, (conv_id,))
        
        row = cursor.fetchone()
        return dict(row) if row else None
    
    def update_conversation_title(self, conv_id: str, title: str):
        """Update conversation title."""
        cursor = self.conn.cursor()
        cursor.execute("""
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ?
        """, (title, datetime.now(), conv_id))
        
        self.conn.commit()
    
    def delete_conversation(self, conv_id: str):
        """Delete a conversation and all its messages."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        self.conn.commit()
    
    def add_message(
        self, 
        conv_id: str, 
        role: str, 
        content: str,
        parent_message_id: Optional[int] = None,
        branch_id: str = "main"
    ) -> int:
        """Add a message to a conversation."""
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO messages 
            (conversation_id, parent_message_id, role, content, timestamp, branch_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (conv_id, parent_message_id, role, content, datetime.now(), branch_id))
        
        # Update conversation's updated_at timestamp
        cursor.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
        """, (datetime.now(), conv_id))
        
        self.conn.commit()
        return cursor.lastrowid
    
    def get_messages(
        self, 
        conv_id: str, 
        branch_id: str = "main"
    ) -> List[Dict]:
        """Get all messages in a conversation for a specific branch."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, role, content, timestamp, parent_message_id, branch_id
            FROM messages
            WHERE conversation_id = ? AND branch_id = ?
            ORDER BY timestamp ASC
        """, (conv_id, branch_id))
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_message(self, message_id: int) -> Optional[Dict]:
        """Get a specific message by ID."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, conversation_id, role, content, timestamp, parent_message_id, branch_id
            FROM messages
            WHERE id = ?
        """, (message_id,))
        
        row = cursor.fetchone()
        return dict(row) if row else None
    
    def get_branches(self, conv_id: str) -> List[str]:
        """Get all branch IDs for a conversation."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT DISTINCT branch_id
            FROM messages
            WHERE conversation_id = ?
            ORDER BY branch_id
        """, (conv_id,))
        
        return [row[0] for row in cursor.fetchall()]
    
    def create_branch_from_message(
        self, 
        message_id: int, 
        new_branch_id: Optional[str] = None
    ) -> str:
        """Create a new branch starting from a specific message."""
        if new_branch_id is None:
            new_branch_id = f"branch_{uuid.uuid4().hex[:8]}"
        
        # Get the original message to find its conversation
        message = self.get_message(message_id)
        if not message:
            raise ValueError(f"Message {message_id} not found")
        
        return new_branch_id
    
    def save_user_memory(self, key: str, value: str):
        """Save a user memory fact that persists across all conversations."""
        cursor = self.conn.cursor()
        now = datetime.now()
        
        cursor.execute("""
            INSERT INTO user_memory (key, value, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
        """, (key, value, now, now))
        
        self.conn.commit()
    
    def get_user_memory(self, key: str) -> Optional[str]:
        """Get a specific user memory fact."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT value FROM user_memory WHERE key = ?
        """, (key,))
        
        row = cursor.fetchone()
        return row[0] if row else None
    
    def get_all_user_memory(self) -> Dict[str, str]:
        """Get all user memory facts."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT key, value FROM user_memory
            ORDER BY updated_at DESC
        """)
        
        return {row[0]: row[1] for row in cursor.fetchall()}
    
    def delete_user_memory(self, key: str):
        """Delete a specific user memory fact."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM user_memory WHERE key = ?", (key,))
        self.conn.commit()
    
    def search_conversations(self, query: str, limit: int = 3, exclude_conv_id: str = None) -> List[Dict]:
        """
        Search across all conversations for relevant content.
        Returns conversations containing the query with their messages.
        Excludes the specified conversation ID if provided.
        """
        cursor = self.conn.cursor()
        
        if exclude_conv_id:
            cursor.execute("""
                SELECT DISTINCT c.id, c.title, m.content, m.timestamp, m.role
                FROM conversations c
                JOIN messages m ON c.id = m.conversation_id
                WHERE (m.content LIKE ? OR c.title LIKE ?) AND c.id != ?
                ORDER BY m.timestamp DESC
                LIMIT ?
            """, (f"%{query}%", f"%{query}%", exclude_conv_id, limit * 20))
        else:
            cursor.execute("""
                SELECT DISTINCT c.id, c.title, m.content, m.timestamp, m.role
                FROM conversations c
                JOIN messages m ON c.id = m.conversation_id
                WHERE m.content LIKE ? OR c.title LIKE ?
                ORDER BY m.timestamp DESC
                LIMIT ?
            """, (f"%{query}%", f"%{query}%", limit * 20))
        
        # Group by conversation
        results = {}
        for row in cursor.fetchall():
            conv_id = row[0]
            if conv_id not in results:
                results[conv_id] = {
                    "conversation_id": conv_id,
                    "title": row[1],
                    "matching_messages": [],
                    "last_timestamp": row[3]
                }
            # Include role information for context
            message_text = f"[{row[4]}] {row[2]}"
            results[conv_id]["matching_messages"].append(message_text)
        
        # Return top N conversations
        sorted_results = sorted(
            results.values(),
            key=lambda x: x["last_timestamp"],
            reverse=True
        )
        return sorted_results[:limit]
    
    def get_recent_conversations(self, limit: int = 2, exclude_conv_id: str = None) -> List[Dict]:
        """
        Get the most recent conversations (by last update time).
        Used as fallback when keyword search yields no results.
        """
        cursor = self.conn.cursor()
        
        if exclude_conv_id:
            cursor.execute("""
                SELECT c.id, c.title, c.updated_at
                FROM conversations c
                WHERE c.id != ?
                ORDER BY c.updated_at DESC
                LIMIT ?
            """, (exclude_conv_id, limit))
        else:
            cursor.execute("""
                SELECT c.id, c.title, c.updated_at
                FROM conversations c
                ORDER BY c.updated_at DESC
                LIMIT ?
            """, (limit,))
        
        results = []
        for row in cursor.fetchall():
            conv_id = row[0]
            title = row[1]
            
            # Get recent messages from this conversation
            cursor.execute("""
                SELECT role, content
                FROM messages
                WHERE conversation_id = ?
                ORDER BY timestamp DESC
                LIMIT 6
            """, (conv_id,))
            
            messages = [f"[{m[0]}] {m[1]}" for m in cursor.fetchall()]
            
            results.append({
                "conversation_id": conv_id,
                "title": title,
                "matching_messages": messages,
                "last_timestamp": row[2]
            })
        
        return results
    
    def close(self):
        """Close database connection."""
        self.conn.close()
