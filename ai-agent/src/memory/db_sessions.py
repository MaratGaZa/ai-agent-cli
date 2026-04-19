"""Database sessions management using FAISS."""
import asyncio
import os
import numpy as np
import pickle
from typing import Optional
from pathlib import Path
from src.memory.session import Session
from src.core.logger import setup_logger
from src.core.errors import MemoryError

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class DBSessions:
    """Manage sessions in database (file-based with FAISS)."""
    
    def __init__(self, db_path: str = "./data/sessions.db") -> None:
        """Initialize database sessions.
        
        Args:
            db_path: Path to database file.
        """
        self.db_path = db_path
        self.sessions_dir = "./sessions"
        self.faiss_index_path = "./data/faiss.index"
        self.faiss_metadata_path = "./data/faiss_metadata.pkl"
        self.logger = setup_logger()
        
        self._ensure_directories()
        self._init_faiss()
    
    def _ensure_directories(self) -> None:
        """Ensure required directories exist."""
        os.makedirs(self.sessions_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
    
    def _init_faiss(self) -> None:
        """Initialize FAISS index."""
        if not FAISS_AVAILABLE:
            self.logger.warning("FAISS not available, long-term memory disabled")
            self.faiss_index = None
            self.faiss_metadata = []
            return
        
        try:
            # Try to load existing index
            if os.path.exists(self.faiss_index_path):
                self.faiss_index = faiss.read_index(self.faiss_index_path)
                with open(self.faiss_metadata_path, "rb") as f:
                    self.faiss_metadata = pickle.load(f)
                self.logger.info("FAISS index loaded")
            else:
                # Create new index (using 256-dimensional embeddings)
                self.faiss_index = faiss.IndexFlatL2(256)
                self.faiss_metadata = []
                self.logger.info("FAISS index initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize FAISS: {e}", exc_info=True)
            self.faiss_index = None
            self.faiss_metadata = []
    
    def _generate_embedding(self, text: str) -> Optional[np.ndarray]:
        """Generate embedding from text.
        
        Args:
            text: Text to embed.
            
        Returns:
            Embedding vector or None if FAISS not available.
        """
        if not FAISS_AVAILABLE or self.faiss_index is None:
            return None
        
        try:
            # Simple character-based embedding (256 dimensions)
            # In production, use proper embedding model like sentence-transformers
            embedding = np.zeros(256, dtype=np.float32)
            
            # Character frequency-based embedding
            for i, char in enumerate(text[:1024]):  # Limit to 1024 chars
                idx = (ord(char) * 7 + i * 13) % 256
                embedding[idx] += 1.0
            
            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding
        except Exception as e:
            self.logger.error(f"Failed to generate embedding: {e}", exc_info=True)
            return None
    
    async def save_session(self, session: Session) -> None:
        """Save session to database.
        
        Args:
            session: Session to save.
            
        Raises:
            MemoryError: If save fails.
        """
        try:
            file_path = os.path.join(
                self.sessions_dir,
                f"{session.session_id}.yaml"
            )
            
            with open(file_path, "w") as f:
                f.write(session.to_yaml())
                
            self.logger.info(f"Session saved: {session.session_id}")
            
        except Exception as e:
            self.logger.error(f"Failed to save session: {e}", exc_info=True)
            raise MemoryError(f"Failed to save session: {e}") from e
    
    async def load_session(self, session_id: str) -> Optional[Session]:
        """Load session from database.
        
        Args:
            session_id: Session identifier.
            
        Returns:
            Session instance or None if not found.
        """
        try:
            file_path = os.path.join(
                self.sessions_dir,
                f"{session_id}.yaml"
            )
            
            if not os.path.exists(file_path):
                return None
            
            with open(file_path, "r") as f:
                yaml_content = f.read()
            
            session = Session.from_yaml(yaml_content)
            
            self.logger.info(f"Session loaded: {session_id}")
            
            return session
            
        except Exception as e:
            self.logger.error(f"Failed to load session: {e}", exc_info=True)
            return None
    
    async def list_sessions(self) -> list[str]:
        """List all session IDs.
        
        Returns:
            List of session IDs.
        """
        try:
            files = os.listdir(self.sessions_dir)
            session_ids = [
                f.replace(".yaml", "")
                for f in files
                if f.endswith(".yaml")
            ]
            
            session_ids.sort()
            return session_ids
            
        except Exception as e:
            self.logger.error(f"Failed to list sessions: {e}", exc_info=True)
            return []
    
    async def delete_session(self, session_id: str) -> None:
        """Delete session from database.
        
        Args:
            session_id: Session identifier.
        """
        try:
            file_path = os.path.join(
                self.sessions_dir,
                f"{session_id}.yaml"
            )
            
            if os.path.exists(file_path):
                os.remove(file_path)
                self.logger.info(f"Session deleted: {session_id}")
                
        except Exception as e:
            self.logger.error(f"Failed to delete session: {e}", exc_info=True)
    
    async def session_exists(self, session_id: str) -> bool:
        """Check if session exists.
        
        Args:
            session_id: Session identifier.
            
        Returns:
            True if exists, False otherwise.
        """
        file_path = os.path.join(
            self.sessions_dir,
            f"{session_id}.yaml"
        )
        
        return os.path.exists(file_path)
    
    async def get_last_session(self) -> Optional[str]:
        """Get last session ID.
        
        Returns:
            Last session ID or None if no sessions.
        """
        try:
            sessions = await self.list_sessions()
            
            if not sessions:
                return None
            
            sessions.sort()
            return sessions[-1]
            
        except Exception as e:
            self.logger.error(f"Failed to get last session: {e}", exc_info=True)
            return None
    
    async def save_to_file(
        self,
        session: Session,
        file_path: str
    ) -> None:
        """Save session to specific file path.
        
        Args:
            session: Session to save.
            file_path: Target file path.
        """
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, "w") as f:
                f.write(session.to_yaml())
                
        except Exception as e:
            self.logger.error(f"Failed to save to file: {e}", exc_info=True)
            raise MemoryError(f"Failed to save to file: {e}") from e
    
    async def load_from_file(self, file_path: str) -> Optional[Session]:
        """Load session from specific file path.
        
        Args:
            file_path: Source file path.
            
        Returns:
            Session instance or None if not found.
        """
        try:
            if not os.path.exists(file_path):
                return None
            
            with open(file_path, "r") as f:
                yaml_content = f.read()
            
            session_id = Path(file_path).stem
            session = Session.from_yaml(yaml_content)
            session.session_id = session_id
            
            return session
            
        except Exception as e:
            self.logger.error(f"Failed to load from file: {e}", exc_info=True)
            return None
    
    async def compress_and_store(self, session: Session) -> None:
        """Compress session and store in vector database.
        
        Args:
            session: Session to compress and store.
        """
        await self._store_in_faiss(session)
    
    async def _store_in_faiss(self, session: Session) -> None:
        """Store session in FAISS vector database.
        
        Args:
            session: Session to store.
        """
        if not FAISS_AVAILABLE or self.faiss_index is None:
            self.logger.warning("FAISS not available, skipping storage")
            return
        
        try:
            # Combine all messages into a single text
            messages_text = "\n".join(
                f"{msg['role']}: {msg['content']}"
                for msg in session.messages
            )
            
            # Generate embedding
            embedding = self._generate_embedding(messages_text)
            
            if embedding is None:
                self.logger.warning("Failed to generate embedding, skipping storage")
                return
            
            # Add to FAISS index
            embedding = embedding.reshape(1, -1).astype('float32')
            self.faiss_index.add(embedding)
            
            # Store metadata
            self.faiss_metadata.append({
                "session_id": session.session_id,
                "text": messages_text,
                "token_count": session.token_count
            })
            
            # Save index and metadata
            faiss.write_index(self.faiss_index, self.faiss_index_path)
            with open(self.faiss_metadata_path, "wb") as f:
                pickle.dump(self.faiss_metadata, f)
            
            self.logger.info(f"Session stored in FAISS: {session.session_id}")
            
        except Exception as e:
            self.logger.error(f"Failed to store in FAISS: {e}", exc_info=True)
    
    async def restore_from_faiss(self, session_id: str) -> Optional[Session]:
        """Restore session from vector database.
        
        Args:
            session_id: Session identifier.
            
        Returns:
            Session instance or None if not found.
        """
        return await self._retrieve_from_faiss(session_id)
    
    async def _retrieve_from_faiss(self, session_id: str) -> Optional[Session]:
        """Retrieve session from FAISS vector database.
        
        Args:
            session_id: Session identifier.
            
        Returns:
            Session instance or None if not found.
        """
        if not FAISS_AVAILABLE or self.faiss_index is None:
            self.logger.warning("FAISS not available, skipping retrieval")
            return None
        
        try:
            # Find session in metadata
            for i, meta in enumerate(self.faiss_metadata):
                if meta["session_id"] == session_id:
                    # Create session from stored data
                    session = Session(session_id=session_id)
                    session.messages = []
                    
                    # Parse stored text back into messages
                    lines = meta["text"].split("\n")
                    current_role = None
                    current_content = []
                    
                    for line in lines:
                        if line.startswith("user: "):
                            if current_role:
                                session.messages.append({
                                    "role": current_role,
                                    "content": "\n".join(current_content)
                                })
                            current_role = "user"
                            current_content = [line[6:]]
                        elif line.startswith("assistant: "):
                            if current_role:
                                session.messages.append({
                                    "role": current_role,
                                    "content": "\n".join(current_content)
                                })
                            current_role = "assistant"
                            current_content = [line[11:]]
                        elif current_role:
                            current_content.append(line)
                    
                    if current_role:
                        session.messages.append({
                            "role": current_role,
                            "content": "\n".join(current_content)
                        })
                    
                    session.token_count = meta["token_count"]
                    self.logger.info(f"Session restored from FAISS: {session_id}")
                    return session
            
            self.logger.warning(f"Session not found in FAISS: {session_id}")
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve from FAISS: {e}", exc_info=True)
            return None
    
    async def search_similar(self, query: str, k: int = 5) -> list[dict]:
        """Search for similar sessions in FAISS.
        
        Args:
            query: Search query.
            k: Number of results to return.
            
        Returns:
            List of similar session metadata.
        """
        if not FAISS_AVAILABLE or self.faiss_index is None:
            self.logger.warning("FAISS not available, skipping search")
            return []
        
        try:
            if self.faiss_index.ntotal == 0:
                return []
            
            # Generate embedding for query
            embedding = self._generate_embedding(query)
            
            if embedding is None:
                return []
            
            # Search in FAISS
            embedding = embedding.reshape(1, -1).astype('float32')
            distances, indices = self.faiss_index.search(embedding, k)
            
            # Return metadata for similar sessions
            results = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.faiss_metadata):
                    results.append({
                        "session_id": self.faiss_metadata[idx]["session_id"],
                        "distance": float(distances[0][i]),
                        "text": self.faiss_metadata[idx]["text"][:200] + "..." if len(self.faiss_metadata[idx]["text"]) > 200 else self.faiss_metadata[idx]["text"]
                    })
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to search FAISS: {e}", exc_info=True)
            return []
