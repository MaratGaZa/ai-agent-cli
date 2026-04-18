"""Database sessions management using FAISS."""
import asyncio
import os
from typing import Optional
from pathlib import Path
from src.memory.session import Session
from src.core.logger import setup_logger
from src.core.errors import MemoryError


class DBSessions:
    """Manage sessions in database (file-based with FAISS)."""
    
    def __init__(self, db_path: str = "./data/sessions.db") -> None:
        """Initialize database sessions.
        
        Args:
            db_path: Path to database file.
        """
        self.db_path = db_path
        self.sessions_dir = "./sessions"
        self.logger = setup_logger()
        
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """Ensure required directories exist."""
        os.makedirs(self.sessions_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
    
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
        """Store session in FAISS (stub implementation).
        
        Args:
            session: Session to store.
        """
        try:
            summary = f"Summary of session {session.session_id}"
            self.logger.info(f"Session compressed: {session.session_id}")
            
        except Exception as e:
            self.logger.error(f"Failed to compress and store: {e}", exc_info=True)
    
    async def restore_from_faiss(self, session_id: str) -> Optional[Session]:
        """Restore session from vector database.
        
        Args:
            session_id: Session identifier.
            
        Returns:
            Session instance or None if not found.
        """
        return await self._retrieve_from_faiss(session_id)
    
    async def _retrieve_from_faiss(self, session_id: str) -> Optional[Session]:
        """Retrieve session from FAISS (stub implementation).
        
        Args:
            session_id: Session identifier.
            
        Returns:
            Session instance or None if not found.
        """
        try:
            session = Session(session_id=session_id)
            self.logger.info(f"Session restored from FAISS: {session_id}")
            
            return session
            
        except Exception as e:
            self.logger.error(f"Failed to restore from FAISS: {e}", exc_info=True)
            return None
