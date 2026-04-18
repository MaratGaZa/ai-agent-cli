"""Unit tests for memory management."""
import os
import pytest
from unittest.mock import AsyncMock, Mock, patch
import yaml
from src.memory.session import Session
from src.memory.db_sessions import DBSessions


class TestSession:
    """Test session functionality."""

    @pytest.fixture
    def session(self):
        """Create session instance."""
        return Session(session_id="test_session")

    def test_session_initialization(self, session):
        """Test session initialization."""
        assert session.session_id == "test_session"
        assert session.messages == []
        assert session.token_count == 0

    def test_session_add_message(self, session):
        """Test adding message to session."""
        session.add_message("user", "Hello")
        
        assert len(session.messages) == 1
        assert session.messages[0]["role"] == "user"
        assert session.messages[0]["content"] == "Hello"

    def test_session_token_count_increases(self, session):
        """Test token count increases with messages."""
        initial_count = session.token_count
        session.add_message("user", "Hello")
        
        assert session.token_count > initial_count

    def test_session_token_limit_check(self, session):
        """Test token limit check."""
        session.token_limit = 10000
        
        # Add messages until limit
        for i in range(100):
            session.add_message("user", "test message " * 10)
        
        assert session.token_count <= session.token_limit

    def test_session_to_yaml(self, session):
        """Test session serialization to YAML."""
        session.add_message("user", "Hello")
        session.add_message("assistant", "Hi there")
        
        yaml_str = session.to_yaml()
        
        assert "user" in yaml_str
        assert "Hello" in yaml_str

    def test_session_from_yaml(self, session):
        """Test session deserialization from YAML."""
        yaml_content = """
messages:
  - role: user
    content: Hello
  - role: assistant
    content: Hi there
token_count: 10
"""
        
        loaded_session = Session.from_yaml(yaml_content)
        
        assert len(loaded_session.messages) == 2
        assert loaded_session.messages[0]["content"] == "Hello"

    @pytest.mark.asyncio
    async def test_session_compress_memory(self, session):
        """Test memory compression."""
        session.add_message("user", "Hello")
        session.add_message("assistant", "Hi")
        
        with patch('src.services.llm_service.LLMService.generate_response') as mock_llm:
            mock_llm = AsyncMock(return_value="Summary: User greeted and assistant responded")
            
            compressed = await session.compress_memory(mock_llm)
            
            assert "Summary" in compressed
            assert len(compressed) < len(session.to_yaml())

    def test_session_clear(self, session):
        """Test clearing session."""
        session.add_message("user", "Hello")
        session.clear()
        
        assert len(session.messages) == 0
        assert session.token_count == 0


class TestDBSessions:
    """Test database sessions functionality."""

    @pytest.fixture
    def db(self, tmp_path):
        """Create database sessions instance."""
        db = DBSessions(db_path=str(tmp_path / "test.db"))
        db.sessions_dir = str(tmp_path / "sessions")
        os.makedirs(db.sessions_dir, exist_ok=True)
        yield db
        # Cleanup
        import shutil
        if os.path.exists(db.sessions_dir):
            shutil.rmtree(db.sessions_dir)

    @pytest.mark.asyncio
    async def test_save_session(self, db):
        """Test saving session to database."""
        session = Session(session_id="test_session")
        session.add_message("user", "Hello")
        
        await db.save_session(session)
        
        assert await db.session_exists("test_session")

    @pytest.mark.asyncio
    async def test_load_session(self, db):
        """Test loading session from database."""
        session = Session(session_id="test_session")
        session.add_message("user", "Hello")
        
        await db.save_session(session)
        loaded_session = await db.load_session("test_session")
        
        assert loaded_session.session_id == "test_session"
        assert len(loaded_session.messages) == 1
        assert loaded_session.messages[0]["content"] == "Hello"

    @pytest.mark.asyncio
    async def test_list_sessions(self, db):
        """Test listing all sessions."""
        session1 = Session(session_id="session1")
        session2 = Session(session_id="session2")
        
        await db.save_session(session1)
        await db.save_session(session2)
        
        sessions = await db.list_sessions()
        
        assert len(sessions) == 2
        assert "session1" in sessions
        assert "session2" in sessions

    @pytest.mark.asyncio
    async def test_delete_session(self, db):
        """Test deleting session."""
        session = Session(session_id="test_session")
        await db.save_session(session)
        
        await db.delete_session("test_session")
        
        assert not await db.session_exists("test_session")

    @pytest.mark.asyncio
    async def test_get_last_session(self, db):
        """Test getting last session."""
        session1 = Session(session_id="session1")
        session2 = Session(session_id="session2")
        
        await db.save_session(session1)
        await db.save_session(session2)
        
        last_session = await db.get_last_session()
        
        assert last_session == "session2"

    @pytest.mark.asyncio
    async def test_session_exists(self, db):
        """Test checking if session exists."""
        session = Session(session_id="test_session")
        
        assert not await db.session_exists("test_session")
        
        await db.save_session(session)
        
        assert await db.session_exists("test_session")

    @pytest.mark.asyncio
    async def test_load_nonexistent_session(self, db):
        """Test loading non-existent session."""
        session = await db.load_session("nonexistent")
        
        assert session is None

    @pytest.mark.asyncio
    async def test_save_to_file(self, db, tmp_path):
        """Test saving session to file."""
        session = Session(session_id="test_session")
        session.add_message("user", "Hello")
        
        file_path = tmp_path / "sessions" / "test_session.yaml"
        await db.save_to_file(session, str(file_path))
        
        assert file_path.exists()
        
        with open(file_path, 'r') as f:
            content = f.read()
            assert "Hello" in content

    @pytest.mark.asyncio
    async def test_load_from_file(self, db, tmp_path):
        """Test loading session from file."""
        file_path = tmp_path / "sessions" / "test_session.yaml"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        yaml_content = """
messages:
  - role: user
    content: Hello
token_count: 5
"""
        with open(file_path, 'w') as f:
            f.write(yaml_content)
        
        session = await db.load_from_file(str(file_path))
        
        assert session.session_id == "test_session"
        assert len(session.messages) == 1

    @pytest.mark.asyncio
    async def test_compress_and_store(self, db):
        """Test compressing and storing session in vector database."""
        session = Session(session_id="test_session")
        session.add_message("user", "Hello")
        
        with patch('src.memory.db_sessions.DBSessions._store_in_faiss') as mock_faiss:
            await db.compress_and_store(session)
            
            mock_faiss.assert_called_once()

    @pytest.mark.asyncio
    async def test_restore_from_faiss(self, db):
        """Test restoring session from vector database."""
        with patch('src.memory.db_sessions.DBSessions._retrieve_from_faiss') as mock_faiss:
            mock_faiss.return_value = Session(session_id="test_session")
            
            session = await db.restore_from_faiss("test_session")
            
            assert session.session_id == "test_session"
            mock_faiss.assert_called_once()
