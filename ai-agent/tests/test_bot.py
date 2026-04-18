"""Unit tests for message handler and bot."""
import pytest
from unittest.mock import AsyncMock, Mock, patch
from src.handlers.message_handler import MessageHandler
from src.core.errors import LLMUnavailableError, LLMTimeoutError


class TestMessageHandler:
    """Test message handler functionality."""

    @pytest.fixture
    def handler(self):
        """Create message handler instance."""
        mock_llm_service = AsyncMock()
        return MessageHandler(llm_service=mock_llm_service)

    @pytest.mark.asyncio
    async def test_process_simple_message(self, handler):
        """Test processing simple message without tools."""
        handler.llm_service.generate_response = AsyncMock(return_value='{"final_answer": "Hello!"}')
        handler.llm_service.determine_response_type = Mock(return_value="final_answer")
        handler.llm_service.parse_final_answer = Mock(return_value="Hello!")
        
        result = await handler.process_message("Hello")
        
        assert result == "Hello!"
        handler.llm_service.generate_response.assert_called_once()

    @pytest.mark.asyncio
    async def test_process_message_with_weather_tool(self, handler):
        """Test processing message requiring weather tool."""
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "Need weather", "action": "weather", "args": {"city": "Moscow"}}',
            '{"final_answer": "Weather in Moscow is 20C"}'
        ])
        handler.llm_service.determine_response_type = Mock(side_effect=["action", "final_answer"])
        handler.llm_service.parse_action = Mock(return_value={"action": "weather", "args": {"city": "Moscow"}})
        handler.llm_service.parse_final_answer = Mock(return_value="Weather in Moscow is 20C")
        
        with patch('src.tools.weather.WeatherTool.execute') as mock_weather:
            mock_weather = AsyncMock(return_value='{"temp": 20, "city": "Moscow"}')
            
            result = await handler.process_message("What's the weather in Moscow?")
            
            assert result == "Weather in Moscow is 20C"
            assert handler.llm_service.generate_response.call_count == 2

    @pytest.mark.asyncio
    async def test_process_exit_command(self, handler):
        """Test processing /exit command."""
        result = await handler.process_message("/exit")
        assert result is None

    @pytest.mark.asyncio
    async def test_process_new_command(self, handler):
        """Test processing /new command."""
        result = await handler.process_message("/new")
        assert result == "New session created"

    @pytest.mark.asyncio
    async def test_process_ses_command(self, handler):
        """Test processing /ses command."""
        result = await handler.process_message("/ses")
        assert result == "Session selection"

    @pytest.mark.asyncio
    async def test_process_models_command(self, handler):
        """Test processing /models command."""
        result = await handler.process_message("/models")
        assert result == "Model selection"

    @pytest.mark.asyncio
    async def test_process_empty_message(self, handler):
        """Test processing empty message."""
        result = await handler.process_message("")
        assert result == "Empty message"

    @pytest.mark.asyncio
    async def test_process_message_llm_unavailable(self, handler):
        """Test processing message when LLM is unavailable."""
        handler.llm_service.generate_response = AsyncMock(side_effect=LLMUnavailableError("LLM unavailable"))
        
        result = await handler.process_message("Hello")
        assert result == "LLM is unavailable"

    @pytest.mark.asyncio
    async def test_process_message_timeout(self, handler):
        """Test processing message with timeout."""
        handler.llm_service.generate_response = AsyncMock(side_effect=LLMTimeoutError("Timeout"))
        
        result = await handler.process_message("Hello")
        assert result == "Request timeout"

    @pytest.mark.asyncio
    async def test_process_message_max_steps(self, handler):
        """Test processing message that exceeds max steps."""
        # Return different actions to avoid loop detection
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "test1", "action": "weather", "args": {"city": "Moscow"}}',
            '{"thought": "test2", "action": "weather", "args": {"city": "London"}}',
            '{"thought": "test3", "action": "weather", "args": {"city": "Paris"}}',
            '{"thought": "test4", "action": "weather", "args": {"city": "Berlin"}}',
            '{"thought": "test5", "action": "weather", "args": {"city": "Rome"}}',
            '{"thought": "test6", "action": "weather", "args": {"city": "Madrid"}}',
            '{"thought": "test7", "action": "weather", "args": {"city": "Tokyo"}}',
            '{"thought": "test8", "action": "weather", "args": {"city": "Beijing"}}',
            '{"thought": "test9", "action": "weather", "args": {"city": "Seoul"}}',
            '{"thought": "test10", "action": "weather", "args": {"city": "Bangkok"}}',
            '{"thought": "test11", "action": "weather", "args": {"city": "Singapore"}}'
        ])
        handler.llm_service.determine_response_type = Mock(return_value="action")
        handler.llm_service.parse_action = Mock(side_effect=[
            {"action": "weather", "args": {"city": "Moscow"}},
            {"action": "weather", "args": {"city": "London"}},
            {"action": "weather", "args": {"city": "Paris"}},
            {"action": "weather", "args": {"city": "Berlin"}},
            {"action": "weather", "args": {"city": "Rome"}},
            {"action": "weather", "args": {"city": "Madrid"}},
            {"action": "weather", "args": {"city": "Tokyo"}},
            {"action": "weather", "args": {"city": "Beijing"}},
            {"action": "weather", "args": {"city": "Seoul"}},
            {"action": "weather", "args": {"city": "Bangkok"}},
            {"action": "weather", "args": {"city": "Singapore"}}
        ])
        
        with patch('src.tools.weather.WeatherTool.execute') as mock_weather:
            mock_weather = AsyncMock(return_value='{"temp": 20}')
            
            result = await handler.process_message("test")
            assert result == "Max steps reached"

    @pytest.mark.asyncio
    async def test_process_message_loop_detection(self, handler):
        """Test processing message with loop detection."""
        handler.llm_service.generate_response = AsyncMock(return_value='{"thought": "test", "action": "weather", "args": {"city": "Moscow"}}')
        handler.llm_service.determine_response_type = Mock(return_value="action")
        handler.llm_service.parse_action = Mock(return_value={"action": "weather", "args": {"city": "Moscow"}})
        
        with patch('src.tools.weather.WeatherTool.execute') as mock_weather:
            mock_weather = AsyncMock(return_value='{"temp": 20}')
            
            result = await handler.process_message("test")
            assert result == "Loop detected"

    @pytest.mark.asyncio
    async def test_process_message_queue_two_messages(self, handler):
        """Test processing queue with 2 messages."""
        handler.llm_service.generate_response = AsyncMock(return_value='{"final_answer": "Done"}')
        handler.llm_service.determine_response_type = Mock(return_value="final_answer")
        handler.llm_service.parse_final_answer = Mock(return_value="Done")
        
        await handler.add_to_queue("First")
        await handler.add_to_queue("Second")
        
        assert handler.get_queue_size() == 2

    @pytest.mark.asyncio
    async def test_process_message_queue_overflow(self, handler):
        """Test processing queue overflow (3rd message)."""
        await handler.add_to_queue("First")
        await handler.add_to_queue("Second")
        result = await handler.add_to_queue("Third")
        
        assert result == False

    @pytest.mark.asyncio
    async def test_process_message_invalid_json(self, handler):
        """Test processing message with invalid JSON response."""
        handler.llm_service.generate_response = AsyncMock(return_value="not json")
        handler.llm_service.determine_response_type = Mock(return_value="invalid")
        
        result = await handler.process_message("Hello")
        assert result == "Invalid response format"

    @pytest.mark.asyncio
    async def test_process_message_with_calculator_tool(self, handler):
        """Test processing message requiring calculator tool."""
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "Need calc", "action": "calculator", "args": {"expression": "2+2"}}',
            '{"final_answer": "4"}'
        ])
        handler.llm_service.determine_response_type = Mock(side_effect=["action", "final_answer"])
        handler.llm_service.parse_action = Mock(return_value={"action": "calculator", "args": {"expression": "2+2"}})
        handler.llm_service.parse_final_answer = Mock(return_value="4")
        
        with patch('src.tools.calc.CalculatorTool.execute') as mock_calc:
            mock_calc = AsyncMock(return_value='{"result": 4}')
            
            result = await handler.process_message("What is 2+2?")
            
            assert result == "4"

    @pytest.mark.asyncio
    async def test_process_message_with_file_tool(self, handler):
        """Test processing message requiring file tool."""
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "Need list files", "action": "files", "args": {"command": "ls", "path": "."}}',
            '{"final_answer": "Files listed"}'
        ])
        handler.llm_service.determine_response_type = Mock(side_effect=["action", "final_answer"])
        handler.llm_service.parse_action = Mock(return_value={"action": "files", "args": {"command": "ls", "path": "."}})
        handler.llm_service.parse_final_answer = Mock(return_value="Files listed")
        
        with patch('src.tools.files.FilesTool.execute') as mock_files:
            mock_files = AsyncMock(return_value='{"files": ["test.txt"]}')
            
            result = await handler.process_message("List files")
            
            assert result == "Files listed"

    @pytest.mark.asyncio
    async def test_process_message_with_search_tool(self, handler):
        """Test processing message requiring search tool."""
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "Need search", "action": "search", "args": {"query": "test"}}',
            '{"final_answer": "Search results"}'
        ])
        handler.llm_service.determine_response_type = Mock(side_effect=["action", "final_answer"])
        handler.llm_service.parse_action = Mock(return_value={"action": "search", "args": {"query": "test"}})
        handler.llm_service.parse_final_answer = Mock(return_value="Search results")
        
        with patch('src.tools.search.SearchTool.execute') as mock_search:
            mock_search = AsyncMock(return_value='{"results": ["result1"]}')
            
            result = await handler.process_message("Search for test")
            
            assert result == "Search results"

    @pytest.mark.asyncio
    async def test_process_message_tool_failure(self, handler):
        """Test processing message when tool fails."""
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "Need weather", "action": "weather", "args": {"city": "Moscow"}}',
            '{"final_answer": "Tool failed"}'
        ])
        handler.llm_service.determine_response_type = Mock(side_effect=["action", "final_answer"])
        handler.llm_service.parse_action = Mock(return_value={"action": "weather", "args": {"city": "Moscow"}})
        handler.llm_service.parse_final_answer = Mock(return_value="Tool failed")
        
        with patch('src.tools.weather.WeatherTool.execute') as mock_weather:
            mock_weather = AsyncMock(side_effect=Exception("Tool error"))
            
            result = await handler.process_message("Weather in Moscow?")
            
            assert result == "Tool failed"

    @pytest.mark.asyncio
    async def test_process_message_prohibited_command(self, handler):
        """Test processing message with prohibited command (sudo/rm)."""
        handler.llm_service.generate_response = AsyncMock(side_effect=[
            '{"thought": "Need delete", "action": "files", "args": {"command": "rm", "path": "test.txt"}}',
            '{"final_answer": "Prohibited command"}'
        ])
        handler.llm_service.determine_response_type = Mock(side_effect=["action", "final_answer"])
        handler.llm_service.parse_action = Mock(return_value={"action": "files", "args": {"command": "rm", "path": "test.txt"}})
        handler.llm_service.parse_final_answer = Mock(return_value="Prohibited command")
        
        with patch('src.tools.files.FilesTool.execute') as mock_files:
            mock_files = AsyncMock(return_value='{"error": "Prohibited"}')
            
            result = await handler.process_message("Delete test.txt")
            
            assert result == "Prohibited command"
