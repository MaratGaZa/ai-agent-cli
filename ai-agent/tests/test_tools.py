"""Unit tests for tools."""
import pytest
from unittest.mock import AsyncMock, Mock, patch
from src.tools.weather import WeatherTool
from src.tools.calc import CalculatorTool
from src.tools.files import FilesTool
from src.tools.search import SearchTool


class TestWeatherTool:
    """Test weather tool functionality."""

    @pytest.fixture
    def tool(self):
        """Create weather tool instance."""
        return WeatherTool()

    @pytest.mark.asyncio
    async def test_weather_tool_execute_success(self, tool):
        """Test successful weather tool execution."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'Moscow: 20C', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"city": "Moscow"})
            
            assert "temp" in result.lower()
            mock_subprocess.assert_called_once()

    @pytest.mark.asyncio
    async def test_weather_tool_execute_failure(self, tool):
        """Test weather tool execution failure."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'', b'Error')
            mock_process.returncode = 1
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"city": "Invalid"})
            
            assert "error" in result.lower()

    @pytest.mark.asyncio
    async def test_weather_tool_execute_timeout(self, tool):
        """Test weather tool execution timeout."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.side_effect = TimeoutError("Timeout")
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"city": "Moscow"})
            
            assert "timeout" in result.lower()


class TestCalculatorTool:
    """Test calculator tool functionality."""

    @pytest.fixture
    def tool(self):
        """Create calculator tool instance."""
        return CalculatorTool()

    @pytest.mark.asyncio
    async def test_calculator_tool_execute_success(self, tool):
        """Test successful calculator tool execution."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'4', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"expression": "2+2"})
            
            assert "4" in result
            mock_subprocess.assert_called_once()

    @pytest.mark.asyncio
    async def test_calculator_tool_division_by_zero(self, tool):
        """Test calculator tool with division by zero."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'Error: division by zero', b'')
            mock_process.returncode = 1
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"expression": "1/0"})
            
            assert "error" in result.lower()

    @pytest.mark.asyncio
    async def test_calculator_tool_invalid_expression(self, tool):
        """Test calculator tool with invalid expression."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'', b'Invalid syntax')
            mock_process.returncode = 1
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"expression": "invalid"})
            
            assert "error" in result.lower()


class TestFilesTool:
    """Test files tool functionality."""

    @pytest.fixture
    def tool(self):
        """Create files tool instance."""
        return FilesTool()

    @pytest.mark.asyncio
    async def test_files_tool_execute_ls(self, tool):
        """Test files tool ls command."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'test.txt\nother.txt', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"command": "ls", "path": "."})
            
            assert "test.txt" in result
            mock_subprocess.assert_called_once()

    @pytest.mark.asyncio
    async def test_files_tool_execute_mkdir(self, tool):
        """Test files tool mkdir command."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"command": "mkdir", "path": "new_dir"})
            
            assert "success" in result.lower()

    @pytest.mark.asyncio
    async def test_files_tool_execute_cat(self, tool):
        """Test files tool cat command."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'file content', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"command": "cat", "path": "test.txt"})
            
            assert "file content" in result

    @pytest.mark.asyncio
    async def test_files_tool_execute_cd(self, tool):
        """Test files tool cd command."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"command": "cd", "path": "/home"})
            
            assert "success" in result.lower()

    @pytest.mark.asyncio
    async def test_files_tool_execute_prohibited_sudo(self, tool):
        """Test files tool with prohibited sudo command."""
        result = await tool.execute({"command": "sudo", "args": "ls"})
        
        assert "prohibited" in result.lower()

    @pytest.mark.asyncio
    async def test_files_tool_execute_prohibited_rm(self, tool):
        """Test files tool with prohibited rm command."""
        result = await tool.execute({"command": "rm", "path": "test.txt"})
        
        assert "prohibited" in result.lower()

    @pytest.mark.asyncio
    async def test_files_tool_execute_invalid_command(self, tool):
        """Test files tool with invalid command."""
        result = await tool.execute({"command": "invalid", "path": "."})
        
        assert "error" in result.lower()


class TestSearchTool:
    """Test search tool functionality."""

    @pytest.fixture
    def tool(self):
        """Create search tool instance."""
        return SearchTool()

    @pytest.mark.asyncio
    async def test_search_tool_execute_success(self, tool):
        """Test successful search tool execution."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'Search results', b'')
            mock_process.returncode = 0
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"query": "test"})
            
            assert "results" in result.lower()
            mock_subprocess.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_tool_execute_empty_query(self, tool):
        """Test search tool with empty query."""
        result = await tool.execute({"query": ""})
        
        assert "error" in result.lower()

    @pytest.mark.asyncio
    async def test_search_tool_execute_failure(self, tool):
        """Test search tool execution failure."""
        with patch('asyncio.create_subprocess_exec') as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.communicate.return_value = (b'', b'Error')
            mock_process.returncode = 1
            mock_subprocess.return_value = mock_process
            
            result = await tool.execute({"query": "test"})
            
            assert "error" in result.lower()
