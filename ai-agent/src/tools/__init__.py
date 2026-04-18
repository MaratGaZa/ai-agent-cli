"""Tools package."""
from .weather import WeatherTool
from .calc import CalculatorTool
from .files import FilesTool
from .search import SearchTool


class Tools:
    """Container for all tools."""
    
    def __init__(self) -> None:
        """Initialize all tools."""
        self.weather = WeatherTool()
        self.calculator = CalculatorTool()
        self.files = FilesTool()
        self.search = SearchTool()
    
    def get_tool(self, tool_name: str):
        """Get tool by name.
        
        Args:
            tool_name: Name of the tool.
            
        Returns:
            Tool instance or None if not found.
        """
        tool_map = {
            "weather": self.weather,
            "calculator": self.calculator,
            "files": self.files,
            "search": self.search
        }
        
        return tool_map.get(tool_name)
    
    def list_tools(self) -> list[str]:
        """List all available tools.
        
        Returns:
            List of tool names.
        """
        return ["weather", "calculator", "files", "search"]
