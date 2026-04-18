"""Search tool using lynx."""
import asyncio
import json
from typing import Dict, Any
from src.core.errors import ToolExecutionError


class SearchTool:
    """Tool for web search."""
    
    async def execute(self, args: Dict[str, Any]) -> str:
        """Execute search tool.
        
        Args:
            args: Tool arguments with 'query' key.
            
        Returns:
            Search results as JSON string.
            
        Raises:
            ToolExecutionError: If execution fails.
        """
        query = args.get("query", "")
        
        if not query:
            return json.dumps({"error": "Query is required"})
        
        try:
            url = f"https://google.com/search?q={query}"
            
            process = await asyncio.create_subprocess_exec(
                "lynx",
                "-dump",
                url,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                return json.dumps({"error": error_msg})
            
            results = stdout.decode()
            return json.dumps({"results": results})
            
        except asyncio.TimeoutError:
            return json.dumps({"error": "Timeout"})
            
        except Exception as e:
            raise ToolExecutionError(f"Search tool failed: {e}") from e
