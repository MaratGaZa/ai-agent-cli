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
            Search results as string.
            
        Raises:
            ToolExecutionError: If execution fails.
        """
        query = args.get("query", "")
        
        if not query:
            return "Ошибка: Требуется поисковый запрос"
        
        try:
            url = f"https://duckduckgo.com/?q={query}"
            
            process = await asyncio.create_subprocess_exec(
                "lynx",
                "-dump",
                "-nolist",
                url,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                error_msg = stderr.decode(errors='replace') if stderr else "Unknown error"
                return f"Ошибка поиска: {error_msg}"
            
            results = stdout.decode(errors='replace').strip()
            return f"Результаты поиска:\n{results}"
            
        except asyncio.TimeoutError:
            return "Ошибка: Тайм-аут"
            
        except Exception as e:
            raise ToolExecutionError(f"Search tool failed: {e}") from e
