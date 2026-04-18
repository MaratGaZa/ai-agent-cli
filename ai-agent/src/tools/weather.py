"""Weather tool using wttr.in."""
import asyncio
import json
from typing import Dict, Any
from src.core.errors import ToolExecutionError


class WeatherTool:
    """Tool for getting weather information."""
    
    async def execute(self, args: Dict[str, Any]) -> str:
        """Execute weather tool.
        
        Args:
            args: Tool arguments with optional 'city' key.
            
        Returns:
            Weather information as string.
            
        Raises:
            ToolExecutionError: If execution fails.
        """
        city = args.get("city", "")
        
        try:
            if city:
                process = await asyncio.create_subprocess_exec(
                    "curl",
                    "-H", "Accept-Language: ru",
                    f"wttr.in/{city}",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
            else:
                process = await asyncio.create_subprocess_exec(
                    "curl",
                    "-H", "Accept-Language: ru",
                    "wttr.in",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                return f"Ошибка получения погоды: {error_msg}"
            
            result = stdout.decode().strip()
            return f"Погода:\n{result}"
                
        except asyncio.TimeoutError:
            return "Ошибка: Тайм-аут"
            
        except Exception as e:
            raise ToolExecutionError(f"Weather tool failed: {e}") from e
