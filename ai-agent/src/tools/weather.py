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
            args: Tool arguments with 'city' key.
            
        Returns:
            Weather information as JSON string.
            
        Raises:
            ToolExecutionError: If execution fails.
        """
        city = args.get("city", "")
        
        if not city:
            return json.dumps({"error": "City is required"})
        
        try:
            process = await asyncio.create_subprocess_exec(
                "curl",
                f"wttr.in/{city}?format=j1",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                return json.dumps({"error": error_msg})
            
            result = stdout.decode()
            
            try:
                weather_data = json.loads(result)
                temp = weather_data.get("current_condition", [{}])[0].get("temp_C", "N/A")
                return json.dumps({"temp": temp, "city": city})
                
            except json.JSONDecodeError:
                return json.dumps({"temp": result.strip(), "city": city})
                
        except asyncio.TimeoutError:
            return json.dumps({"error": "Timeout"})
            
        except Exception as e:
            raise ToolExecutionError(f"Weather tool failed: {e}") from e
