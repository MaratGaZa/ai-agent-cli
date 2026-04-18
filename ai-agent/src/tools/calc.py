"""Calculator tool."""
import asyncio
import json
from typing import Dict, Any
from src.core.errors import ToolExecutionError


class CalculatorTool:
    """Tool for mathematical calculations."""
    
    async def execute(self, args: Dict[str, Any]) -> str:
        """Execute calculator tool.
        
        Args:
            args: Tool arguments with 'expression' key.
            
        Returns:
            Calculation result as JSON string.
            
        Raises:
            ToolExecutionError: If execution fails.
        """
        expression = args.get("expression", "")
        
        if not expression:
            return json.dumps({"error": "Expression is required"})
        
        try:
            process = await asyncio.create_subprocess_exec(
                "python3",
                "-c",
                f"print({expression})",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                return json.dumps({"error": error_msg})
            
            result = stdout.decode().strip()
            return json.dumps({"result": result})
            
        except asyncio.TimeoutError:
            return json.dumps({"error": "Timeout"})
            
        except Exception as e:
            raise ToolExecutionError(f"Calculator tool failed: {e}") from e
