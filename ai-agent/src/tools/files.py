"""File operations tool."""
import asyncio
import json
import os
from typing import Dict, Any
from src.core.errors import ToolExecutionError


class FilesTool:
    """Tool for file and folder operations."""
    
    PROHIBITED_COMMANDS = {"sudo", "rm"}
    
    async def execute(self, args: Dict[str, Any]) -> str:
        """Execute files tool.
        
        Args:
            args: Tool arguments with 'command' and 'path' keys.
            
        Returns:
            Operation result as JSON string.
            
        Raises:
            ToolExecutionError: If execution fails.
        """
        command = args.get("command", "")
        path = args.get("path", "")
        
        if command in self.PROHIBITED_COMMANDS:
            return json.dumps({"error": "Prohibited command"})
        
        if not command:
            return json.dumps({"error": "Command is required"})
        
        try:
            if command == "ls":
                return await self._execute_ls(path)
            elif command == "mkdir":
                return await self._execute_mkdir(path)
            elif command == "cat":
                return await self._execute_cat(path)
            elif command == "less":
                return await self._execute_less(path)
            elif command == "cd":
                return await self._execute_cd(path)
            else:
                return json.dumps({"error": f"Unknown command: {command}"})
                
        except Exception as e:
            raise ToolExecutionError(f"Files tool failed: {e}") from e
    
    async def _execute_ls(self, path: str) -> str:
        """Execute ls command."""
        process = await asyncio.create_subprocess_exec(
            "ls",
            "-la",
            path if path else ".",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            error_msg = stderr.decode() if stderr else "Unknown error"
            return json.dumps({"error": error_msg})
        
        files = stdout.decode().split("\n")
        return json.dumps({"files": files})
    
    async def _execute_mkdir(self, path: str) -> str:
        """Execute mkdir command."""
        if not path:
            return json.dumps({"error": "Path is required"})
        
        process = await asyncio.create_subprocess_exec(
            "mkdir",
            "-p",
            path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            error_msg = stderr.decode() if stderr else "Unknown error"
            return json.dumps({"error": error_msg})
        
        return json.dumps({"success": True, "path": path})
    
    async def _execute_cat(self, path: str) -> str:
        """Execute cat command."""
        if not path:
            return json.dumps({"error": "Path is required"})
        
        process = await asyncio.create_subprocess_exec(
            "cat",
            path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            error_msg = stderr.decode() if stderr else "Unknown error"
            return json.dumps({"error": error_msg})
        
        content = stdout.decode()
        return json.dumps({"content": content, "path": path})
    
    async def _execute_less(self, path: str) -> str:
        """Execute less command (uses cat for simplicity)."""
        return await self._execute_cat(path)
    
    async def _execute_cd(self, path: str) -> str:
        """Execute cd command."""
        if not path:
            return json.dumps({"error": "Path is required"})
        
        try:
            os.chdir(path)
            return json.dumps({"success": True, "path": path})
        except FileNotFoundError:
            return json.dumps({"error": f"Directory not found: {path}"})
        except Exception as e:
            return json.dumps({"error": str(e)})
