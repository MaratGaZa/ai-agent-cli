"""Message handler for processing user messages."""
import asyncio
import json
from typing import Optional
from src.services.llm_service import LLMService
from src.tools import Tools
from src.memory.session import Session
from src.core.errors import LLMUnavailableError, LLMTimeoutError
from src.core.logger import setup_logger


class MessageHandler:
    """Handle message processing with agent loop."""
    
    def __init__(
        self,
        llm_service: LLMService,
        max_steps: int = 10,
        queue_size: int = 2
    ) -> None:
        """Initialize message handler.
        
        Args:
            llm_service: LLM service instance.
            max_steps: Maximum agent steps.
            queue_size: Maximum queue size.
        """
        self.llm_service = llm_service
        self.max_steps = max_steps
        self.queue_size = queue_size
        self.tools = Tools()
        self.message_queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self.logger = setup_logger()
        self.current_session: Optional[Session] = None
    
    async def process_message(
        self,
        message: str,
        session: Optional[Session] = None
    ) -> Optional[str]:
        """Process user message through agent loop.
        
        Args:
            message: User message.
            session: Optional session for context.
            
        Returns:
            Agent response or None for commands.
        """
        if not message:
            return "Пустое сообщение"
        
        if message == "/выход":
            return None
        
        if message == "/нов":
            return "Создана новая сессия"
        
        if message == "/чаты":
            return "Выбор сессии"
        
        if message == "/модели":
            return "Выбор модели"
        
        if session:
            self.current_session = session
            session.add_message("user", message)
        
        try:
            return await self._agent_loop(message)
            
        except LLMUnavailableError:
            self.logger.error("LLM unavailable during processing")
            return "LLM недоступен"
            
        except LLMTimeoutError:
            self.logger.error("LLM timeout during processing")
            return "Тайм-аут запроса"
            
        except Exception as e:
            self.logger.error(f"Message processing failed: {e}", exc_info=True)
            return "Внутренняя ошибка"
    
    async def _agent_loop(self, initial_message: str) -> str:
        """Execute agent thought-action-observation loop.
        
        Args:
            initial_message: Initial user message.
            
        Returns:
            Final answer.
        """
        current_message = initial_message
        step_count = 0
        action_history: list = []
        
        system_prompt = """You are an AI assistant that uses tools to help users. 
CRITICAL: You must ALWAYS respond in valid JSON format. Never respond with plain text.
DO NOT use markdown code blocks (```json ... ```). Respond with raw JSON only.

Response formats - choose ONLY ONE:

1. For using a tool (REQUIRED fields: thought, action, args):
{"thought": "your reasoning", "action": "tool_name", "args": {"param": "value"}}

Available tools:
- weather: {"city": "city_name"} - city is optional, defaults to current location
- calculator: {"expression": "math_expression"}
- files: {"command": "ls|mkdir|cat|cd", "args": "arguments"}
- search: {"query": "search_query"}

2. For final answer:
{"final_answer": "your response"}

IMPORTANT RULES:
- Return ONLY ONE JSON object per response
- NEVER return both action and final_answer in the same response
- After receiving tool results, you must still respond in JSON format
- If the tool result answers the user's question, use final_answer format
- If you need to use another tool, use the tool format
- If no tool is suitable, use final_answer format to answer directly

NEVER respond with plain text. ALWAYS respond with valid JSON only. NO markdown code blocks."""
        
        while step_count < self.max_steps:
            step_count += 1
            
            response = await self.llm_service.generate_response(
                current_message,
                system_prompt=system_prompt
            )
            
            response_type = self.llm_service.determine_response_type(response)
            
            if response_type == "invalid":
                self.logger.warning(f"Invalid response format from LLM: {response}")
                return response
            
            if response_type == "final_answer":
                final_answer = self.llm_service.parse_final_answer(response)
                
                if self.current_session:
                    self.current_session.add_message("assistant", final_answer or "")
                
                return final_answer or "Пустой ответ"
            
            if response_type == "action":
                action_data = self.llm_service.parse_action(response)
                
                if not action_data:
                    return "Неверный формат ответа"
                
                action = action_data.get("action", "")
                args = action_data.get("args", {})
                
                action_key = f"{action}_{str(args)}"
                
                if action_key in action_history:
                    self.logger.warning(f"Loop detected: {action}")
                    return "Обнаружен цикл"
                
                action_history.append(action_key)
                
                tool = self.tools.get_tool(action)
                
                if not tool:
                    self.logger.warning(f"Unknown tool: {action}, asking LLM to answer directly")
                    # Ask LLM to answer without tools
                    direct_prompt = f"""The user asked: {initial_message}
                    
I don't have a suitable tool for this. Please answer the question directly without using any tools.
Respond in JSON format: {{"final_answer": "your response"}}"""
                    
                    direct_response = await self.llm_service.generate_response(
                        direct_prompt,
                        system_prompt=system_prompt
                    )
                    
                    direct_answer = self.llm_service.parse_final_answer(direct_response)
                    
                    if direct_answer:
                        if self.current_session:
                            self.current_session.add_message("assistant", direct_answer)
                        return direct_answer
                    
                    return response
                
                try:
                    tool_result = await tool.execute(args)
                    current_message = f"Tool result: {tool_result}"
                    
                except Exception as e:
                    self.logger.error(f"Tool execution failed: {e}", exc_info=True)
                    current_message = f"Ошибка инструмента: {str(e)}"
                    
            else:
                return "Неверный формат ответа"
        
        return "Достигнут максимум шагов"
    
    async def add_to_queue(self, message: str) -> bool:
        """Add message to processing queue.
        
        Args:
            message: Message to queue.
            
        Returns:
            True if added, False if queue full.
        """
        try:
            self.message_queue.put_nowait(message)
            return True
        except asyncio.QueueFull:
            return False
    
    def get_queue_size(self) -> int:
        """Get current queue size.
        
        Returns:
            Number of messages in queue.
        """
        return self.message_queue.qsize()
