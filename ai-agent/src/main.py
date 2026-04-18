"""Main entry point for AI Agent."""
import asyncio
import sys
from src.config import Config
from src.clients.ollama_client import OllamaClient
from src.services.llm_service import LLMService
from src.handlers.message_handler import MessageHandler
from src.memory.session import Session
from src.memory.db_sessions import DBSessions
from src.core.logger import setup_logger


class AIAgent:
    """Main AI Agent application."""
    
    def __init__(self) -> None:
        """Initialize AI Agent."""
        self.config = Config()
        self.logger = setup_logger()
        self.db = DBSessions()
        self.current_session: Session | None = None
        self.running = False
    
    async def initialize(self) -> None:
        """Initialize components."""
        client = OllamaClient(
            base_url=self.config.get_ollama_url(),
            model=self.config.get_model_name(),
            timeout=self.config.timeout
        )
        
        llm_service = LLMService(client)
        
        self.handler = MessageHandler(
            llm_service=llm_service,
            max_steps=self.config.max_steps,
            queue_size=self.config.queue_size
        )
        
        self.logger.info("AI Agent initialized")
    
    async def select_session(self) -> None:
        """Select session on startup."""
        sessions = await self.db.list_sessions()
        
        print("\n=== AI Агент - Выбор сессии ===")
        print("1. Новая сессия")
        
        if sessions:
            print("2. Последняя сессия")
            print("3. Выбрать из сохраненных сессий")
        else:
            print("2. Последняя сессия (нет доступных)")
            print("3. Выбрать из сохраненных сессий (нет доступных)")
        
        choice = input("\nВыберите опцию (1-3): ").strip()
        
        if choice == "1":
            session_id = f"session_{asyncio.get_event_loop().time()}"
            self.current_session = Session(session_id=session_id)
            self.logger.info(f"New session created: {session_id}")
            
        elif choice == "2" and sessions:
            last_session_id = await self.db.get_last_session()
            if last_session_id:
                self.current_session = await self.db.load_session(last_session_id)
                self.logger.info(f"Loaded last session: {last_session_id}")
            else:
                session_id = f"session_{asyncio.get_event_loop().time()}"
                self.current_session = Session(session_id=session_id)
                self.logger.info(f"Нет последней сессии, создана новая: {session_id}")
                
        elif choice == "3" and sessions:
            print("\nДоступные сессии:")
            for i, session_id in enumerate(sessions, 1):
                print(f"{i}. {session_id}")
            
            try:
                index = int(input("\nВыберите номер сессии: ").strip()) - 1
                if 0 <= index < len(sessions):
                    session_id = sessions[index]
                    self.current_session = await self.db.load_session(session_id)
                    self.logger.info(f"Loaded session: {session_id}")
                else:
                    session_id = f"session_{asyncio.get_event_loop().time()}"
                    self.current_session = Session(session_id=session_id)
                    self.logger.info("Неверный выбор, создана новая сессия")
            except ValueError:
                session_id = f"session_{asyncio.get_event_loop().time()}"
                self.current_session = Session(session_id=session_id)
                self.logger.info("Неверный ввод, создана новая сессия")
                
        else:
            session_id = f"session_{asyncio.get_event_loop().time()}"
            self.current_session = Session(session_id=session_id)
            self.logger.info("Создана новая сессия по умолчанию")
    
    async def run(self) -> None:
        """Run main agent loop."""
        await self.initialize()
        await self.select_session()
        
        self.running = True
        self.logger.info("AI Agent started")
        
        print("\n=== AI Агент ===")
        print("""
Команды:
`/выход` - Выйти из агента
`/нов` - Создать новую сессию
`/чаты` - Выбрать сохраненную сессию
`/модели` - Изменить модель
""")
        print("Введите сообщение или команду (Ctrl+C для выхода)\n")
        
        try:
            while self.running:
                try:
                    message = input("Вы: ").strip()
                    
                    if not message:
                        continue
                    
                    if message == "/выход":
                        await self.handle_exit()
                        return
                    
                    if message == "/нов":
                        await self.handle_new()
                        continue
                    
                    if message == "/чаты":
                        await self.handle_ses()
                        continue
                    
                    if message == "/модели":
                        await self.handle_models()
                        continue
                    
                    response = await self.handler.process_message(
                        message,
                        self.current_session
                    )
                    
                    if response:
                        print(f"Агент: {response}")
                    
                    if self.current_session and self.current_session.is_token_limit_exceeded():
                        self.logger.warning("Token limit exceeded, compressing memory")
                        await self.current_session.compress_memory(
                            self.handler.llm_service.generate_response
                        )
                        
                except KeyboardInterrupt:
                    print("\n")
                    await self.handle_exit()
                    break
                    
        except Exception as e:
            self.logger.error(f"Agent error: {e}", exc_info=True)
            print(f"\nError: {e}")
    
    async def handle_exit(self) -> None:
        """Handle exit command."""
        self.running = False
        
        if self.current_session:
            save = input("Сохранить сессию? (д/н): ").strip().lower()
            
            if save == "y" or save == "д":
                await self.db.save_session(self.current_session)
                print("Сессия сохранена")
            else:
                print("Сессия не сохранена")
        
        print("До свидания!")
    
    async def handle_new(self) -> None:
        """Handle new session command."""
        if self.current_session:
            save = input("Сохранить текущую сессию? (д/н): ").strip().lower()
            
            if save == "y" or save == "д":
                await self.db.save_session(self.current_session)
                print("Сессия сохранена")
        
        session_id = f"session_{asyncio.get_event_loop().time()}"
        self.current_session = Session(session_id=session_id)
        print(f"Создана новая сессия: {session_id}")
    
    async def handle_ses(self) -> None:
        """Handle session selection command."""
        sessions = await self.db.list_sessions()
        
        if not sessions:
            print("Нет сохраненных сессий")
            return
        
        print("\nДоступные сессии:")
        for i, session_id in enumerate(sessions, 1):
            print(f"{i}. {session_id}")
        
        try:
            index = int(input("\nВыберите номер сессии (0 для отмены): ").strip())
            
            if index == 0:
                print("Выбор отменен")
                return
            
            if 1 <= index <= len(sessions):
                if self.current_session:
                    save = input("Сохранить текущую сессию? (д/н): ").strip().lower()
                    if save == "y" or save == "д":
                        await self.db.save_session(self.current_session)
                        print("Сессия сохранена")
                
                session_id = sessions[index - 1]
                self.current_session = await self.db.load_session(session_id)
                print(f"Загружена сессия: {session_id}")
            else:
                print("Неверный выбор")
                
        except ValueError:
            print("Неверный ввод")
    
    async def handle_models(self) -> None:
        """Handle model selection command."""
        print(f"\nТекущая модель: {self.config.get_model_name()}")
        print("Доступные модели (пример):")
        print("  - qwen3.5:4b")
        print("  - qwen3.5:9b")
        
        new_model = input("\nВведите имя новой модели (или нажмите Enter для отмены): ").strip()
        
        if new_model:
            self.config.set_model_name(new_model)
            print(f"Модель изменена на: {new_model}")
            
            await self.initialize()
        else:
            print("Изменение модели отменено")


async def main() -> None:
    """Main entry point."""
    agent = AIAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
