import os
import sys
import logging

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import RAW_DATA_DIR, CHROMA_DB_DIR, GROQ_API_KEY
from src.data_loader import cargar_documentos
from src.vector_store import VectorStoreFactory
from src.chatbot import Chatbot
from langchain_groq import ChatGroq
from langchain_core.globals import set_debug

class ChatbotApp:
    """
    Clase principal que orquesta la configuración y ejecución 
    del Chatbot interactivo por terminal.
    """
    def __init__(self):
        self._setup_logging()
        self.llm = None
        self.llm_validador = None
        self.chatbot = None

    def _setup_logging(self):
        """Configura el logger de la aplicación."""
        self.logger = logging.getLogger("ChatbotApp")
        self.logger.setLevel(logging.INFO)
        
        # Evitar duplicar handlers si se inicializa de nuevo
        if not self.logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        if "--debug" in sys.argv:
            set_debug(True)
            self.logger.setLevel(logging.DEBUG)
            self.logger.debug("Modo depuración de LangChain habilitado.")

    def _setup_llms(self):
        """Inicializa los clientes de los modelos de lenguaje."""
        self.logger.info("Iniciando modelos LLM (Groq)...")
        
        if not GROQ_API_KEY:
            self.logger.error("La variable de entorno GROQ_API_KEY no esta configurada en .env")
            raise ValueError("GROQ_API_KEY ausente.")

        # LLM principal para generar respuestas complejas (streaming habilitado)
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=GROQ_API_KEY,
            temperature=0,
            streaming=True,
        )
        
        # LLM secundario muy rápido para tareas de clasificación de intención
        self.llm_validador = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=GROQ_API_KEY,
            temperature=0,
        )

    def _setup_vectorstore(self):
        """Inicializa ChromaDB y recupera/crea los embeddings locales."""
        self.logger.info("Inicializando VectorStore (ChromaDB + HuggingFace)...")
        store = VectorStoreFactory.create(backend="chroma", embedding="huggingface")

        self.logger.info("Verificando base de datos vectorial local...")
        cargada = store.load(CHROMA_DB_DIR)

        if not cargada:
            self.logger.warning("Base de datos no encontrada. Leyendo documentos de data/raw/...")
            os.makedirs(RAW_DATA_DIR, exist_ok=True)
            chunks = cargar_documentos(RAW_DATA_DIR)

            if chunks:
                store.create(chunks, CHROMA_DB_DIR)
                self.logger.info(f"Se indexaron {len(chunks)} fragmentos en ChromaDB.")
            else:
                self.logger.warning("No se encontraron documentos. El chatbot operará sin base de conocimientos local.")
        else:
            self.logger.info("Base de datos vectorial cargada correctamente.")

        return store.get_retriever()

    def initialize(self):
        """Orquesta la configuración inicial de todos los módulos."""
        try:
            self._setup_llms()
            vectorstore = self._setup_vectorstore()
            
            self.chatbot = Chatbot(
                llm=self.llm, 
                llm_validador=self.llm_validador, 
                vectorstore=vectorstore
            )
            self.logger.info("Inicialización del Chatbot completada exitosamente.")
        except Exception as e:
            self.logger.critical(f"Error fatal durante la inicialización: {e}", exc_info=True)
            raise

    def run(self):
        """Inicia el bucle de interacción por terminal."""
        if not self.chatbot:
            self.logger.error("Se intentó ejecutar run() antes de initialize().")
            return

        print("\n=====================================================")
        print(" BIENVENIDO AL CHATBOT EMPRENDEIA  ")
        print("=====================================================\n")
        
        self.logger.info("Sistema listo para interactuar.")
        print("Escribe tu consulta (o 'salir' para terminar).\n")

        while True:
            try:
                consulta = input("👤 Tú: ")
                
                if consulta.lower() in ["salir", "exit", "quit", "q"]:
                    self.logger.info("Cerrando sesión por petición del usuario.")
                    break

                if not consulta.strip():
                    continue
                
                self.logger.debug(f"Procesando consulta: '{consulta}'")
                
                print("\n🤖 Asistente: ", end="", flush=True)
                
                # El método responder() ahora usa StreamingStdOutCallbackHandler internamente,
                # por lo que el texto se imprimirá solo en la consola.
                resultado = self.chatbot.responder(consulta)
                
                # Si la consulta fue fuera de alcance, no pasó por la cadena de streaming,
                # así que la imprimimos manualmente aquí.
                if not resultado.en_alcance:
                    print(resultado.respuesta)
                
                print("\n")

            except KeyboardInterrupt:
                self.logger.info("Interrupción por teclado detectada. Cerrando la aplicación...")
                print("\nAdiós.")
                break
            except Exception as e:
                self.logger.error(f"Error procesando la consulta: {e}", exc_info=True)
                print(f"\n[ERROR] Ocurrió un error inesperado al procesar tu solicitud.\n")


if __name__ == "__main__":
    app = ChatbotApp()
    try:
        app.initialize()
        app.run()
    except Exception:
        # Los errores críticos ya se capturaron en el logger dentro de initialize()
        sys.exit(1)
