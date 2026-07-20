"""
src/vector_store.py
===================
Sistema de almacenamiento vectorial orientado a objetos.

Jerarquia de clases:
    BaseEmbeddingModel  (abstracta)
    `-- HuggingFaceEmbeddingModel       <- embeddings locales via sentence-transformers

    BaseVectorStore     (abstracta)
    `-- ChromaVectorStore               <- backend Chroma persistente en disco

VectorStoreFactory decide que implementacion usar segun la configuracion.

Funciones de compatibilidad al final del modulo para no romper app.py existente:
    create_vector_store(chunks, persist_directory)
    load_vector_store(persist_directory)
"""

import os
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ===============================================================================
# Modelos de Embedding (abstraccion)
# ===============================================================================

class BaseEmbeddingModel(ABC):
    """
    Contrato para modelos de embedding.
    Permite intercambiar HuggingFace, OpenAI, etc. sin tocar el resto del codigo.
    """

    @abstractmethod
    def get(self):
        """Devuelve el objeto de embedding listo para usar en LangChain."""
        ...


class HuggingFaceEmbeddingModel(BaseEmbeddingModel):
    """
    Modelo de embeddings multilingue local usando sentence-transformers.
    No requiere API key externa.

    El modelo 'paraphrase-multilingual-MiniLM-L12-v2' es una buena opcion
    para documentos en espanol: es rapido, liviano y soporta semantica multilingue.
    """

    DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self._model_name = model_name
        self._instance: Optional[HuggingFaceEmbeddings] = None

    def get(self) -> HuggingFaceEmbeddings:
        # Carga lazy: solo instancia el modelo la primera vez que se llama.
        if self._instance is None:
            self._instance = HuggingFaceEmbeddings(model_name=self._model_name)
        return self._instance

    @property
    def model_name(self) -> str:
        return self._model_name


# ===============================================================================
# Almacenes Vectoriales (abstraccion)
# ===============================================================================

class BaseVectorStore(ABC):
    """
    Contrato para backends de almacenamiento vectorial.
    Encapsula las operaciones de crear, cargar y consultar la base de datos.
    """

    def __init__(self, embedding_model: BaseEmbeddingModel):
        self._embedding_model = embedding_model

    @abstractmethod
    def create(self, chunks: list[Document], persist_directory: str):
        """Crea la BD desde los chunks e indexa los vectores."""
        ...

    @abstractmethod
    def load(self, persist_directory: str) -> bool:
        """
        Carga la BD desde disco.
        Retorna True si se cargo correctamente, False si no existe.
        """
        ...

    @abstractmethod
    def get_retriever(self):
        """Devuelve el objeto vectorstore de LangChain para hacer consultas."""
        ...

    def exists(self, persist_directory: str) -> bool:
        """Verifica si ya existe una BD persistida en el directorio dado."""
        return (
            os.path.exists(persist_directory)
            and len(os.listdir(persist_directory)) > 0
        )


class ChromaVectorStore(BaseVectorStore):
    """
    Backend de almacenamiento vectorial usando ChromaDB persistente en disco.

    Flujo tipico:
    1. Si la BD no existe en disco -> llamar a create(chunks, directorio)
    2. Si ya existe              -> llamar a load(directorio)
    3. Para consultar            -> llamar a get_retriever()
    """

    def __init__(self, embedding_model: BaseEmbeddingModel):
        super().__init__(embedding_model)
        self._db: Optional[Chroma] = None

    def create(self, chunks: list[Document], persist_directory: str) -> "ChromaVectorStore":
        """
        Crea e indexa la BD desde cero con los chunks proporcionados.
        Retorna self para permitir encadenamiento: store.create(chunks, dir).get_retriever()
        """
        print(f"Indexando {len(chunks)} chunks en ChromaDB -> {persist_directory}")
        self._db = Chroma.from_documents(
            documents=chunks,
            embedding=self._embedding_model.get(),
            persist_directory=persist_directory,
        )
        print("ChromaDB creada y persistida.")
        return self

    def load(self, persist_directory: str) -> bool:
        """
        Carga la BD desde disco si existe.
        Retorna True si se cargo, False si no hay BD en el directorio.
        """
        if not self.exists(persist_directory):
            return False
        self._db = Chroma(
            persist_directory=persist_directory,
            embedding_function=self._embedding_model.get(),
        )
        print(f"ChromaDB cargada desde: {persist_directory}")
        return True

    def get_retriever(self) -> Optional[Chroma]:
        """
        Devuelve el objeto Chroma interno para hacer similarity_search / MMR.
        Retorna None si la BD aun no fue creada ni cargada.
        """
        return self._db

    @property
    def is_ready(self) -> bool:
        """True si la BD fue inicializada (creada o cargada)."""
        return self._db is not None


# ===============================================================================
# Factory
# ===============================================================================

class VectorStoreFactory:
    """
    Crea la combinacion correcta de EmbeddingModel + VectorStore.

    Actualmente soporta:
        backend="chroma"  + embedding="huggingface"  (default)

    Extender: agregar nuevas entradas a los diccionarios internos.
    """

    _EMBEDDING_MODELS = {
        "huggingface": HuggingFaceEmbeddingModel,
    }

    _BACKENDS = {
        "chroma": ChromaVectorStore,
    }

    @classmethod
    def create(
        cls,
        backend: str = "chroma",
        embedding: str = "huggingface",
        embedding_model_name: Optional[str] = None,
    ) -> BaseVectorStore:
        """
        Instancia y devuelve un BaseVectorStore listo para usar.

        Args:
            backend:              Nombre del backend ("chroma").
            embedding:            Nombre del modelo de embedding ("huggingface").
            embedding_model_name: Nombre especifico del modelo de embedding.
                                  Si es None, usa el default de la clase.
        """
        if embedding not in cls._EMBEDDING_MODELS:
            raise ValueError(f"Embedding desconocido: '{embedding}'. Opciones: {list(cls._EMBEDDING_MODELS)}")
        if backend not in cls._BACKENDS:
            raise ValueError(f"Backend desconocido: '{backend}'. Opciones: {list(cls._BACKENDS)}")

        embedding_cls = cls._EMBEDDING_MODELS[embedding]
        embedding_model = (
            embedding_cls(embedding_model_name)
            if embedding_model_name
            else embedding_cls()
        )

        backend_cls = cls._BACKENDS[backend]
        return backend_cls(embedding_model)


# ===============================================================================
# Funciones de compatibilidad (para no romper app.py)
# ===============================================================================

def _get_default_store() -> ChromaVectorStore:
    return VectorStoreFactory.create()


def create_vector_store(chunks: list[Document], persist_directory: str):
    """Compatibilidad con app.py: crea la BD y devuelve el retriever interno."""
    store = _get_default_store()
    store.create(chunks, persist_directory)
    return store.get_retriever()


def load_vector_store(persist_directory: str):
    """Compatibilidad con app.py: carga la BD y devuelve el retriever interno o None."""
    store = _get_default_store()
    if store.load(persist_directory):
        return store.get_retriever()
    return None
