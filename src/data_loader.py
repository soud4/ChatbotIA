"""
src/data_loader.py
==================
Sistema de carga de documentos orientado a objetos con polimorfismo.

Jerarquia de clases:
    BaseDocumentLoader  (abstracta)
    |-- PDFDocumentLoader
    |-- TextDocumentLoader
    |-- JSONDocumentLoader       <- cada objeto JSON = un documento con metadatos de URL
    `-- MarkdownDocumentLoader
        `-- SectionMarkdownDocumentLoader   <- divide por separador literal

Cada documento puede tener su propia configuracion en:
    data/raw/document_configs.json

DocumentLoaderFactory decide que loader instanciar en funcion del
nombre del archivo y su configuracion.
"""

import os
import json
import re
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Clase base abstracta
# ═══════════════════════════════════════════════════════════════════════════════

class BaseDocumentLoader(ABC):
    """
    Contrato común para todos los loaders.
    Cada subclase implementa `load_and_split` de forma polimórfica.
    """

    EXTENSIONES_ACEPTADAS: tuple[str, ...] = ()

    def __init__(self, config: dict):
        """
        Args:
            config: Diccionario con parámetros específicos del documento.
                    Se lee de document_configs.json.
        """
        self.config = config

    @abstractmethod
    def load_and_split(self, filepath: str) -> list[Document]:
        """Carga el archivo y devuelve una lista de chunks (Documents)."""
        ...

    def _inyectar_metadata(self, chunks: list[Document], nombre_archivo: str) -> list[Document]:
        """Añade metadatos de origen comunes a todos los chunks, incluyendo etiquetas de categoría/rubro."""
        extension = os.path.splitext(nombre_archivo.lower())[1].lstrip(".")
        # Leer etiquetas del config del documento
        categorias = self.config.get("categorias", [])
        rubros = self.config.get("rubros", [])

        for chunk in chunks:
            chunk.metadata.setdefault("archivo",  nombre_archivo)
            chunk.metadata.setdefault("tipo_doc", extension)
            # ChromaDB no soporta arrays en metadata, guardamos como CSV
            if categorias:
                chunk.metadata["categorias"] = ",".join(categorias)
            if rubros:
                chunk.metadata["rubros"] = ",".join(rubros)
        return chunks


# ═══════════════════════════════════════════════════════════════════════════════
# Loader para PDFs
# ═══════════════════════════════════════════════════════════════════════════════

class PDFDocumentLoader(BaseDocumentLoader):
    """
    Loader para archivos PDF.
    Usa PyPDFLoader para extraer texto página a página y luego aplica
    un RecursiveCharacterTextSplitter.
    """

    EXTENSIONES_ACEPTADAS = (".pdf",)

    def __init__(self, config: dict):
        super().__init__(config)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.get("chunk_size", 2500),
            chunk_overlap=config.get("chunk_overlap", 500),
            separators=config.get("separadores", ["\n\n", "\n", ". ", " "]),
            add_start_index=True,
        )

    def load_and_split(self, filepath: str) -> list[Document]:
        nombre = os.path.basename(filepath)
        print(f"   📄 [PDF] Cargando: {nombre}")
        loader = PyPDFLoader(filepath)
        paginas = loader.load()

        chunks = self._splitter.split_documents(paginas)

        # Para PDFs, LangChain ya guarda 'page'; lo copiamos a 'pagina'
        for chunk in chunks:
            chunk.metadata["pagina"] = chunk.metadata.get("page", "?")

        return self._inyectar_metadata(chunks, nombre)


# ═══════════════════════════════════════════════════════════════════════════════
# Loader para texto plano
# ═══════════════════════════════════════════════════════════════════════════════

class TextDocumentLoader(BaseDocumentLoader):
    """
    Loader para archivos .txt.
    Usa un RecursiveCharacterTextSplitter estándar.
    """

    EXTENSIONES_ACEPTADAS = (".txt",)

    def __init__(self, config: dict):
        super().__init__(config)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.get("chunk_size", 2500),
            chunk_overlap=config.get("chunk_overlap", 500),
            separators=config.get("separadores", ["\n\n", "\n", ". ", " "]),
            add_start_index=True,
        )

    def load_and_split(self, filepath: str) -> list[Document]:
        nombre = os.path.basename(filepath)
        print(f"   📃 [Texto] Cargando: {nombre}")
        loader = TextLoader(filepath, encoding="utf-8")
        docs = loader.load()
        chunks = self._splitter.split_documents(docs)
        return self._inyectar_metadata(chunks, nombre)


# ═══════════════════════════════════════════════════════════════════════════════
# Loader genérico para Markdown (divide por headers)
# ═══════════════════════════════════════════════════════════════════════════════

class MarkdownDocumentLoader(BaseDocumentLoader):
    """
    Loader para archivos Markdown genéricos.
    Divide primero por encabezados (# ## ### etc.) y luego aplica un
    splitter de fallback si algún bloque sigue siendo demasiado grande.
    """

    EXTENSIONES_ACEPTADAS = (".md",)

    MARKDOWN_HEADERS = [
        ("#",      "h1"),
        ("##",     "h2"),
        ("###",    "h3"),
        ("####",   "h4"),
        ("#####",  "h5"),
        ("######", "h6"),
    ]

    def __init__(self, config: dict):
        super().__init__(config)
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.MARKDOWN_HEADERS,
            strip_headers=False,
        )
        self._fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.get("chunk_size_fallback", 2000),
            chunk_overlap=config.get("chunk_overlap_fallback", 200),
            separators=["\n\n", "\n", ". ", " "],
            add_start_index=True,
        )

    def load_and_split(self, filepath: str) -> list[Document]:
        nombre = os.path.basename(filepath)
        print(f"[Markdown/Headers] Cargando: {nombre}")
        with open(filepath, "r", encoding="utf-8") as f:
            contenido = f.read()

        chunks_headers = self._header_splitter.split_text(contenido)
        chunks_finales = self._fallback_splitter.split_documents(chunks_headers)
        return self._inyectar_metadata(chunks_finales, nombre)


# ═══════════════════════════════════════════════════════════════════════════════
# Loader especializado para Markdown con separador de sección literal
# ═══════════════════════════════════════════════════════════════════════════════

class SectionMarkdownDocumentLoader(MarkdownDocumentLoader):
    """
    Loader para Markdowns donde cada sección de interés comienza con
    un separador textual fijo (por ejemplo, el TUPA).

    En lugar de dividir por headers genéricos, divide el documento
    completo usando el `separador_seccion` como delimitador de bloques,
    y luego aplica el splitter de fallback si alguno es muy largo.

    Este comportamiento hereda de MarkdownDocumentLoader y sobreescribe
    solo `load_and_split` (polimorfismo).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self._separador = config.get(
            "separador_seccion",
            "###### **Texto Único de Procedimientos Administrativos"
        )
        # Usamos el separador como ancla: buscamos líneas que empiecen con él
        self._patron = re.compile(
            r'(?m)(?=^' + re.escape(self._separador) + r')',
        )

    def load_and_split(self, filepath: str) -> list[Document]:
        nombre = os.path.basename(filepath)
        print(f"   📝 [Markdown/Sección] Cargando: {nombre}")
        print(f"       Separador: '{self._separador[:60]}...'")

        with open(filepath, "r", encoding="utf-8") as f:
            contenido = f.read()

        # Divide por el separador literal para obtener un bloque por procedimiento
        bloques = self._patron.split(contenido)

        documentos_base = []
        for i, bloque in enumerate(bloques):
            bloque = bloque.strip()
            if not bloque:
                continue
            documentos_base.append(Document(
                page_content=bloque,
                metadata={"seccion": i, "archivo": nombre}
            ))

        # Si algún bloque es muy largo, lo subdividimos con el fallback
        chunks_finales = self._fallback_splitter.split_documents(documentos_base)
        return self._inyectar_metadata(chunks_finales, nombre)

# ===============================================================================
# Loader para archivos JSON (array de objetos con url, titulo, contenido)
# ===============================================================================

class JSONDocumentLoader(BaseDocumentLoader):
    """
    Loader para archivos JSON donde cada elemento del array es una pagina web
    scrapeada, con la estructura:
        { "url": "...", "titulo": "...", "contenido": "<markdown>" }

    Estrategia de splitting:
    - Cada objeto JSON es tratado como un documento independiente (una URL = un doc).
    - El campo `contenido` esta en Markdown, por lo que se divide primero por
      headers (## y ###) para mantener las secciones tematicas de la pagina.
    - Si alguna seccion sigue siendo demasiado grande, el fallback por caracteres
      la subdivide.
    - Los metadatos url, titulo y fuente se guardan en cada chunk.

    Por que NO usar un solo RecursiveCharacterSplitter aqui:
    - El contenido es Markdown estructurado con headers tematicos claros.
    - Dividir por headers garantiza que cada chunk es sobre un solo tema
      (ej: "Requisitos para presentacion" no se mezcla con "Plazos").
    - El embedding del chunk sera mas preciso porque el texto es mas cohesivo.
    """

    EXTENSIONES_ACEPTADAS = (".json",)

    MARKDOWN_HEADERS = [
        ("#",      "h1"),
        ("##",     "h2"),
        ("###",    "h3"),
        ("####",   "h4"),
        ("#####",  "h5"),
        ("######", "h6"),
    ]

    def __init__(self, config: dict):
        super().__init__(config)
        self._campo_contenido = config.get("campo_contenido", "contenido")
        self._campo_url       = config.get("campo_url",       "url")
        self._campo_titulo    = config.get("campo_titulo",    "titulo")

        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.MARKDOWN_HEADERS,
            strip_headers=False,
        )
        self._fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.get("chunk_size_fallback", 2000),
            chunk_overlap=config.get("chunk_overlap_fallback", 200),
            add_start_index=True,
        )

    def load_and_split(self, filepath: str) -> list[Document]:
        nombre = os.path.basename(filepath)
        print(f"[JSON] Cargando: {nombre}")

        with open(filepath, "r", encoding="utf-8") as f:
            datos = json.load(f)

        if not isinstance(datos, list):
            raise ValueError(f"{nombre}: se esperaba un array JSON en la raiz.")

        todos_los_chunks = []

        for i, item in enumerate(datos):
            contenido = item.get(self._campo_contenido, "").strip()
            url       = item.get(self._campo_url,       "")
            titulo    = item.get(self._campo_titulo,    "")

            if not contenido:
                continue

            # Divide el Markdown del campo `contenido` por headers
            chunks_por_header = self._header_splitter.split_text(contenido)

            # Aplica fallback si algun bloque es demasiado grande
            chunks_finales = self._fallback_splitter.split_documents(chunks_por_header)

            # Inyectar metadatos de origen en cada chunk
            for chunk in chunks_finales:
                chunk.metadata["archivo"] = nombre
                chunk.metadata["tipo_doc"] = "json"
                chunk.metadata["url"]      = url
                chunk.metadata["titulo"]   = titulo
                chunk.metadata["item_idx"] = i  # posicion en el array JSON

            todos_los_chunks.extend(chunks_finales)

        print(f"   {len(datos)} paginas procesadas -> {len(todos_los_chunks)} chunks")
        return todos_los_chunks



class DocumentLoaderFactory:
    """
    Resuelve qué loader instanciar dado un nombre de archivo.

    Orden de resolución:
    1. Busca configuración exacta por nombre de archivo en document_configs.json.
    2. Si no existe, usa la configuración por defecto de la extensión (__default_ext__).
    3. Si no hay ninguna, usa parámetros hardcodeados seguros.

    Tipos de loader disponibles:
        "pdf"              → PDFDocumentLoader
        "texto"            → TextDocumentLoader
        "markdown_headers" → MarkdownDocumentLoader
        "markdown_seccion" → SectionMarkdownDocumentLoader
    """

    _TIPO_A_CLASE = {
        "pdf":               PDFDocumentLoader,
        "texto":             TextDocumentLoader,
        "json":              JSONDocumentLoader,
        "markdown_headers":  MarkdownDocumentLoader,
        "markdown_seccion":  SectionMarkdownDocumentLoader,
    }

    _EXTENSION_A_DEFAULT_TIPO = {
        ".pdf":  "pdf",
        ".txt":  "texto",
        ".json": "json",
        ".md":   "markdown_headers",
    }

    def __init__(self, ruta_configs: Optional[str] = None):
        """
        Args:
            ruta_configs: Ruta al document_configs.json.
                          Si es None, solo usa defaults hardcodeados.
        """
        self._configs: dict = {}
        if ruta_configs and os.path.exists(ruta_configs):
            with open(ruta_configs, "r", encoding="utf-8") as f:
                self._configs = json.load(f)
            print(f"⚙️  Configuraciones de documentos cargadas: {ruta_configs}")

    def get_loader(self, nombre_archivo: str) -> Optional[BaseDocumentLoader]:
        """
        Devuelve el loader adecuado para el archivo dado.
        Retorna None si la extensión no es soportada.
        """
        extension = os.path.splitext(nombre_archivo.lower())[1]
        if extension not in self._EXTENSION_A_DEFAULT_TIPO:
            return None

        # 1. Busca configuración exacta para el archivo
        if nombre_archivo in self._configs:
            config = self._configs[nombre_archivo]
        # 2. Busca configuración por defecto para la extensión
        elif f"__default_{extension.lstrip('.')}__" in self._configs:
            config = self._configs[f"__default_{extension.lstrip('.')}__"]
        # 3. Fallback hardcodeado
        else:
            tipo_default = self._EXTENSION_A_DEFAULT_TIPO[extension]
            config = {"tipo": tipo_default}

        tipo = config.get("tipo", self._EXTENSION_A_DEFAULT_TIPO[extension])
        clase_loader = self._TIPO_A_CLASE.get(tipo)

        if clase_loader is None:
            print(f"⚠️  Tipo de loader desconocido '{tipo}' para {nombre_archivo}. Usando default.")
            clase_loader = self._TIPO_A_CLASE[self._EXTENSION_A_DEFAULT_TIPO[extension]]

        return clase_loader(config)


# ═══════════════════════════════════════════════════════════════════════════════
# Clase orquestadora de procesamiento de documentos
# ═══════════════════════════════════════════════════════════════════════════════

class DocumentProcessor:
    """
    Orquestador reutilizable para procesar documentos de distintas fuentes.
    
    Uso desde app.py (carga inicial de archivos locales):
        processor = DocumentProcessor()
        chunks = processor.cargar_desde_carpeta("data/raw/")
    
    Uso desde chatbot.py (indexar contenido web dinámico):
        processor = DocumentProcessor()
        chunks = processor.procesar_contenido_web(url, titulo, contenido_markdown)
    """

    # Configuración por defecto para contenido web
    WEB_CHUNK_SIZE = 1000
    WEB_CHUNK_OVERLAP = 150
    WEB_SEPARATORS = ["\n\n", "\n", ". ", " "]

    MARKDOWN_HEADERS = [
        ("#",      "h1"),
        ("##",     "h2"),
        ("###",    "h3"),
        ("####",   "h4"),
    ]

    def __init__(self, ruta_configs: Optional[str] = None):
        """
        Args:
            ruta_configs: Ruta al document_configs.json para la carga de archivos locales.
                          Puede ser None si solo se usará para contenido web.
        """
        self._factory = DocumentLoaderFactory(ruta_configs=ruta_configs)
        
        # Splitter optimizado para contenido web (Markdown con headers)
        self._web_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.MARKDOWN_HEADERS,
            strip_headers=False,
        )
        self._web_fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.WEB_CHUNK_SIZE,
            chunk_overlap=self.WEB_CHUNK_OVERLAP,
            separators=self.WEB_SEPARATORS,
            add_start_index=True,
        )

    # ── Carga de archivos locales ──────────────────────────────────────────

    def cargar_desde_carpeta(self, carpeta: str) -> list[Document]:
        """
        Lee todos los documentos soportados de una carpeta local.
        Equivalente a la antigua función cargar_documentos().
        """
        extensiones_soportadas = {".pdf", ".md", ".txt", ".json"}
        archivos = [
            f for f in os.listdir(carpeta)
            if os.path.splitext(f.lower())[1] in extensiones_soportadas
            and f != "document_configs.json"
        ]

        if not archivos:
            print(f"⚠️  No se encontraron documentos en: {carpeta}")
            return []

        todos_los_chunks = []
        for nombre_archivo in sorted(archivos):
            ruta = os.path.join(carpeta, nombre_archivo)
            loader = self._factory.get_loader(nombre_archivo)

            if loader is None:
                print(f"⏭️  Saltando {nombre_archivo} (tipo no soportado)")
                continue

            try:
                chunks = loader.load_and_split(ruta)
                todos_los_chunks.extend(chunks)
                print(f"   ✓ {len(chunks)} chunks generados")
            except Exception as e:
                print(f"⚠️  Error cargando {nombre_archivo}: {e}")
                import traceback
                traceback.print_exc()

        print(f"\n📦 Total de chunks listos para indexar: {len(todos_los_chunks)}")
        return todos_los_chunks

    # ── Procesamiento de contenido web ─────────────────────────────────────

    def procesar_contenido_web(
        self,
        url: str,
        titulo: str,
        contenido_markdown: str,
    ) -> list[Document]:
        """
        Segmenta contenido Markdown obtenido de la web en chunks listos para indexar.
        
        Estrategia de splitting en 2 fases:
        1. Divide por headers Markdown (##, ###) para respetar secciones temáticas.
        2. Aplica un fallback por caracteres si alguna sección sigue siendo muy larga.
        
        Args:
            url:                 URL de origen del contenido.
            titulo:              Título de la página.
            contenido_markdown:  Texto en formato Markdown.
        
        Returns:
            Lista de Documents con metadatos de origen listos para ChromaDB.
        """
        if not contenido_markdown or not contenido_markdown.strip():
            return []

        # Fase 1: Dividir por headers Markdown
        chunks_por_header = self._web_header_splitter.split_text(contenido_markdown)

        # Fase 2: Subdividir secciones grandes con el fallback
        chunks_finales = self._web_fallback_splitter.split_documents(chunks_por_header)

        # Inyectar metadatos de origen web en cada chunk
        metadata_base = {
            "archivo": url,
            "seccion": titulo,
            "pagina": "web",
            "tipo_doc": "sitio_web_dinamico",
            "source_url": url,
        }
        for chunk in chunks_finales:
            for key, value in metadata_base.items():
                chunk.metadata.setdefault(key, value)

        return chunks_finales

    def procesar_texto_plano(
        self,
        texto: str,
        metadata: Optional[dict] = None,
    ) -> list[Document]:
        """
        Segmenta un texto plano arbitrario en chunks.
        Útil para indexar contenido que no tiene estructura Markdown.
        """
        if not texto or not texto.strip():
            return []

        doc = Document(page_content=texto, metadata=metadata or {})
        return self._web_fallback_splitter.split_documents([doc])


# ═══════════════════════════════════════════════════════════════════════════════
# Función de compatibilidad (mantiene la firma original para app.py)
# ═══════════════════════════════════════════════════════════════════════════════

def cargar_documentos(carpeta: str) -> list[Document]:
    """
    Wrapper de compatibilidad sobre DocumentProcessor.
    Equivale a la función original usada en app.py.
    """
    ruta_configs = os.path.join(carpeta, "document_configs.json")
    processor = DocumentProcessor(ruta_configs=ruta_configs)
    return processor.cargar_desde_carpeta(carpeta)

