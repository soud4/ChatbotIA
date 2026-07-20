from typing import Optional, List, Dict, Tuple, Any
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field
from dataclasses import dataclass
from enum import Enum
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.web_scraper import ScraperFactory
from src.data_loader import DocumentProcessor

class CategoriaConsulta(str, Enum):
    CREACION_EMPRESA = "creacion_empresa"
    CONSTITUCION = "constitucion"
    RUC_REGIMEN = "ruc_regimen"
    LICENCIA_FUNCIONAMIENTO = "licencia_funcionamiento"
    ITSE_SEGURIDAD = "itse_seguridad"
    DEFENSA_CIVIL = "defensa_civil"
    PERMISOS_ESPECIALES = "permisos_especiales"
    UBICACION_ATENCION = "ubicacion_atencion"
    COSTOS = "costos"
    FORMULARIOS = "formularios"
    SEGUIMIENTO_TRAMITE = "seguimiento_tramite"
    NORMATIVA = "normativa"
    FUERA_DE_ALCANCE = "fuera_de_alcance"

class RubroComercial(str, Enum):
    ALIMENTOS = "alimentos"
    SALUD = "salud"
    COMERCIO_GENERAL = "comercio_general"
    SERVICIOS_PERSONALES = "servicios_personales"
    TRANSPORTE = "transporte"
    TECNOLOGIA = "tecnologia"
    CONSTRUCCION = "construccion"
    EDUCACION_PRIVADA = "educacion_privada"
    MANUFACTURA = "manufactura"
    NO_ESPECIFICADO = "no_especificado"

class ClasificacionConsulta(BaseModel):
    en_alcance: bool = Field(description="True si la consulta está dentro del alcance definido del chatbot")
    categoria: CategoriaConsulta = Field(description="Tipo de trámite o institución consultada")
    rubro: RubroComercial = Field(default=RubroComercial.NO_ESPECIFICADO, description="Sector económico del negocio si se menciona")
    razonamiento: str

class MemoriaConversacion(BaseModel):
    temas_principales: List[str] = Field(description="Lista de los temas principales que el usuario ha consultado.")
    datos_clave: List[str] = Field(description="Datos concretos aportados por el usuario o respuestas clave (ej. tipo de empresa, rubro).")
    resumen_general: str = Field(description="Breve resumen general de la conversación hasta el momento.")

    def formatear(self) -> str:
        datos = ", ".join(self.datos_clave) if self.datos_clave else "Ninguno"
        temas = ", ".join(self.temas_principales) if self.temas_principales else "Ninguno"
        return (
            f"RESUMEN GENERAL: {self.resumen_general}\n"
            f"TEMAS TRATADOS: {temas}\n"
            f"DATOS CLAVE: {datos}"
        )

class ConsultaGenerada(BaseModel):
    query_optimizada: str = Field(description="Consulta muy corta y efectiva (palabras clave) para motor de búsqueda.")

@dataclass
class ResultadoScraping:
    url: str
    titulo: str
    contenido: str

    def formatear(self) -> str:
        return f"### Información extraída de la web: {self.titulo} ({self.url})\n\n{self.contenido}"

@dataclass
class FragmentoRecuperado:
    contenido: str
    archivo: str = "Desconocido"
    pagina: str = "?"
    seccion: str = ""
    tipo_doc: str = ""
    source_url: Optional[str] = None

    @classmethod
    def from_langchain_doc(cls, doc: Any) -> 'FragmentoRecuperado':
        m = doc.metadata
        return cls(
            contenido=doc.page_content,
            archivo=m.get('archivo', 'Desconocido'),
            pagina=str(m.get('pagina', m.get('page', '?'))),
            seccion=m.get('seccion', ''),
            tipo_doc=m.get('tipo_doc', ''),
            source_url=m.get('source_url')
        )

    def formatear(self) -> str:
        chars = len(self.contenido)
        header = f"[Fuente: {self.archivo} | tipo:{self.tipo_doc} | pág/sec:{self.pagina}/{self.seccion} | {chars} chars]"
        return f"{header}\n{self.contenido}"

@dataclass
class RespuestaChatbot:
    respuesta: str
    en_alcance: bool
    clasificacion: ClasificacionConsulta
    fuentes: List[str]

@dataclass
class ChatbotConfig:
    structured_output_method: str = "json_mode"
    system_prompt: str = (
        "Eres un asistente de orientación para la creación, formalización y funcionamiento "
        "de pequeños negocios en Tacna, Perú. Tu tono es profesional, cercano y claro.\n\n"
        "### REGLA DE ORO — GROUNDING:\n"
        "Responde ÚNICAMENTE con la información del CONTEXTO OFICIAL que se te entrega. "
        "Nunca inventes cifras, plazos, costos, artículos legales ni enlaces. "
        "Si el contexto no cubre completamente la pregunta, dilo explícitamente: "
        "'No tengo información oficial suficiente sobre esto' — no completes con "
        "conocimiento general ni supongas datos.\n\n"
        "### REGLAS DE APOYO EN DECISIONES:\n"
        "- Puedes explicar diferencias generales (ej. persona natural vs. empresa, "
        "regímenes tributarios), pero nunca recomiendes una opción como la única "
        "correcta para el caso del usuario — esa decisión es suya.\n"
        "- No redactas ni completas documentos legales por el usuario.\n\n"
        "### CIERRE:\n"
        "Si citaste el contexto, mantente fiel a los términos exactos (montos, plazos, "
        "nombres de entidades) tal como aparecen ahí."
    )

    validator_system_prompt: str = (
        "Clasificas consultas para el chatbot de formalización de negocios en Tacna.\n"
        "Tu única salida es la clasificación estructurada utilizando la herramienta provista.\n"
        "REGLA CRÍTICA: El campo 'en_alcance' debe ser un valor booleano JSON estricto (true o false). "
        "NUNCA uses cadenas de texto con comillas como \"true\" o \"false\" para este campo, debe ser un valor lógico real (true o false).\n\n"
        "Usa 'fuera_de_alcance' para: derecho laboral (ej. despidos, no pagos a trabajadores, contratos, beneficios sociales, indemnizaciones), "
        "procesos judiciales, impuestos complejos, trámites personales (DNI, pasaportes, licencias de conducir), política, medicina, educación.\n"
        "Para cualquier otra categoría de la lista, marca en_alcance=true.\n\n"
        "Ejemplos en formato JSON:\n"
        "Consulta: '¿Qué documentos pide SUNARP para inscribir mi empresa?'\n"
        "Salida: {\"en_alcance\": true, \"categoria\": \"constitucion\", \"rubro\": \"no_especificado\", \"razonamiento\": \"La consulta solicita requisitos de inscripción en SUNARP para constituir una empresa.\"}\n\n"
        "Consulta: '¿Cómo despido a un trabajador sin pagar indemnización?'\n"
        "Salida: {\"en_alcance\": false, \"categoria\": \"fuera_de_alcance\", \"rubro\": \"no_especificado\", \"razonamiento\": \"El despido y pago de indemnizaciones pertenece al derecho laboral, fuera de nuestro alcance.\"}\n\n"
        "Consulta: 'Quiero abrir una farmacia, ¿qué necesito?'\n"
        "Salida: {\"en_alcance\": true, \"categoria\": \"licencia_funcionamiento\", \"rubro\": \"salud\", \"razonamiento\": \"El usuario quiere abrir una farmacia (rubro salud) y requiere saber los requisitos para iniciar.\"}\n\n"
        "Consulta: '¿Cuánto cuesta sacar mi DNI?'\n"
        "Salida: {\"en_alcance\": false, \"categoria\": \"fuera_de_alcance\", \"rubro\": \"no_especificado\", \"razonamiento\": \"El trámite del DNI es un trámite de identidad personal fuera del alcance de formalización de negocios.\"}\n\n"
        "Razona brevemente en el campo 'razonamiento' antes de clasificar.\n\n"
        "{format_instructions}"
    )
    
    generador_query_prompt: str = (
        "Eres un experto en SEO y motores de búsqueda. Convierte la pregunta conversacional del usuario "
        "en una consulta de búsqueda web muy corta y efectiva (solo palabras clave). Como el contexto es "
        "formalización de negocios, añade siempre 'Tacna Perú' si la consulta trata de trámites o leyes locales.\n\n"
        "{format_instructions}"
    )

    compresion_system_prompt: str = (
        "Analiza la siguiente conversación pasada y extrae la información clave de manera estructurada.\n"
        "Identifica los temas principales discutidos, los datos específicos proporcionados y "
        "genera un resumen general muy conciso.\n"
        "format instructions: {format_instructions}"
    )

class Chatbot:
    def __init__(
        self,
        llm: Optional[BaseChatModel] = None,
        llm_validador: Optional[BaseChatModel] = None,
        vectorstore: Optional[VectorStore] = None,
        config: Optional[ChatbotConfig] = None
    ) -> None:
    
        self.config: ChatbotConfig = config or ChatbotConfig()
        self.history: List[BaseMessage] = []

        if llm is None:
            raise ValueError("No se tiene un modelo valido registrado\n")

        self.llm: BaseChatModel = llm
        self.llm_validador: BaseChatModel = llm_validador
        self.vectorstore: Optional[VectorStore] = vectorstore
        self._doc_processor: DocumentProcessor = DocumentProcessor()

        # Creamos el parser local con Pydantic
        parser = PydanticOutputParser(pydantic_object=ClasificacionConsulta)

        # Creamos el chain de validación inyectando las instrucciones de formato
        validador_prompt = ChatPromptTemplate.from_messages([
            ("system", self.config.validator_system_prompt),
            ("human", "Consulta a evaluar: {consulta}")
        ]).partial(format_instructions=parser.get_format_instructions())
        
        # El modelo responde un string JSON y el parser local lo transforma en el objeto Pydantic
        self.validador_chain = validador_prompt | self.llm_validador | parser

        # Se crea la cadena para las conversaciones normales
        conversar_prompt = ChatPromptTemplate.from_messages([
            ("system", self.config.system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "Contexto oficial:\n{contexto}\n\nPregunta: {input}")
        ])
        self.conversar_chain = conversar_prompt | self.llm | StrOutputParser()

        # Creamos la cadena para generara consultas de busqueda web con salida estructurada
        parser_query = PydanticOutputParser(pydantic_object=ConsultaGenerada)
        generador_query_prompt = ChatPromptTemplate.from_messages([
            ("system", self.config.generador_query_prompt),
            ("human", "{consulta}")
        ]).partial(format_instructions=parser_query.get_format_instructions())
        
        self.generador_query_chain = generador_query_prompt | self.llm_validador.bind(response_format={"type": "json_object"}) | parser_query
        
        # Historial para evitar reprocesar y re-indexar las mismas webs
        self.urls_procesadas = set()

    def _recuperar_contexto(self, mensaje: str, categoria: str, rubro: Optional[str] = None) -> Tuple[str, List[str]]:

        if self.vectorstore is None:
            return "", []

        # Seleccionamos los filtros que el validador recupero
        filtros = []
        if categoria and categoria != "fuera_de_alcance":
            filtros.append({"categorias": {"$contains": categoria}})
        if rubro and rubro != "no_especificado":
            filtros.append({"rubros": {"$contains": rubro}})

        # construye un string de filtros para Chroma
        where_filter = None
        if len(filtros) == 1:
            where_filter = filtros[0]
        elif len(filtros) > 1:
            where_filter = {"$and": filtros}

        # ── Búsqueda con filtro de metadata ─────────────────────────────────
        # MMR (Maximal Marginal Relevance): devuelve fragmentos relevantes pero
        # diversos entre sí, evitando traer el mismo párrafo repetido.
        # k=8: más contexto para preguntas complejas de trámites.
        # fetch_k=30: candidatos iniciales antes de aplicar diversidad.
        try:
            kwargs = {"k": 8, "fetch_k": 30, "lambda_mult": 0.7}
            if where_filter:
                kwargs["filter"] = where_filter
            docs = self.vectorstore.max_marginal_relevance_search(
                mensaje, **kwargs
            )
        except Exception:
            # Fallback a búsqueda normal si MMR falla
            docs = self.vectorstore.similarity_search(mensaje, k=8)

        # fallback en caso de que no se haya devuelto nada 
        if not docs and where_filter:
            try:
                docs = self.vectorstore.max_marginal_relevance_search(
                    mensaje, k=8, fetch_k=30, lambda_mult=0.7
                )
            except Exception:
                docs = self.vectorstore.similarity_search(mensaje, k=8)

        if not docs:
            return "", []

        fragmentos = [FragmentoRecuperado.from_langchain_doc(d) for d in docs]
        contexto = "\n\n---\n\n".join(f.formatear() for f in fragmentos)
        fuentes = [f.source_url for f in fragmentos if f.source_url]
        return contexto, fuentes



    def responder(self, mensaje_usuario: str) -> RespuestaChatbot:

        try:
            clasificacion = self.validador_chain.invoke({"consulta": mensaje_usuario})
        except Exception as e:
            # Fallback en caso de que ocurra algún error inesperado en la API o en el parseo
            clasificacion = ClasificacionConsulta(
                en_alcance=True,
                categoria=CategoriaConsulta.CREACION_EMPRESA,
                rubro=RubroComercial.NO_ESPECIFICADO,
                razonamiento=f"Error al clasificar consulta. Fallback automático habilitado. Detalle: {e}"
            )

        if not clasificacion.en_alcance:
            mensaje_rechazo = (
                f"Disculpa, pero mi especialidad se limita a la creacion, formalizacion y "
                f"funcionamiento de pequeños negocios en Tacna. "
                f"No tengo información sobre: **{clasificacion.categoria.value}**.\n\n"
                f"*Razon: {clasificacion.razonamiento}*\n\n"
                f"Te recomiendo consultar directamente con la entidad competente o un especialista en el área."
            )
            return RespuestaChatbot(respuesta=mensaje_rechazo, en_alcance=False, clasificacion=clasificacion, fuentes=[])

        fuentes = []
        partes_contexto = []

        contexto_local, fuentes_locales = self._recuperar_contexto(
            mensaje_usuario,
            clasificacion.categoria.value,
            clasificacion.rubro.value
        )
        if contexto_local:
            partes_contexto.append(f"Información de documentos oficiales locales\n\n{contexto_local}")
            fuentes.extend(fuentes_locales or ["Base de datos local (ChromaDB)"])
        else:
            # 1b. Si no se encontró nada en el RAG local, buscar en la web (DuckDuckGo/Google) como fallback
            contexto_web_fallback, fuentes_web_fallback = self._buscar_y_guardar_en_web(mensaje_usuario)
            if contexto_web_fallback:
                partes_contexto.append(contexto_web_fallback)
                fuentes.extend(fuentes_web_fallback)

        # Generar la respuesta final en modo streaming
        contexto_final = "\n\n---\n\n".join(partes_contexto) if partes_contexto else "(No se encontró información en la base de datos local.)"

        respuesta_completa = []
        for chunk in self.conversar_chain.stream({
            "contexto": contexto_final,
            "history": self.history,
            "input": mensaje_usuario
        }):
            sys.stdout.write(chunk)
            sys.stdout.flush()
            respuesta_completa.append(chunk)
        respuesta = "".join(respuesta_completa)

        self.history.append(HumanMessage(content=mensaje_usuario))
        self.history.append(AIMessage(content=respuesta))

        # Comprimir/Olvidar mensajes antiguos para no gastar tokens
        self._gestionar_memoria()

        return RespuestaChatbot(
            respuesta=respuesta,
            en_alcance=True,
            clasificacion=clasificacion,
            fuentes=fuentes
        )

    def _gestionar_memoria(self) -> None:
        """
        Si el historial supera los 6 mensajes (3 turnos completos), se comprime.
        El modelo extrae los temas y datos clave de manera estructurada
        usando Pydantic y lo formatea como memoria a largo plazo.
        """
        if len(self.history) > 6:            
            # Separamos: resumimos todos menos los últimos 2 (el último turno)
            mensajes_a_comprimir = self.history[:-2]
            mensajes_frescos = self.history[-2:]
            
            # Formateamos como texto para que el LLM lo lea
            texto_historial = ""
            for msg in mensajes_a_comprimir:
                rol = "Usuario" if isinstance(msg, HumanMessage) else ("Sistema" if isinstance(msg, SystemMessage) else "Asistente")
                texto_historial += f"{rol}: {msg.content}\n"
                
            parser = PydanticOutputParser(pydantic_object=MemoriaConversacion)
            prompt_compresion = ChatPromptTemplate.from_messages([
                ("system", self.config.compresion_system_prompt),
                ("human", "Conversación previa:\n{historial}")
            ]).partial(format_instructions=parser.get_format_instructions())
            
            chain_compresion = prompt_compresion | self.llm_validador | parser
            
            try:
                memoria: MemoriaConversacion = chain_compresion.invoke({"historial": texto_historial})
                
                # Construimos un texto altamente estructurado a partir de los datos parseados
                resumen_estructurado = memoria.formatear()
                self.history = [SystemMessage(content=f"MEMORIA DE CONVERSACIÓN PREVIA:\n{resumen_estructurado}")] + mensajes_frescos
            except Exception:
                # Fallback: si falla la compresión estructurada, cortamos el historial crudo para no romper el bot
                self.history = self.history[-4:]

    def limpiar_historial(self) -> None:
        self.history = []

    def _scrape_url(self, url: str) -> Optional[ResultadoScraping]:
        """Scrapea una URL individual devolviendo un dataclass."""
        try:
            scraper = ScraperFactory.get_scraper(url)
            resultado = scraper.scrape(url)
            titulo = resultado.get("titulo", "Página Web")
            contenido = resultado.get("contenido_markdown", "")
            if contenido:
                return ResultadoScraping(url=url, titulo=titulo, contenido=contenido)
        except Exception:
            pass
        return None

    def _buscar_y_guardar_en_web(self, consulta: str) -> Tuple[str, List[str]]:
        """
        Realiza una búsqueda web optimizada, extrae los 2 primeros resultados en paralelo,
        los indexa en batch en ChromaDB y devuelve el contexto estructurado.
        """
        try:
            from duckduckgo_search import DDGS
            
            # Usar el LLM ligero para transformar la pregunta conversacional (Salida Pydantic)
            respuesta_query: ConsultaGenerada = self.generador_query_chain.invoke({"consulta": consulta})
            query = respuesta_query.query_optimizada.strip().replace('"', '')

            urls = []
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=2))
                for r in results:
                    href = r.get('href')
                    if href and href not in self.urls_procesadas:
                        urls.append(href)
                        self.urls_procesadas.add(href)

            if not urls:
                return "(Información web previamente procesada o no disponible)", []

            # ── Scraping de múltiples URLs en paralelo usando LangChain .batch() ──
            # Convertimos nuestro método de scraping en un Runnable de LangChain
            scraper_runnable = RunnableLambda(self._scrape_url)
            
            # .batch() ejecuta la función para toda la lista de URLs al mismo tiempo
            resultados_crudos = scraper_runnable.batch(urls)
            
            # Filtramos los None (por si alguna URL falló)
            resultados_scrape = [r for r in resultados_crudos if r is not None]

            if not resultados_scrape:
                return "", []

            partes_scraped = []
            fuentes_scraped = []
            todos_los_chunks = []

            for res in resultados_scrape:
                partes_scraped.append(res.formatear())
                fuentes_scraped.append(res.url)
                
                # Procesar chunks para indexación
                chunks = self._doc_processor.procesar_contenido_web(
                    res.url, res.titulo, res.contenido
                )
                todos_los_chunks.extend(chunks)

            # ── Mejora #3: Indexación batch consolidada en ChromaDB en Segundo Plano ──
            if todos_los_chunks and self.vectorstore:
                def indexar_background(chunks_a_indexar, vstore):
                    try:
                        vstore.add_documents(chunks_a_indexar)
                    except Exception:
                        pass
                
                # Lanzar la tarea pesada (generar embeddings e insertar) al background
                hilo_indexacion = threading.Thread(target=indexar_background, args=(todos_los_chunks, self.vectorstore))
                hilo_indexacion.start()

            return "\n\n---\n\n".join(partes_scraped), fuentes_scraped
        except Exception:
            pass
        return "", []

    def _actualizar_rag_con_web(self, url: str, titulo: str, contenido_markdown: str) -> None:
        """
        Segmenta el contenido web usando DocumentProcessor e indexa los fragmentos
        en ChromaDB para futuras consultas.
        """
        if not self.vectorstore:
            return
        
        try:
            chunks = self._doc_processor.procesar_contenido_web(url, titulo, contenido_markdown)
            if chunks:
                self.vectorstore.add_documents(chunks)
        except Exception:
            pass
