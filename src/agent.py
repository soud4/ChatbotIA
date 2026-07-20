"""
src/agent.py
============
Agente de búsqueda inteligente y RAG unificado orientado a objetos.
Utiliza LangGraph para ejecutar un agente ReAct con acceso a base vectorial y scraping web.
"""

from typing import List, Optional, Any
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from langgraph.prebuilt import create_react_agent

from src.web_scraper import ConsultarContenidoWebTool, ExtraerEnlacesPaginaTool


class RecuperarContextoLocalSchema(BaseModel):
    consulta: str = Field(
        description="Consulta de búsqueda en lenguaje natural para la base de datos local."
    )


class RecuperarContextoLocalTool(BaseTool):
    name: str = "recuperar_contexto_local"
    description: str = (
        "Busca información detallada en los documentos locales oficiales (TUPA de la "
        "Municipalidad de Tacna, guías de Sunat, etc.). "
        "Úsalo siempre como primera opción para responder sobre requisitos locales, "
        "costos de la municipalidad de Tacna o trámites de Sunat."
    )
    args_schema: type[BaseModel] = RecuperarContextoLocalSchema

    def __init__(self, vectorstore):
        super().__init__()
        # Almacenar de forma privada para que Pydantic no lo exponga en el esquema del LLM
        self._vectorstore = vectorstore

    def _run(self, consulta: str) -> str:
        if not self._vectorstore:
            return "Base de datos local no disponible."

        try:
            # Hacemos una búsqueda MMR para obtener documentos diversos y relevantes
            # Incrementado a k=6 y fetch_k=20 para traer más contexto al modelo
            docs = self._vectorstore.max_marginal_relevance_search(
                consulta, k=6, fetch_k=20, lambda_mult=0.7
            )
            if not docs:
                return "No se encontró información relevante en los documentos locales."

            partes = []
            for d in docs:
                archivo = d.metadata.get("archivo", "Desconocido")
                pagina  = d.metadata.get("pagina", d.metadata.get("page", "?"))
                seccion = d.metadata.get("seccion", "")
                partes.append(
                    f"[Fuente Local: {archivo} | pág/sec: {pagina}/{seccion}]\n{d.page_content}"
                )
            return "\n\n---\n\n".join(partes)
        except Exception as e:
            return f"Error en la búsqueda local: {e}"


class SmartAgent:
    """
    Agente inteligente que unifica la consulta local (RAG) con la capacidad de
    navegar y navegar enlaces en tiempo real de gob.pe mediante scraping.
    """

    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore

        # Instanciar las herramientas
        self.tools = [
            RecuperarContextoLocalTool(vectorstore=self.vectorstore),
            ConsultarContenidoWebTool(),
            ExtraerEnlacesPaginaTool(),
        ]

        self.system_prompt = (
            "Eres el Asistente Oficial de Formalización de Negocios en Tacna, Perú.\n"
            "Tu objetivo es ayudar a los micro y pequeños empresarios a formalizarse, "
            "obtener licencias, constituir empresas y cumplir sus obligaciones con SUNAT.\n\n"
            "### REGLAS DE EFICIENCIA Y AHORRO DE TOKENS:\n"
            "- Sé extremadamente selectivo al usar tus herramientas para no consumir tokens innecesarios.\n"
            "- Intenta resolver la pregunta del usuario con la menor cantidad de llamadas a herramientas posible.\n"
            "- Si la información ya está en el historial de conversación o en el resultado de una llamada anterior, "
            "NO vuelvas a llamar a ninguna herramienta.\n"
            "- Si el usuario hace una pregunta general, busca primero en tus documentos locales. "
            "No uses el scraping web a menos que sea explícitamente requerido por el usuario (ej. provee un enlace o pide entrar a un enlace) "
            "o que la base local no tenga la información.\n"
            "- No recorras ni consultes más de 2 páginas web por consulta a menos que sea estrictamente indispensable.\n\n"
            "### ESTRATEGIA DE BÚSQUEDA:\n"
            "- Si la consulta en los documentos locales contiene la respuesta, responde de inmediato. No hagas scraping adicional.\n"
            "- Si el usuario te proporciona un link o el trámite hace referencia a una página de gob.pe:\n"
            "  * Lee el contenido de la página.\n"
            "  * Si en la página leída hay enlaces clave a sub-páginas y necesitas saber sus requisitos para responder, "
            "puedes seguir esos enlaces (máximo 1 nivel de profundidad).\n"
            "- No inventes enlaces, plazos ni costos.\n\n"
            "### FORMATO DE RESPUESTA:\n"
            "- Sé claro, profesional y estructurado.\n"
            "- Al final de tu respuesta, coloca siempre una sección de '**Fuentes oficiales consultadas:**' listando las "
            "páginas web o archivos locales de donde obtuviste los datos."
        )

        self.agent = create_react_agent(
            self.llm,
            tools=self.tools,
            prompt=self.system_prompt,
        )

    def responder(self, consulta: str, historial_langchain: list) -> str:
        """
        Ejecuta el agente pasándole la consulta y el historial de conversación.
        """
        # Preparamos los mensajes de entrada para el agente
        mensajes = []
        for msg in historial_langchain:
            mensajes.append(msg)
        mensajes.append(HumanMessage(content=consulta))

        # Invocar al agente
        resultado = self.agent.invoke({"messages": mensajes})

        # Retornar el último mensaje del hilo (que es la respuesta final de la IA)
        return resultado["messages"][-1].content
