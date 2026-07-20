"""
src/web_scraper.py
==================
Sistema de scraping y parseo web orientado a objetos.

Jerarquía de clases:
    BaseWebScraper (abstracta)
    └── GobPeWebScraper           ← Parser especializado para paginas de gob.pe

Herramientas para LangChain:
    WebScrapeTool                 ← Tool para leer contenido de una URL y devolver Markdown
    LinkExtractorTool             ← Tool para listar links útiles de una página
"""

import os
from abc import ABC, abstractmethod
from typing import Optional, Dict, List
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md


class BaseWebScraper(ABC):
    """
    Clase base para scrapers web.
    Define el flujo de descarga de HTML y delega el parseo a las subclases.
    """

    def __init__(self, timeout: int = 10):
        self.timeout = timeout
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }

    def fetch_html(self, url: str) -> str:
        """Descarga el HTML crudo de una URL."""
        try:
            with httpx.Client(headers=self.headers, timeout=self.timeout, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
                # Forzar codificacion utf-8 para evitar problemas con caracteres especiales del espanol
                response.encoding = "utf-8"
                return response.text
        except Exception as e:
            raise RuntimeError(f"Error al descargar la URL {url}: {e}")

    @abstractmethod
    def parse(self, html: str, base_url: str) -> dict:
        """
        Parsea el HTML y devuelve un diccionario con:
        - titulo: str
        - contenido_markdown: str
        - links: list[dict] -> [{"texto": str, "url": str}]
        """
        pass

    def scrape(self, url: str) -> dict:
        """Ejecuta el flujo completo: descarga y parseo."""
        html = self.fetch_html(url)
        return self.parse(html, url)


class GobPeWebScraper(BaseWebScraper):
    """
    Scraper especializado para gob.pe.
    Limpia cabeceras, menús, pie de página y extrae el texto principal en Markdown
    junto con los enlaces relevantes.
    """

    # Etiquetas que eliminamos por completo porque son boilerplate
    TAGS_A_ELIMINAR = [
        "script", "style", "noscript", "iframe", "header", "footer", "nav",
        "aside", "svg"
    ]

    # Selectores CSS típicos de gob.pe para el contenido principal
    SELECTORES_CONTENIDO = [
        "main",
        "article",
        "#sheet-container",
        ".page",
        ".content",
    ]

    def parse(self, html: str, base_url: str) -> dict:
        soup = BeautifulSoup(html, "lxml")

        # 1. Eliminar ruido común
        for tag in self.TAGS_A_ELIMINAR:
            for element in soup.find_all(tag):
                element.decompose()

        # 2. Buscar contenedor principal de contenido
        contenedor_principal = None
        for selector in self.SELECTORES_CONTENIDO:
            contenedor_principal = soup.select_one(selector)
            if contenedor_principal:
                break

        if not contenedor_principal:
            contenedor_principal = soup.find("body") or soup

        # 2b. Limpieza más profunda de elementos ruidosos específicos dentro del contenedor principal
        selectores_ruido = [
            ".share-buttons", ".socials", ".social-share", ".feedback", ".related-links",
            ".print-btn", ".btn-share", ".ad-banner", ".ads", "form", "button",
            "input", "select", "option", "img", "iframe", "svg", "noscript",
            ".breadcrumbs", ".banner", ".nav-bar", ".menu", ".footer", ".header",
            ".related-services", "#related-services", ".related-contents", "#related-contents"
        ]
        for sel in selectores_ruido:
            for element in contenedor_principal.select(sel):
                element.decompose()

        # 3. Extraer título
        titulo = ""
        titulo_tag = soup.find("h1")
        if titulo_tag:
            titulo = titulo_tag.get_text().strip()
        else:
            titulo_meta = soup.find("title")
            if titulo_meta:
                titulo = titulo_meta.get_text().strip()

        # 4. Extraer y filtrar enlaces útiles antes de convertir a Markdown
        # Buscaremos links dentro del contenedor principal
        enlaces_extraidos = []
        for a_tag in contenedor_principal.find_all("a", href=True):
            href = a_tag["href"]
            texto = a_tag.get_text().strip()

            # Resolver URLs relativas
            url_absoluta = urljoin(base_url, href)

            # Evitar anclas locales (#...) o javascript:
            if url_absoluta.startswith("javascript:") or href.startswith("#"):
                continue

            # Filtrar links repetidos o vacíos
            if texto and url_absoluta not in [lnk["url"] for lnk in enlaces_extraidos]:
                enlaces_extraidos.append({"texto": texto, "url": url_absoluta})

        # 5. Convertir a Markdown el contenido principal
        # Configuramos markdownify para remover divs pero mantener tablas y listas
        markdown_text = md(
            str(contenedor_principal),
            strip=["div", "span"],
            heading_style="ATX",
        )

        # 6. Limpieza final de espacios en blanco
        lineas = [linea.strip() for linea in markdown_text.split("\n")]
        # Mantener solo una línea en blanco consecutiva
        lineas_limpias = []
        prev_vacia = False
        for l in lineas:
            if not l:
                if not prev_vacia:
                    lineas_limpias.append("")
                    prev_vacia = True
            else:
                lineas_limpias.append(l)
                prev_vacia = False

        markdown_limpio = "\n".join(lineas_limpias).strip()

        # 7. Optimización de Tokens: Truncar a 4000 caracteres
        max_caracteres = 4000
        if len(markdown_limpio) > max_caracteres:
            markdown_limpio = (
                markdown_limpio[:max_caracteres] 
                + "\n\n... [Contenido truncado para optimización de tokens] ..."
            )

        return {
            "titulo": titulo,
            "contenido_markdown": markdown_limpio,
            "links": enlaces_extraidos,
        }


# ===============================================================================
# Factory de Scrapers
# ===============================================================================

class ScraperFactory:
    """
    Factory para devolver la instancia de scraper adecuada.
    """

    @staticmethod
    def get_scraper(url: str) -> BaseWebScraper:
        parsed = urlparse(url)
        dominio = parsed.netloc.lower()

        if "gob.pe" in dominio:
            return GobPeWebScraper()

        # Fallback a un scraper genérico (que actualmente es el mismo GobPeWebScraper pero actúa por defecto)
        return GobPeWebScraper()


# ===============================================================================
# Herramientas para LangChain (OOP)
# ===============================================================================

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


class ConsultarContenidoWebSchema(BaseModel):
    url: str = Field(description="URL de la página web a la que se desea consultar su contenido.")


class ConsultarContenidoWebTool(BaseTool):
    name: str = "consultar_contenido_web"
    description: str = (
        "Descarga el contenido de una URL (especialmente de gob.pe) y lo devuelve limpio en formato Markdown. "
        "Úsalo para leer el contenido detallado de cualquier paso, requisito, costo o sub-trámite."
    )
    args_schema: type[BaseModel] = ConsultarContenidoWebSchema

    def _run(self, url: str) -> str:
        try:
            scraper = ScraperFactory.get_scraper(url)
            resultado = scraper.scrape(url)
            return f"# {resultado['titulo']}\n\n{resultado['contenido_markdown']}"
        except Exception as e:
            return f"Error al intentar consultar la página: {e}"


class ExtraerEnlacesPaginaSchema(BaseModel):
    url: str = Field(description="URL de la página de la cual extraer enlaces.")


class ExtraerEnlacesPaginaTool(BaseTool):
    name: str = "extraer_enlaces_pagina"
    description: str = (
        "Extrae y lista los enlaces útiles y sus textos descriptivos dentro de una página. "
        "Úsalo para descubrir qué sub-trámites o pasos detallados están enlazados desde una página general."
    )
    args_schema: type[BaseModel] = ExtraerEnlacesPaginaSchema

    def _run(self, url: str) -> str:
        try:
            scraper = ScraperFactory.get_scraper(url)
            resultado = scraper.scrape(url)
            links = resultado.get("links", [])
            if not links:
                return "No se encontraron enlaces en esta página."
            res = ["Enlaces disponibles:"]
            for idx, item in enumerate(links):
                res.append(f"{idx + 1}. [{item['texto']}]({item['url']})")
            return "\n".join(res)
        except Exception as e:
            return f"Error al intentar extraer enlaces: {e}"
