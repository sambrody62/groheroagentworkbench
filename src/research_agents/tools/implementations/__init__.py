"""Tool implementations for the research pipeline.

Importing this module triggers tool registration via decorators.
"""

from .firecrawl_scrape import FirecrawlScrapeTool
from .tavily_search import TavilySearchTool

__all__ = ["TavilySearchTool", "FirecrawlScrapeTool"]
