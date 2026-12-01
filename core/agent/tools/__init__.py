"""Tool registry — เลือกชุด tool ตามการตั้งค่าของแต่ละคำถาม"""
from typing import List

from core.agent.tools.attachment import ReadAttachmentTool, ReadOutputTool
from core.agent.tools.base import Tool
from core.agent.tools.books import (BookOutlineTool, ListBooksTool, ReadBookTool, ReadSectionTool,
                                    SearchBooksTool)
from core.agent.tools.web import WebFetchTool, WebSearchTool


def build_tools(use_web_search: bool = False, has_attachment: bool = False) -> List[Tool]:
    tools: List[Tool] = [SearchBooksTool(), ReadBookTool(), ListBooksTool(),
                         BookOutlineTool(), ReadSectionTool(), ReadOutputTool()]
    if has_attachment:
        tools.append(ReadAttachmentTool())
    if use_web_search:
        tools += [WebSearchTool(), WebFetchTool()]
    return tools
