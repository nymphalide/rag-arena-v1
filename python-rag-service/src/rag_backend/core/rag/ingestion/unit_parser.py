# rag-tier: inner
import re
from typing import List, Optional, Dict, Any, Tuple
from rag_backend.core.models.law_unit import LawUnitCreate
from rag_backend.core.models.unit_type import UnitType


class TrafficCodeParser:
    """
    Parses pre-loaded corpus lines into a flat list of LawUnitCreate.
    """

    REGEX_CHAPTER = re.compile(r"^(CAPITOLUL|TITLUL)\s+([IVXLCDM]+)(?::\s*(.*))?", re.IGNORECASE)
    REGEX_SECTION = re.compile(r"^SEC[TȚ]IUNEA\s+(?:nr\.\s*)?(\d+|a\s+[a-z0-9-]+-a)(?:\s*(.*))?", re.IGNORECASE)
    REGEX_ART = re.compile(r"^Art\.\s*(\d+(?:\.\d+)?)\.?\s*(.*)", re.IGNORECASE)
    REGEX_PARA = re.compile(r"^\((\d+(?:\.\d+)?)\)\s*(.*)")
    REGEX_LETTER = re.compile(r"^([a-z])\)\s*(.*)")
    REGEX_NUM_ITEM = re.compile(r"^(\d+(?:\.\d+)?)\.\s*(.*?)(?:\s*-\s*(.*))?$")

    def __init__(self) -> None:
        self.results: List[LawUnitCreate] = []

        self.active_chapter: Optional[str] = None
        self.active_section: Optional[str] = None
        self.active_article: Optional[str] = None
        self.active_paragraph: Optional[str] = None
        self.active_list_parent: Optional[str] = None

        self.current_buffer: List[str] = []
        self.pending_meta: Optional[Dict[str, Any]] = None

    def _flush_buffer(self):
        if self.pending_meta and self.current_buffer:
            content = " ".join(self.current_buffer)
            self.results.append(LawUnitCreate(content=content, **self.pending_meta))

        self.current_buffer = []
        self.pending_meta = None

    def _tokenize(self, line: str) -> Tuple[str, Any]:
        """The Lexer: Returns a structural tuple (Token_Type, Match_Data)"""
        if match := self.REGEX_CHAPTER.match(line): return 'CHAPTER', match
        if match := self.REGEX_SECTION.match(line): return 'SECTION', match
        if match := self.REGEX_ART.match(line): return 'ARTICLE', match
        if match := self.REGEX_PARA.match(line): return 'PARAGRAPH', match
        if match := self.REGEX_LETTER.match(line): return 'LETTER', match
        if match := self.REGEX_NUM_ITEM.match(line): return 'NUMBERED', match
        return 'TEXT', line

    def parse(self, lines: List[str]) -> List[LawUnitCreate]:
        """Parse pre-loaded, normalized corpus lines into LawUnitCreate objects.
        """
        for line in lines:
            token_type, match_data = self._tokenize(line)

            # Universal Pre-processing: Flush if a NEW structural unit begins
            if token_type != 'TEXT':
                self._flush_buffer()

            match token_type:
                case 'CHAPTER':
                    num, title = match_data.group(2), match_data.group(3) or line
                    self.active_chapter = f"cap_{num}"
                    self.active_section = self.active_article = self.active_paragraph = self.active_list_parent = None
                    self.pending_meta = {"id": self.active_chapter, "parent_id": None, "unit_type": UnitType.CHAPTER, "meta_info": {"title": title}}

                case 'SECTION':
                    sec_num = match_data.group(1).replace(' ', '_')
                    title = match_data.group(2) or line
                    unit_id = f"{self.active_chapter}_sec_{sec_num}" if self.active_chapter else f"sec_{sec_num}"
                    self.active_section = unit_id
                    self.active_article = self.active_paragraph = self.active_list_parent = None
                    self.pending_meta = {"id": self.active_section, "parent_id": self.active_chapter, "unit_type": UnitType.SECTION, "meta_info": {"title": title, "number": sec_num}}

                case 'ARTICLE':
                    art_num = match_data.group(1)
                    self.active_article = f"art_{art_num.replace('.', '_')}"
                    self.active_paragraph = self.active_list_parent = None
                    self.pending_meta = {"id": self.active_article, "parent_id": self.active_section or self.active_chapter, "unit_type": UnitType.ARTICLE, "meta_info": {"number": art_num}}

                case 'PARAGRAPH':
                    para_num = match_data.group(1)
                    self.active_paragraph = f"{self.active_article}_alin_{para_num.replace('.', '_')}"
                    self.active_list_parent = self.active_paragraph
                    self.pending_meta = {"id": self.active_paragraph, "parent_id": self.active_article, "unit_type": UnitType.PARAGRAPH, "meta_info": {"number": para_num}}

                case 'LETTER':
                    letter = match_data.group(1)
                    unit_id = f"{self.active_list_parent or self.active_article}_lit_{letter}"
                    self.pending_meta = {"id": unit_id, "parent_id": self.active_list_parent or self.active_article, "unit_type": UnitType.LETTER_ITEM, "meta_info": {"letter": letter}}

                case 'NUMBERED':
                    num = match_data.group(1)
                    unit_id = f"{self.active_article or 'anexa'}_pct_{num.replace('.', '_')}"
                    self.pending_meta = {"id": unit_id, "parent_id": self.active_list_parent or self.active_article, "unit_type": UnitType.NUMBERED_ITEM, "meta_info": {"number": num}}

                case 'TEXT':
                    # Edge case: Catching unnumbered prologue text before paragraphs start
                    if not self.current_buffer and self.active_article and not self.active_paragraph:
                        self.pending_meta = {"id": f"{self.active_article}_prologue", "parent_id": self.active_article, "unit_type": UnitType.PROLOGUE, "meta_info": {}}

            # Universal Post-processing: Always append the current line to the active buffer
            self.current_buffer.append(line)

        self._flush_buffer()
        return self.results