"""Handwritten Silver lexer with indentation tokens."""

from __future__ import annotations

from dataclasses import dataclass

from silverlang.core.errors import SilverError


KEYWORDS = {
    "agent",
    "fn",
    "goal",
    "hidden",
    "layers",
    "model",
    "return",
    "tool",
    "vocab",
}


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: str
    line: int
    column: int

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "value": self.value,
            "line": self.line,
            "column": self.column,
        }


class Lexer:
    """Streaming-friendly reference lexer for the Silver language."""

    def __init__(self, source: str):
        self.source = source.replace("\r\n", "\n")
        self.tokens: list[Token] = []
        self.indents = [0]

    def lex(self) -> tuple[Token, ...]:
        for line_number, raw_line in enumerate(self.source.split("\n"), start=1):
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            self._emit_indent(indent, line_number)
            self._lex_line(raw_line[indent:], line_number, indent + 1)
            self.tokens.append(Token("NEWLINE", "", line_number, len(raw_line) + 1))
        while len(self.indents) > 1:
            self.indents.pop()
            self.tokens.append(
                Token("DEDENT", "", line_number if self.source else 1, 1)
            )
        self.tokens.append(Token("EOF", "", line_number if self.source else 1, 1))
        return tuple(self.tokens)

    def _emit_indent(self, indent: int, line: int) -> None:
        current = self.indents[-1]
        if indent > current:
            self.indents.append(indent)
            self.tokens.append(Token("INDENT", "", line, 1))
        elif indent < current:
            while len(self.indents) > 1 and indent < self.indents[-1]:
                self.indents.pop()
                self.tokens.append(Token("DEDENT", "", line, 1))
            if indent != self.indents[-1]:
                raise SilverError("LEX_INDENT", "inconsistent indentation", line, 1)

    def _lex_line(self, text: str, line: int, base_column: int) -> None:
        index = 0
        while index < len(text):
            char = text[index]
            column = base_column + index
            if char.isspace():
                index += 1
                continue
            if char == "#":
                break
            if char.isalpha() or char == "_":
                start = index
                while index < len(text) and (
                    text[index].isalnum() or text[index] == "_"
                ):
                    index += 1
                value = text[start:index]
                kind = value.upper() if value in KEYWORDS else "IDENT"
                self.tokens.append(Token(kind, value, line, column))
                continue
            if char.isdigit():
                start = index
                while index < len(text) and text[index].isdigit():
                    index += 1
                if index < len(text) and text[index] == ".":
                    index += 1
                    while index < len(text) and text[index].isdigit():
                        index += 1
                    self.tokens.append(Token("FLOAT", text[start:index], line, column))
                else:
                    self.tokens.append(Token("INT", text[start:index], line, column))
                continue
            if char in ('"', "'"):
                value, index = self._string(text, index, line, column)
                self.tokens.append(Token("STRING", value, line, column))
                continue
            if char in "():,+-*/=":
                names = {
                    "(": "LPAREN",
                    ")": "RPAREN",
                    ":": "COLON",
                    ",": "COMMA",
                    "+": "PLUS",
                    "-": "MINUS",
                    "*": "STAR",
                    "/": "SLASH",
                    "=": "EQUAL",
                }
                self.tokens.append(Token(names[char], char, line, column))
                index += 1
                continue
            raise SilverError(
                "LEX_CHAR", f"unexpected character {char!r}", line, column
            )

    def _string(self, text: str, index: int, line: int, column: int) -> tuple[str, int]:
        quote = text[index]
        index += 1
        value = []
        while index < len(text):
            char = text[index]
            if char == quote:
                return "".join(value), index + 1
            if char == "\\":
                index += 1
                if index >= len(text):
                    break
                escapes = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}
                value.append(escapes.get(text[index], text[index]))
            else:
                value.append(char)
            index += 1
        raise SilverError("LEX_STRING", "unterminated string", line, column)
