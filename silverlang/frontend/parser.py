"""Recursive-descent parser for the Silver language."""

from __future__ import annotations

from silverlang.core.errors import SilverError
from silverlang.frontend.ast import (
    AgentDef,
    Assign,
    Binary,
    FunctionDef,
    Literal,
    ModelDef,
    Name,
    Program,
    Return,
)
from silverlang.frontend.lexer import Lexer, Token


class Parser:
    def __init__(self, tokens: tuple[Token, ...]):
        self.tokens = tokens
        self.position = 0

    def parse(self) -> Program:
        items = []
        self._skip_newlines()
        while not self._check("EOF"):
            if self._match("AGENT"):
                items.append(self._agent())
            elif self._match("MODEL"):
                items.append(self._model())
            elif self._match("FN"):
                items.append(self._function())
            else:
                token = self._peek()
                raise SilverError(
                    "PARSE_TOP",
                    f"unexpected token {token.kind}",
                    token.line,
                    token.column,
                )
            self._skip_newlines()
        return Program(tuple(items))

    def _agent(self) -> AgentDef:
        name = self._consume("IDENT").value
        self._consume("COLON")
        self._consume("NEWLINE")
        self._consume("INDENT")
        goal = ""
        tools = []
        while not self._check("DEDENT"):
            if self._match("GOAL"):
                goal = self._consume("STRING").value
            elif self._match("TOOL"):
                tools.append(self._consume("STRING").value)
            else:
                token = self._peek()
                raise SilverError(
                    "PARSE_AGENT",
                    f"unexpected token {token.kind}",
                    token.line,
                    token.column,
                )
            self._consume("NEWLINE")
        self._consume("DEDENT")
        return AgentDef(name, goal, tuple(tools))

    def _model(self) -> ModelDef:
        name = self._consume("IDENT").value
        self._consume("COLON")
        self._consume("NEWLINE")
        self._consume("INDENT")
        values = {"vocab": 256, "hidden": 32, "layers": 2}
        while not self._check("DEDENT"):
            if self._match("VOCAB"):
                values["vocab"] = int(self._consume("INT").value)
            elif self._match("HIDDEN"):
                values["hidden"] = int(self._consume("INT").value)
            elif self._match("LAYERS"):
                values["layers"] = int(self._consume("INT").value)
            else:
                token = self._peek()
                raise SilverError(
                    "PARSE_MODEL",
                    f"unexpected token {token.kind}",
                    token.line,
                    token.column,
                )
            self._consume("NEWLINE")
        self._consume("DEDENT")
        return ModelDef(name, values["vocab"], values["hidden"], values["layers"])

    def _function(self) -> FunctionDef:
        name = self._consume("IDENT").value
        self._consume("LPAREN")
        self._consume("RPAREN")
        self._consume("COLON")
        self._consume("NEWLINE")
        self._consume("INDENT")
        body = []
        while not self._check("DEDENT"):
            body.append(self._statement())
            self._consume("NEWLINE")
        self._consume("DEDENT")
        return FunctionDef(name, tuple(body))

    def _statement(self) -> object:
        if self._match("RETURN"):
            return Return(self._expression())
        name = self._consume("IDENT").value
        self._consume("EQUAL")
        return Assign(name, self._expression())

    def _expression(self) -> object:
        expr = self._term()
        while self._match("PLUS", "MINUS"):
            operator = self._previous().value
            expr = Binary(expr, operator, self._term())
        return expr

    def _term(self) -> object:
        expr = self._factor()
        while self._match("STAR", "SLASH"):
            operator = self._previous().value
            expr = Binary(expr, operator, self._factor())
        return expr

    def _factor(self) -> object:
        if self._match("INT"):
            return Literal(int(self._previous().value))
        if self._match("FLOAT"):
            return Literal(float(self._previous().value))
        if self._match("STRING"):
            return Literal(self._previous().value)
        if self._match("IDENT"):
            return Name(self._previous().value)
        if self._match("LPAREN"):
            expr = self._expression()
            self._consume("RPAREN")
            return expr
        token = self._peek()
        raise SilverError(
            "PARSE_EXPR",
            f"expected expression, got {token.kind}",
            token.line,
            token.column,
        )

    def _skip_newlines(self) -> None:
        while self._match("NEWLINE"):
            pass

    def _match(self, *kinds: str) -> bool:
        if self._check(*kinds):
            self.position += 1
            return True
        return False

    def _check(self, *kinds: str) -> bool:
        return self._peek().kind in kinds

    def _consume(self, kind: str) -> Token:
        token = self._peek()
        if token.kind != kind:
            raise SilverError(
                "PARSE_EXPECT",
                f"expected {kind}, got {token.kind}",
                token.line,
                token.column,
            )
        self.position += 1
        return token

    def _peek(self) -> Token:
        return self.tokens[self.position]

    def _previous(self) -> Token:
        return self.tokens[self.position - 1]


def parse_source(source: str) -> Program:
    return Parser(Lexer(source).lex()).parse()
