"""Silver bytecode assembly, validation, and disassembly."""

from silverlang.bytecode.model import (
    BytecodeFunction,
    BytecodeInstruction,
    BytecodeProgram,
    assemble,
    decode_bytecode,
    disassemble,
    encode_bytecode,
)

__all__ = [
    "BytecodeFunction",
    "BytecodeInstruction",
    "BytecodeProgram",
    "assemble",
    "decode_bytecode",
    "disassemble",
    "encode_bytecode",
]
