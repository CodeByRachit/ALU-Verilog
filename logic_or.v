// Filename: logic_or.v
// Opcode: 3'b101 (Bitwise Logical OR: A | B)

module logic_or (
    input [3:0] A,
    input [3:0] B,
    output [7:0] result,      // 8-bit output (Zero-extended result)
    output carry_out         // 1-bit (Unused, set to 0)
);

    // Bitwise OR operation
    assign result = {4'b0000, A | B};

    // Carry out is unused
    assign carry_out = 1'b0;

endmodule
