// Filename: logic_and.v
// Opcode: 3'b100 (Bitwise Logical AND: A & B)

module logic_and (
    input [3:0] A,
    input [3:0] B,
    output [7:0] result,      // 8-bit output (Zero-extended result)
    output carry_out         // 1-bit (Unused, set to 0)
);

    // Bitwise AND operation
    assign result = {4'b0000, A & B};

    // Carry out is unused
    assign carry_out = 1'b0;

endmodule
