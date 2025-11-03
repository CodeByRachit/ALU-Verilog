// Filename: mul.v
// Opcode: 3'b010 (Multiplication: A * B)

module mul (
    input [3:0] A,
    input [3:0] B,
    output [7:0] result,      // 8-bit output (Full 4x4 product)
    output carry_out         // 1-bit (Unused, set to 0)
);

    // 4-bit * 4-bit requires a maximum of 8 bits, which fits the specification.
    assign result = A * B;

    // Carry out is not standard for multiplication
    assign carry_out = 1'b0;

endmodule
