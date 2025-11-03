// Filename: logic_not.v
// Opcode: 3'b111 (Bitwise Logical NOT: ~A)

module logic_not (
    input [3:0] A,
    input [3:0] B,            // B is ignored, but required for consistent port list
    output [7:0] result,      // 8-bit output (Zero-extended result)
    output carry_out         // 1-bit (Unused, set to 0)
);

    // Bitwise NOT operation on A
    assign result = {4'b0000, ~A};

    // Carry out is unused
    assign carry_out = 1'b0;

endmodule
