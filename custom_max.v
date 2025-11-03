// Filename: custom_max.v
// Opcode: 3'b110 (CUSTOM: Max Value Selection) - INNOVATION

module custom_max (
    input [3:0] A,
    input [3:0] B,
    output [7:0] result,      // 8-bit output (Max(A, B), zero-extended)
    output carry_out         // 1-bit (Unused, set to 0)
);

    // Ternary operator: if A > B, max_val = A, else max_val = B
    wire [3:0] max_val;
    assign max_val = (A > B) ? A : B;

    // Result is the 8-bit zero-extended maximum value
    assign result = {4'b0000, max_val};

    // Carry out is unused
    assign carry_out = 1'b0;

endmodule
