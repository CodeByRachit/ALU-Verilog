// Filename: div.v
// Opcode: 3'b011 (Division: A / B)

module div (
    input [3:0] A,
    input [3:0] B,
    output [7:0] result,      // 8-bit output (Quotient, zero-extended)
    output carry_out         // 1-bit Division-by-Zero flag (1 if B == 0)
);

    wire [3:0] quotient;

    // Check for division by zero
    assign carry_out = (B == 4'b0000);

    // Conditional assignment: If B is zero, output error code 4'hF (15), otherwise output quotient
    assign quotient = carry_out ? 4'hF : (A / B);

    // Result is the 8-bit zero-extended quotient
    assign result = {4'b0000, quotient};

endmodule
