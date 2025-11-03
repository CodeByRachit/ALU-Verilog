// Filename: sub.v
// Opcode: 3'b001 (Subtraction: A - B)

module sub (
    input [3:0] A,
    input [3:0] B,
    output [7:0] result,      // 8-bit output (Zero-extended difference)
    output carry_out         // 1-bit No-Borrow flag (1 if A >= B)
);

    // Subtraction (A - B) is calculated using Two's Complement: A + (~B) + 1
    // The sum is 5 bits to correctly calculate the final carry
    wire [4:0] difference_5bit;

    // Perform the A + (~B) + 1 operation
    assign difference_5bit = A + (~B) + 1'b1;

    // result[7:4] = 0 (Zero-extension)
    // result[3:0] = Difference of A-B
    assign result = {4'b0000, difference_5bit[3:0]};

    // carry_out is the final carry, which is the No-Borrow flag
    // (1 indicates A >= B, so the result is positive or zero)
    assign carry_out = difference_5bit[4];

endmodule
