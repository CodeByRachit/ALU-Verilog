// Filename: alu_tb.v
// Comprehensive testbench to verify all 8 ALU operations.

// --- FIX: Include all source files to ensure successful compilation ---
// This is the most reliable way to handle multi-file compilation in online IDEs.
`include "alu_top.v"
`include "add.v"
`include "sub.v"
`include "mul.v"
`include "div.v"
`include "logic_and.v"
`include "logic_or.v"
`include "logic_not.v"
`include "custom_max.v"
// --------------------------------------------------------------------

`timescale 1ns/1ps

module alu_tb;

    // Testbench Signals (reg for inputs, wire for outputs)
    reg [3:0] A_tb, B_tb;
    reg [2:0] opcode_tb;
    wire [7:0] O_result_tb;
    wire carry_out_tb;

    // Instantiate the Top-Level Module (This is the line that was failing!)
    alu_top UUT (
        .A(A_tb),
        .B(B_tb),
        .opcode(opcode_tb),
        .O_result(O_result_tb),
        .carry_out(carry_out_tb)
    );

    // Initial block for monitoring output and generating waveforms (VCD file)
    initial begin
        // Waveform generation commands (required for submission screenshots)
        $dumpfile("alu_waves.vcd");
        $dumpvars(0, UUT); // Dumps all signals in the ALU_TOP hierarchy

        // Console Header for clear output
        $display("------------------------------------------------------------------");
        $display("Time | Op | A(H) | B(H) | Result(D) | Result(H) | Carry | Operation");
        $display("------------------------------------------------------------------");
        // Monitor current signal values
        $monitor("%t | %b | %h | %h | %0d | %h | %b |", $time, opcode_tb, A_tb, B_tb, O_result_tb, O_result_tb, carry_out_tb);
    end

    // Stimulus Generation (Running all 8 test cases)
    initial begin
        // Initial reset
        A_tb = 4'h0; B_tb = 4'h0; opcode_tb = 3'b000;
        #10; // Wait 10ns

        // 1. ADDITION (000): 15+1=Overflow(C=1)
        opcode_tb = 3'b000;
        A_tb = 4'h9; B_tb = 4'h6; #10; // 9 + 6 = 15 (0x0F), Carry=0
        A_tb = 4'hF; B_tb = 4'h1; #10; // 15 + 1 = 16. Sum=0, Carry=1 (Overflow Check)

        // 2. SUBTRACTION (001): 13-5=8(C=1), 2-4=-2(C=0)
        opcode_tb = 3'b001;
        A_tb = 4'hD; B_tb = 4'h5; #10; // 13 - 5 = 8 (0x08), Carry=1 (No Borrow)
        A_tb = 4'h2; B_tb = 4'h4; #10; // 2 - 4 = -2 (0xE in 2's comp), Carry=0 (Borrow)

        // 3. MULTIPLICATION (010): 11*4=44, 15*14=210
        opcode_tb = 3'b010;
        A_tb = 4'hB; B_tb = 4'h4; #10; // 11 * 4 = 44 (0x2C), Carry=0
        A_tb = 4'hF; B_tb = 4'hE; #10; // 15 * 14 = 210 (0xD2), Carry=0 (Boundary Check)

        // 4. DIVISION (011): 12/3=4, 15/0=Error(C=1)
        opcode_tb = 3'b011;
        A_tb = 4'hC; B_tb = 4'h3; #10; // 12 / 3 = 4 (0x04), Carry=0
        A_tb = 4'hF; B_tb = 4'h0; #10; // 15 / 0 = Error (0x0F), Carry=1 (Div-by-Zero Flag Check)

        // 5. LOGIC AND (100): 12&10=8
        opcode_tb = 3'b100;
        A_tb = 4'hC; B_tb = 4'hA; #10; // 1100 & 1010 = 1000 (8), Carry=0

        // 6. LOGIC OR (101): 12|10=14
        opcode_tb = 3'b101;
        A_tb = 4'hC; B_tb = 4'hA; #10; // 1100 | 1010 = 1110 (14), Carry=0

        // 7. CUSTOM MAX (110) - INNOVATION
        opcode_tb = 3'b110;
        A_tb = 4'h7; B_tb = 4'hF; #10; // Max(7, 15) = 15 (0x0F), Carry=0

        // 8. LOGIC NOT (111)
        opcode_tb = 3'b111;
        A_tb = 4'hC; B_tb = 4'h0; #10; // ~1100 = 0011 (3), Carry=0

        $finish; // End simulation
    end
endmodule
