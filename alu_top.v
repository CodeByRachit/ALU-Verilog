// Filename: alu_top.v
// Top-Level Integrator (MUX) - Performs NO computation internally.

module alu_top (
    // Inputs
    input [3:0] A,
    input [3:0] B,
    input [2:0] opcode,     // 3-bit control signal

    // Outputs
    output reg [7:0] O_result, // 8-bit result bus
    output reg carry_out       // 1-bit flag/carry bus
);

    // Wires to hold results from all operation modules (Crucial for modular design)
    wire [7:0] add_res, sub_res, mul_res, div_res, log_res_and, log_res_or, custom_max_res, log_res_not;
    wire add_co, sub_co, mul_co, div_co, log_co_and, log_co_or, custom_max_co, log_co_not;

    // 1. Instantiation of all 8 Operation Modules
    // Each module is connected to the primary inputs A, B and their unique output wires.
    add U_ADD (.A(A), .B(B), .result(add_res), .carry_out(add_co));
    sub U_SUB (.A(A), .B(B), .result(sub_res), .carry_out(sub_co));
    mul U_MUL (.A(A), .B(B), .result(mul_res), .carry_out(mul_co));
    div U_DIV (.A(A), .B(B), .result(div_res), .carry_out(div_co));
    
    logic_and U_AND (.A(A), .B(B), .result(log_res_and), .carry_out(log_co_and));
    logic_or U_OR (.A(A), .B(B), .result(log_res_or), .carry_out(log_co_or));
    custom_max U_CUSTOM_MAX (.A(A), .B(B), .result(custom_max_res), .carry_out(custom_max_co));
    logic_not U_NOT (.A(A), .B(B), .result(log_res_not), .carry_out(log_co_not));

    // 2. Output Multiplexing (Selection Logic)
    // The 'always' block acts as an 8-to-1 MUX controlled by the opcode.
    always @(*) begin
        // Default assignments to prevent latches and provide a clear error state
        O_result = 8'hAA; // Arbitrary error code
        carry_out = 1'b1;  // Use carry out as an error flag on default/undefined case

        case (opcode)
            3'b000: begin O_result = add_res; carry_out = add_co; end       // ADD
            3'b001: begin O_result = sub_res; carry_out = sub_co; end       // SUB
            3'b010: begin O_result = mul_res; carry_out = mul_co; end       // MUL
            3'b011: begin O_result = div_res; carry_out = div_co; end       // DIV (Div-by-Zero Flag)
            3'b100: begin O_result = log_res_and; carry_out = log_co_and; end // AND
            3'b101: begin O_result = log_res_or; carry_out = log_co_or; end    // OR
            3'b110: begin O_result = custom_max_res; carry_out = custom_max_co; end // CUSTOM MAX
            3'b111: begin O_result = log_res_not; carry_out = log_co_not; end   // NOT

            default: begin
                O_result = 8'hAA; // Redundant, but explicit error signaling
                carry_out = 1'b1;
            end
        endcase
    end

endmodule
