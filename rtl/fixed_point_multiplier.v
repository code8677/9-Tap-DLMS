// =============================================================================
// Module: fixed_point_multiplier
// Description:
//   Parameterizable signed fixed-point multiplier preserving full product width
//   A_W + B_W with optional single-stage pipeline register (PIPELINED = 1).
//   No internal rounding or truncation occurs inside this module; scaling,
//   rounding, and saturation are performed explicitly at output boundaries.
// =============================================================================
`timescale 1ns/1ps

module fixed_point_multiplier #(
    parameter integer A_W       = 16,
    parameter integer B_W       = 16,
    parameter integer PIPELINED = 0
) (
    input  wire                      clk,
    input  wire                      rst,
    input  wire signed [A_W-1:0]     a_in,
    input  wire signed [B_W-1:0]     b_in,
    output wire signed [A_W+B_W-1:0] prod_out
);

    localparam integer PROD_W = A_W + B_W;
    wire signed [PROD_W-1:0] prod_comb;
    assign prod_comb = $signed(a_in) * $signed(b_in);

    generate
        if (PIPELINED != 0) begin : gen_pipelined
            reg signed [PROD_W-1:0] prod_reg;
            always @(posedge clk) begin
                if (rst) begin
                    prod_reg <= {PROD_W{1'b0}};
                end else begin
                    prod_reg <= prod_comb;
                end
            end
            assign prod_out = prod_reg;
        end else begin : gen_comb
            assign prod_out = prod_comb;
        end
    endgenerate

endmodule
