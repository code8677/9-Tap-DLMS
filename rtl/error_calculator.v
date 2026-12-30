// =============================================================================
// Module: error_calculator
// Description:
//   Computes e(n) = sat(d(n) - y(n)) using a (DATA_W+1)-bit signed intermediate
//   subtraction to detect and saturate overflow cleanly.
//   Latency:
//     PIPELINED = 0 : 0 cycles (combinational)
//     PIPELINED = 1 : 1 cycle  (m2 = 1 registered output)
// =============================================================================
`timescale 1ns/1ps

module error_calculator #(
    parameter integer DATA_W    = 16,
    parameter integer PIPELINED = 1
) (
    input  wire                      clk,
    input  wire                      rst,
    input  wire signed [DATA_W-1:0]  d_in,
    input  wire signed [DATA_W-1:0]  y_in,
    output wire signed [DATA_W-1:0]  e_out,
    output wire                      overflow
);

    localparam signed [DATA_W:0] MAX_ERR = {2'b00, {(DATA_W-1){1'b1}}};
    localparam signed [DATA_W:0] MIN_ERR = {2'b11, {(DATA_W-1){1'b0}}};

    wire signed [DATA_W:0] diff_ext;
    reg  signed [DATA_W-1:0] e_comb;
    reg                      ovf_comb;

    assign diff_ext = $signed({d_in[DATA_W-1], d_in}) - $signed({y_in[DATA_W-1], y_in});

    always @(*) begin
        if (diff_ext > MAX_ERR) begin
            e_comb   = MAX_ERR[DATA_W-1:0];
            ovf_comb = 1'b1;
        end else if (diff_ext < MIN_ERR) begin
            e_comb   = MIN_ERR[DATA_W-1:0];
            ovf_comb = 1'b1;
        end else begin
            e_comb   = diff_ext[DATA_W-1:0];
            ovf_comb = 1'b0;
        end
    end

    generate
        if (PIPELINED != 0) begin : gen_pipelined
            reg signed [DATA_W-1:0] e_reg;
            reg                     ovf_reg;
            always @(posedge clk) begin
                if (rst) begin
                    e_reg   <= {DATA_W{1'b0}};
                    ovf_reg <= 1'b0;
                end else begin
                    e_reg   <= e_comb;
                    ovf_reg <= ovf_comb;
                end
            end
            assign e_out    = e_reg;
            assign overflow = ovf_reg;
        end else begin : gen_comb
            assign e_out    = e_comb;
            assign overflow = ovf_comb;
        end
    endgenerate

endmodule
