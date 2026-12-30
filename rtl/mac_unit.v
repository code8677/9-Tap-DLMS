// =============================================================================
// Module: mac_unit
// Description:
//   9-tap (parameterized) adaptive FIR Multiply-Accumulate (MAC) unit.
//   Full-precision products (2*DATA_W bits) are summed in an ACC_W-bit adder
//   (ACC_W = 2*DATA_W + ceil(log2(NUM_TAPS)) = 36 bits for 16-bit, 9-tap),
//   eliminating any possibility of internal accumulator overflow.
//   Output is rounded (round-half-toward-+inf, matching Python fixed-point model)
//   and saturated symmetrically to DATA_W bits with overflow detection flag.
//
//   Latency:
//     PIPELINED = 0 : 0 cycles (combinational reference MAC)
//     PIPELINED = 1 : 3 cycles (m1 = 3: mult reg + adder tree L1 + final reg)
// =============================================================================
`timescale 1ns/1ps

module mac_unit #(
    parameter integer DATA_W    = 16,
    parameter integer FRAC_W    = 13,
    parameter integer NUM_TAPS  = 9,
    parameter integer GUARD_W   = 4,
    parameter integer PIPELINED = 1
) (
    input  wire                          clk,
    input  wire                          rst,
    input  wire [NUM_TAPS*DATA_W-1:0]    x_vec,
    input  wire [NUM_TAPS*DATA_W-1:0]    w_vec,
    output wire signed [DATA_W-1:0]      y_out,
    output wire                          overflow
);

    localparam integer PROD_W = 2 * DATA_W;
    localparam integer ACC_W  = PROD_W + GUARD_W;

    // -------------------------------------------------------------------------
    // Explicit round-half-toward-+inf right shift and symmetric saturation
    // -------------------------------------------------------------------------
    localparam signed [ACC_W-1:0] MAX_OUT = {{(ACC_W-DATA_W+1){1'b0}}, {(DATA_W-1){1'b1}}};
    localparam signed [ACC_W-1:0] MIN_OUT = {{(ACC_W-DATA_W+1){1'b1}}, {(DATA_W-1){1'b0}}};
    localparam signed [ACC_W-1:0] ROUND_BIAS = (FRAC_W > 0) ? ({{(ACC_W-1){1'b0}}, 1'b1} <<< (FRAC_W - 1)) : {ACC_W{1'b0}};

    // -------------------------------------------------------------------------
    // Stage 1: Nine parallel full-precision multipliers
    // -------------------------------------------------------------------------
    wire signed [PROD_W-1:0] prod [0:NUM_TAPS-1];
    wire signed [ACC_W-1:0]  prod_ext [0:NUM_TAPS-1];

    genvar k;
    generate
        for (k = 0; k < NUM_TAPS; k = k + 1) begin : gen_mults
            wire signed [DATA_W-1:0] x_tap = x_vec[k*DATA_W +: DATA_W];
            wire signed [DATA_W-1:0] w_tap = w_vec[k*DATA_W +: DATA_W];

            fixed_point_multiplier #(
                .A_W       (DATA_W),
                .B_W       (DATA_W),
                .PIPELINED (PIPELINED)
            ) u_mult (
                .clk      (clk),
                .rst      (rst),
                .a_in     (w_tap),
                .b_in     (x_tap),
                .prod_out (prod[k])
            );

            assign prod_ext[k] = {{GUARD_W{prod[k][PROD_W-1]}}, prod[k]};
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stages 2 & 3: Adder tree + explicit rounding & saturation
    // -------------------------------------------------------------------------
    function [DATA_W:0] round_sat_mac;
        input signed [ACC_W-1:0] acc_val;
        reg signed [ACC_W-1:0] rounded;
        reg                    ovf;
        reg signed [DATA_W-1:0] sat_val;
        begin
            rounded = (acc_val + ROUND_BIAS) >>> FRAC_W;
            if (rounded > MAX_OUT) begin
                sat_val = MAX_OUT[DATA_W-1:0];
                ovf     = 1'b1;
            end else if (rounded < MIN_OUT) begin
                sat_val = MIN_OUT[DATA_W-1:0];
                ovf     = 1'b1;
            end else begin
                sat_val = rounded[DATA_W-1:0];
                ovf     = 1'b0;
            end
            round_sat_mac = {ovf, sat_val};
        end
    endfunction

    generate
        if (PIPELINED != 0 && NUM_TAPS == 9) begin : gen_pipe_tree_9
            // Stage 2: balanced 2-add partial sums (4 + 4 + 1 -> 3 terms)
            reg signed [ACC_W-1:0] s0_reg, s1_reg, s2_reg;
            // Stage 3: final sum + round + saturate output register
            reg signed [DATA_W-1:0] y_reg;
            reg                     ovf_reg;
            wire signed [ACC_W-1:0] acc_final;
            wire [DATA_W:0]         rs_res;

            assign acc_final = (s0_reg + s1_reg) + s2_reg;
            assign rs_res    = round_sat_mac(acc_final);

            always @(posedge clk) begin
                if (rst) begin
                    s0_reg  <= {ACC_W{1'b0}};
                    s1_reg  <= {ACC_W{1'b0}};
                    s2_reg  <= {ACC_W{1'b0}};
                    y_reg   <= {DATA_W{1'b0}};
                    ovf_reg <= 1'b0;
                end else begin
                    s0_reg  <= (prod_ext[0] + prod_ext[1]) + (prod_ext[2] + prod_ext[3]);
                    s1_reg  <= (prod_ext[4] + prod_ext[5]) + (prod_ext[6] + prod_ext[7]);
                    s2_reg  <= prod_ext[8];
                    y_reg   <= rs_res[DATA_W-1:0];
                    ovf_reg <= rs_res[DATA_W];
                end
            end

            assign y_out    = y_reg;
            assign overflow = ovf_reg;
        end else if (PIPELINED != 0) begin : gen_pipe_tree_generic
            // Generic 2-stage reduction after multiplier register (m1 = 3 total)
            integer idx;
            reg signed [ACC_W-1:0] sum_half_lo, sum_half_hi;
            reg signed [ACC_W-1:0] acc_comb_lo, acc_comb_hi;
            reg signed [DATA_W-1:0] y_reg;
            reg                     ovf_reg;
            wire [DATA_W:0]         rs_res;

            always @(*) begin
                acc_comb_lo = {ACC_W{1'b0}};
                acc_comb_hi = {ACC_W{1'b0}};
                for (idx = 0; idx < NUM_TAPS; idx = idx + 1) begin
                    if (idx < (NUM_TAPS / 2))
                        acc_comb_lo = acc_comb_lo + prod_ext[idx];
                    else
                        acc_comb_hi = acc_comb_hi + prod_ext[idx];
                end
            end

            assign rs_res = round_sat_mac(sum_half_lo + sum_half_hi);

            always @(posedge clk) begin
                if (rst) begin
                    sum_half_lo <= {ACC_W{1'b0}};
                    sum_half_hi <= {ACC_W{1'b0}};
                    y_reg       <= {DATA_W{1'b0}};
                    ovf_reg     <= 1'b0;
                end else begin
                    sum_half_lo <= acc_comb_lo;
                    sum_half_hi <= acc_comb_hi;
                    y_reg       <= rs_res[DATA_W-1:0];
                    ovf_reg     <= rs_res[DATA_W];
                end
            end

            assign y_out    = y_reg;
            assign overflow = ovf_reg;
        end else begin : gen_comb_tree
            integer idx;
            reg signed [ACC_W-1:0] acc_comb;
            wire [DATA_W:0]        rs_res;

            always @(*) begin
                acc_comb = {ACC_W{1'b0}};
                for (idx = 0; idx < NUM_TAPS; idx = idx + 1) begin
                    acc_comb = acc_comb + prod_ext[idx];
                end
            end

            assign rs_res   = round_sat_mac(acc_comb);
            assign y_out    = rs_res[DATA_W-1:0];
            assign overflow = rs_res[DATA_W];
        end
    endgenerate

endmodule
