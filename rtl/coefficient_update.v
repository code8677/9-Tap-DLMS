// =============================================================================
// Module: coefficient_update
// Description:
//   Implements the canonical DLMS weight-update datapath for NUM_TAPS taps:
//     1. g       = round_sat(mu * e_del)           [G_W bits, G_FRAC frac bits]
//     2. dw_k    = round_sat(g * x_del_k)          [W_ACC_W bits, W_ACC_FRAC]
//     3. w_acc_k <= sat(w_acc_k + dw_k)            when update_en = 1
//     4. w_out_k = round_sat(w_acc_k >> EXTRA_W_FRAC) [DATA_W bits, FRAC_W]
//
//   When PIPELINED = 1:
//     - Stage 5 registers g = mu * e_del (shared across all 9 taps).
//     - Stage 6 registers all 9 dw_k = g * x_del_k.
//     - Optional EXTRA_DELAY stages delay (dw_k, update_en) beyond Stage 6.
//     - Weight accumulator registers update w_acc_k on posedge clk.
//     => Total feedback stages m3 = 2 + EXTRA_DELAY (m1 + m2 + m3 = D).
//   When PIPELINED = 0:
//     - g and dw_k are combinational.
//     - If EXTRA_DELAY = 0: pure LMS (D = 0).
//     - If EXTRA_DELAY > 0: delayed update by EXTRA_DELAY cycles (e.g. D = 1).
//
//   Important: x_del_vec must arrive aligned with g_stage:
//     - PIPELINED = 0: aligned with e_del
//     - PIPELINED = 1: aligned with e_del delayed by 1 cycle (the g register)
// =============================================================================
`timescale 1ns/1ps

module coefficient_update #(
    parameter integer DATA_W       = 16,
    parameter integer FRAC_W       = 13,
    parameter integer MU_W         = 16,
    parameter integer MU_FRAC      = 15,
    parameter integer EXTRA_W_FRAC = 8,
    parameter integer G_W          = 24,
    parameter integer G_FRAC       = 21,
    parameter integer NUM_TAPS     = 9,
    parameter integer CENTER_INIT  = 1,
    parameter integer INIT_VAL_INT = 0, // Override if non-zero (e.g. scaled Q1.15)
    parameter integer PIPELINED    = 1,
    parameter integer EXTRA_DELAY  = 0
) (
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          update_en,
    input  wire signed [MU_W-1:0]        mu_in,
    input  wire signed [DATA_W-1:0]      e_del,
    input  wire [NUM_TAPS*DATA_W-1:0]    x_del_vec,
    output wire [NUM_TAPS*DATA_W-1:0]    w_vec,
    output wire [NUM_TAPS*(DATA_W+EXTRA_W_FRAC)-1:0] w_acc_vec,
    output wire                          overflow
);

    localparam integer W_ACC_W    = DATA_W + EXTRA_W_FRAC;
    localparam integer W_ACC_FRAC = FRAC_W + EXTRA_W_FRAC;
    localparam integer G_PROD_W   = MU_W + DATA_W;
    localparam integer G_SHIFT    = (MU_FRAC + FRAC_W) - G_FRAC;
    localparam integer DW_PROD_W  = G_W + DATA_W;
    localparam integer DW_SHIFT   = (G_FRAC + FRAC_W) - W_ACC_FRAC;
    localparam integer W_SUM_W    = W_ACC_W + 1;

    // Default center-tap initialization: +1.0 in W_ACC_FRAC unless INIT_VAL_INT != 0.
    localparam signed [W_ACC_W-1:0] CENTER_W_INIT =
        (INIT_VAL_INT != 0) ? INIT_VAL_INT :
        (CENTER_INIT  != 0) ? ({{(W_ACC_W-1){1'b0}}, 1'b1} <<< W_ACC_FRAC) :
                              {W_ACC_W{1'b0}};

    // Bounds and rounding constants.
    localparam signed [G_PROD_W-1:0] G_MAX = {{(G_PROD_W-G_W+1){1'b0}}, {(G_W-1){1'b1}}};
    localparam signed [G_PROD_W-1:0] G_MIN = {{(G_PROD_W-G_W+1){1'b1}}, {(G_W-1){1'b0}}};
    localparam signed [G_PROD_W-1:0] G_RND = (G_SHIFT > 0) ? ({{(G_PROD_W-1){1'b0}}, 1'b1} <<< (G_SHIFT - 1)) : {G_PROD_W{1'b0}};

    localparam signed [DW_PROD_W-1:0] DW_MAX = {{(DW_PROD_W-W_ACC_W+1){1'b0}}, {(W_ACC_W-1){1'b1}}};
    localparam signed [DW_PROD_W-1:0] DW_MIN = {{(DW_PROD_W-W_ACC_W+1){1'b1}}, {(W_ACC_W-1){1'b0}}};
    localparam signed [DW_PROD_W-1:0] DW_RND = (DW_SHIFT > 0) ? ({{(DW_PROD_W-1){1'b0}}, 1'b1} <<< (DW_SHIFT - 1)) : {DW_PROD_W{1'b0}};

    localparam signed [W_SUM_W-1:0] WACC_MAX = {2'b00, {(W_ACC_W-1){1'b1}}};
    localparam signed [W_SUM_W-1:0] WACC_MIN = {2'b11, {(W_ACC_W-1){1'b0}}};

    localparam signed [W_ACC_W-1:0] WVIS_MAX = {{(EXTRA_W_FRAC+1){1'b0}}, {(DATA_W-1){1'b1}}};
    localparam signed [W_ACC_W-1:0] WVIS_MIN = {{(EXTRA_W_FRAC+1){1'b1}}, {(DATA_W-1){1'b0}}};
    localparam signed [W_ACC_W-1:0] WVIS_RND = (EXTRA_W_FRAC > 0) ? ({{(W_ACC_W-1){1'b0}}, 1'b1} <<< (EXTRA_W_FRAC - 1)) : {W_ACC_W{1'b0}};

    // -------------------------------------------------------------------------
    // Stage 5: Shared scalar product g = round_sat(mu * e_del)
    // -------------------------------------------------------------------------
    wire signed [G_PROD_W-1:0] g_prod_full;
    assign g_prod_full = $signed(mu_in) * $signed(e_del);

    reg signed [G_W-1:0] g_comb;
    reg                  g_ovf_comb;
    reg signed [G_PROD_W-1:0] g_shifted;

    always @(*) begin
        if (G_SHIFT > 0)
            g_shifted = (g_prod_full + G_RND) >>> G_SHIFT;
        else
            g_shifted = g_prod_full <<< (-G_SHIFT);

        if (g_shifted > G_MAX) begin
            g_comb     = G_MAX[G_W-1:0];
            g_ovf_comb = 1'b1;
        end else if (g_shifted < G_MIN) begin
            g_comb     = G_MIN[G_W-1:0];
            g_ovf_comb = 1'b1;
        end else begin
            g_comb     = g_shifted[G_W-1:0];
            g_ovf_comb = 1'b0;
        end
    end

    wire signed [G_W-1:0] g_stage;
    wire                  g_ovf_stage;
    wire                  en_after_g;

    generate
        if (PIPELINED != 0) begin : gen_g_reg
            reg signed [G_W-1:0] g_reg;
            reg                  g_ovf_reg;
            reg                  en_g_reg;
            always @(posedge clk) begin
                if (rst) begin
                    g_reg     <= {G_W{1'b0}};
                    g_ovf_reg <= 1'b0;
                    en_g_reg  <= 1'b0;
                end else begin
                    g_reg     <= g_comb;
                    g_ovf_reg <= g_ovf_comb;
                    en_g_reg  <= update_en;
                end
            end
            assign g_stage     = g_reg;
            assign g_ovf_stage = g_ovf_reg;
            assign en_after_g  = en_g_reg;
        end else begin : gen_g_comb
            assign g_stage     = g_comb;
            assign g_ovf_stage = g_ovf_comb;
            assign en_after_g  = update_en;
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 6: Nine parallel gradient multipliers dw_k = round_sat(g * x_del_k)
    // -------------------------------------------------------------------------
    wire [NUM_TAPS*W_ACC_W-1:0] dw_stage_vec;
    wire [NUM_TAPS-1:0]         dw_ovf_bits;
    wire                        en_after_dw;
    wire                        g_ovf_after_dw;

    genvar k;
    generate
        for (k = 0; k < NUM_TAPS; k = k + 1) begin : gen_grad
            wire signed [DATA_W-1:0]    x_tap = x_del_vec[k*DATA_W +: DATA_W];
            wire signed [DW_PROD_W-1:0] dw_full;
            reg  signed [DW_PROD_W-1:0] dw_shifted;
            reg  signed [W_ACC_W-1:0]   dw_comb;
            reg                         dw_ovf_comb;

            assign dw_full = $signed(g_stage) * $signed(x_tap);

            always @(*) begin
                if (DW_SHIFT > 0)
                    dw_shifted = (dw_full + DW_RND) >>> DW_SHIFT;
                else
                    dw_shifted = dw_full <<< (-DW_SHIFT);

                if (dw_shifted > DW_MAX) begin
                    dw_comb     = DW_MAX[W_ACC_W-1:0];
                    dw_ovf_comb = 1'b1;
                end else if (dw_shifted < DW_MIN) begin
                    dw_comb     = DW_MIN[W_ACC_W-1:0];
                    dw_ovf_comb = 1'b1;
                end else begin
                    dw_comb     = dw_shifted[W_ACC_W-1:0];
                    dw_ovf_comb = 1'b0;
                end
            end

            if (PIPELINED != 0) begin : gen_dw_reg
                reg signed [W_ACC_W-1:0] dw_reg;
                reg                      dw_ovf_reg;
                always @(posedge clk) begin
                    if (rst) begin
                        dw_reg     <= {W_ACC_W{1'b0}};
                        dw_ovf_reg <= 1'b0;
                    end else begin
                        dw_reg     <= dw_comb;
                        dw_ovf_reg <= dw_ovf_comb;
                    end
                end
                assign dw_stage_vec[k*W_ACC_W +: W_ACC_W] = dw_reg;
                assign dw_ovf_bits[k]                     = dw_ovf_reg;
            end else begin : gen_dw_comb
                assign dw_stage_vec[k*W_ACC_W +: W_ACC_W] = dw_comb;
                assign dw_ovf_bits[k]                     = dw_ovf_comb;
            end
        end

        if (PIPELINED != 0) begin : gen_en_dw_reg
            reg en_dw_reg;
            reg g_ovf_dw_reg;
            always @(posedge clk) begin
                if (rst) begin
                    en_dw_reg    <= 1'b0;
                    g_ovf_dw_reg <= 1'b0;
                end else begin
                    en_dw_reg    <= en_after_g;
                    g_ovf_dw_reg <= g_ovf_stage;
                end
            end
            assign en_after_dw    = en_dw_reg;
            assign g_ovf_after_dw = g_ovf_dw_reg;
        end else begin : gen_en_dw_comb
            assign en_after_dw    = en_after_g;
            assign g_ovf_after_dw = g_ovf_stage;
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Optional extra algorithmic adaptation delay stages (for D > D_pipe)
    // -------------------------------------------------------------------------
    wire [NUM_TAPS*W_ACC_W-1:0] dw_final_vec;
    wire                        en_final;
    wire                        pre_ovf_final;

    generate
        if (EXTRA_DELAY > 0) begin : gen_extra_delay
            reg [NUM_TAPS*W_ACC_W-1:0] dw_fifo [0:EXTRA_DELAY-1];
            reg                        en_fifo [0:EXTRA_DELAY-1];
            reg                        ov_fifo [0:EXTRA_DELAY-1];
            integer s;
            always @(posedge clk) begin
                if (rst) begin
                    for (s = 0; s < EXTRA_DELAY; s = s + 1) begin
                        dw_fifo[s] <= {(NUM_TAPS*W_ACC_W){1'b0}};
                        en_fifo[s] <= 1'b0;
                        ov_fifo[s] <= 1'b0;
                    end
                end else begin
                    dw_fifo[0] <= dw_stage_vec;
                    en_fifo[0] <= en_after_dw;
                    ov_fifo[0] <= g_ovf_after_dw | (|dw_ovf_bits);
                    for (s = 1; s < EXTRA_DELAY; s = s + 1) begin
                        dw_fifo[s] <= dw_fifo[s - 1];
                        en_fifo[s] <= en_fifo[s - 1];
                        ov_fifo[s] <= ov_fifo[s - 1];
                    end
                end
            end
            assign dw_final_vec  = dw_fifo[EXTRA_DELAY-1];
            assign en_final      = en_fifo[EXTRA_DELAY-1];
            assign pre_ovf_final = ov_fifo[EXTRA_DELAY-1];
        end else begin : gen_no_extra_delay
            assign dw_final_vec  = dw_stage_vec;
            assign en_final      = en_after_dw;
            assign pre_ovf_final = g_ovf_after_dw | (|dw_ovf_bits);
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Weight Accumulator Registers & Visible Tap Output Rounding
    // -------------------------------------------------------------------------
    reg  signed [W_ACC_W-1:0] w_acc_reg [0:NUM_TAPS-1];
    wire [NUM_TAPS-1:0]       w_ovf_bits;

    genvar t;
    generate
        for (t = 0; t < NUM_TAPS; t = t + 1) begin : gen_wacc
            wire signed [W_ACC_W-1:0] dw_tap = dw_final_vec[t*W_ACC_W +: W_ACC_W];
            wire signed [W_SUM_W-1:0] w_sum  = $signed({w_acc_reg[t][W_ACC_W-1], w_acc_reg[t]}) +
                                               $signed({dw_tap[W_ACC_W-1], dw_tap});
            reg signed [W_ACC_W-1:0]  w_next;
            reg                       w_ovf;

            always @(*) begin
                if (w_sum > WACC_MAX) begin
                    w_next = WACC_MAX[W_ACC_W-1:0];
                    w_ovf  = 1'b1;
                end else if (w_sum < WACC_MIN) begin
                    w_next = WACC_MIN[W_ACC_W-1:0];
                    w_ovf  = 1'b1;
                end else begin
                    w_next = w_sum[W_ACC_W-1:0];
                    w_ovf  = 1'b0;
                end
            end

            always @(posedge clk) begin
                if (rst) begin
                    if (t == (NUM_TAPS / 2))
                        w_acc_reg[t] <= CENTER_W_INIT;
                    else
                        w_acc_reg[t] <= {W_ACC_W{1'b0}};
                end else if (en_final) begin
                    w_acc_reg[t] <= w_next;
                end
            end

            assign w_ovf_bits[t] = en_final & w_ovf;
            assign w_acc_vec[t*W_ACC_W +: W_ACC_W] = w_acc_reg[t];

            // Extract FIR-visible DATA_W tap weight with explicit rounding & sat.
            // Sign-extend by 1 bit before adding rounding bias to prevent wrap at +max.
            if (EXTRA_W_FRAC > 0) begin : gen_w_round
                localparam signed [W_ACC_W:0] WVIS_MAX_E = {{(EXTRA_W_FRAC+2){1'b0}}, {(DATA_W-1){1'b1}}};
                localparam signed [W_ACC_W:0] WVIS_MIN_E = {{(EXTRA_W_FRAC+2){1'b1}}, {(DATA_W-1){1'b0}}};
                localparam signed [W_ACC_W:0] WVIS_RND_E = {{W_ACC_W{1'b0}}, 1'b1} <<< (EXTRA_W_FRAC - 1);
                wire signed [W_ACC_W-1:0] w_acc_curr = w_acc_reg[t];
                reg  signed [W_ACC_W:0]   w_r;
                reg  signed [DATA_W-1:0]  w_vis;
                always @(*) begin
                    w_r = ($signed({w_acc_curr[W_ACC_W-1], w_acc_curr}) + WVIS_RND_E) >>> EXTRA_W_FRAC;
                    if (w_r > WVIS_MAX_E)
                        w_vis = WVIS_MAX_E[DATA_W-1:0];
                    else if (w_r < WVIS_MIN_E)
                        w_vis = WVIS_MIN_E[DATA_W-1:0];
                    else
                        w_vis = w_r[DATA_W-1:0];
                end
                assign w_vec[t*DATA_W +: DATA_W] = w_vis;
            end else begin : gen_w_direct
                assign w_vec[t*DATA_W +: DATA_W] = w_acc_reg[t];
            end
        end
    endgenerate

    assign overflow = pre_ovf_final | (|w_ovf_bits);

endmodule
