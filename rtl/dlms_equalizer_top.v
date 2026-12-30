// =============================================================================
// Module: dlms_equalizer_top
// Description:
//   Synthesizable top-level wrapper for the 9-Tap Pipelined DLMS Adaptive
//   Equalizer. Defaults to the verified Phase 3 recommended architecture:
//     - 16-bit signed Q3.13 datapath (range [-4, +4), 0 saturations)
//     - 36-bit full-precision 9-tap MAC accumulator (4 guard bits)
//     - 24-bit extended weight accumulator (Q3.21 -> rounded Q3.13 FIR taps)
//     - Pipelined DLMS (m1=3, m2=1, m3=2 => L_out=3 cycles, D=6 cycles)
//   Provides clean external I/O including BPSK hard decision bit and sticky
//   overflow status flag (cleared by rst).
// =============================================================================
`timescale 1ns/1ps

module dlms_equalizer_top #(
    parameter integer DATA_W       = 16,
    parameter integer FRAC_W       = 13,
    parameter integer MU_W         = 16,
    parameter integer MU_FRAC      = 15,
    parameter integer EXTRA_W_FRAC = 8,
    parameter integer G_W          = 24,
    parameter integer G_FRAC       = 21,
    parameter integer NUM_TAPS     = 9,
    parameter integer GUARD_W      = 4,
    parameter integer CENTER_INIT  = 1,
    parameter integer INIT_VAL_INT = 0,
    parameter integer PIPELINED    = 1,
    parameter integer EXTRA_DELAY  = 0
) (
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          in_valid,
    input  wire                          train_en,
    input  wire                          dd_mode,
    input  wire signed [DATA_W-1:0]      x_in,
    input  wire signed [DATA_W-1:0]      d_in,
    input  wire signed [MU_W-1:0]        mu_in,
    output wire signed [DATA_W-1:0]      y_out,
    output wire                          y_valid,
    output wire                          s_hat_bit,
    output wire signed [DATA_W-1:0]      e_out,
    output wire                          e_valid,
    output wire [NUM_TAPS*DATA_W-1:0]    w_vec_out,
    output wire                          overflow_flag,
    output reg                           overflow_sticky
);

    wire mac_ovf, err_ovf, upd_ovf;
    wire [NUM_TAPS*(DATA_W+EXTRA_W_FRAC)-1:0] unused_w_acc;

    dlms_equalizer_9tap #(
        .DATA_W       (DATA_W),
        .FRAC_W       (FRAC_W),
        .MU_W         (MU_W),
        .MU_FRAC      (MU_FRAC),
        .EXTRA_W_FRAC (EXTRA_W_FRAC),
        .G_W          (G_W),
        .G_FRAC       (G_FRAC),
        .NUM_TAPS     (NUM_TAPS),
        .GUARD_W      (GUARD_W),
        .CENTER_INIT  (CENTER_INIT),
        .INIT_VAL_INT (INIT_VAL_INT),
        .PIPELINED    (PIPELINED),
        .EXTRA_DELAY  (EXTRA_DELAY)
    ) u_core (
        .clk           (clk),
        .rst           (rst),
        .in_valid      (in_valid),
        .train_en      (train_en),
        .dd_mode       (dd_mode),
        .x_in          (x_in),
        .d_in          (d_in),
        .mu_in         (mu_in),
        .y_out         (y_out),
        .y_valid       (y_valid),
        .e_out         (e_out),
        .e_valid       (e_valid),
        .w_vec_out     (w_vec_out),
        .w_acc_vec_out (unused_w_acc),
        .mac_overflow  (mac_ovf),
        .err_overflow  (err_ovf),
        .upd_overflow  (upd_ovf)
    );

    assign s_hat_bit     = ~y_out[DATA_W-1];
    assign overflow_flag = mac_ovf | err_ovf | upd_ovf;

    always @(posedge clk) begin
        if (rst)
            overflow_sticky <= 1'b0;
        else if (overflow_flag)
            overflow_sticky <= 1'b1;
    end

endmodule
