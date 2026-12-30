// =============================================================================
// Module: dlms_equalizer_9tap
// Description:
//   Complete integrated 9-tap (parameterized) LMS/DLMS adaptive equalizer core.
//   Supports two architectural modes controlled by PIPELINED and EXTRA_DELAY:
//     - PIPELINED = 0, EXTRA_DELAY = 0 : Conventional LMS (L_out=0, D=0)
//     - PIPELINED = 0, EXTRA_DELAY = 1 : Basic delayed LMS (L_out=0, D=1)
//     - PIPELINED = 1, EXTRA_DELAY = 0 : Pipelined DLMS    (L_out=3, D=6)
//     - PIPELINED = 1, EXTRA_DELAY = K : Pipelined DLMS    (L_out=3, D=6+K)
//
//   Algorithm implemented (canonical Long, Ling & Proakis, 1989):
//     y(n)   = sum_{k=0}^{NUM_TAPS-1} w_k(n) * x(n - k)
//     e(n)   = d(n) - y(n)
//     w_k(n+1) = w_k(n) + mu * e(n - D) * x(n - D - k)
// =============================================================================
`timescale 1ns/1ps

module dlms_equalizer_9tap #(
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
    output wire signed [DATA_W-1:0]      e_out,
    output wire                          e_valid,
    output wire [NUM_TAPS*DATA_W-1:0]    w_vec_out,
    output wire [NUM_TAPS*(DATA_W+EXTRA_W_FRAC)-1:0] w_acc_vec_out,
    output wire                          mac_overflow,
    output wire                          err_overflow,
    output wire                          upd_overflow
);

    localparam signed [DATA_W-1:0] POS_ONE = ({{(DATA_W-1){1'b0}}, 1'b1} <<< FRAC_W);
    localparam signed [DATA_W-1:0] NEG_ONE = -POS_ONE;

    // Internal interconnect buses.
    wire [NUM_TAPS*DATA_W-1:0] x_taps;
    wire [NUM_TAPS*DATA_W-1:0] w_vec;
    wire                       use_dd_at_y;
    wire                       err_update_en;
    wire signed [DATA_W-1:0]   d_aligned;
    wire signed [DATA_W-1:0]   d_effective;
    wire [NUM_TAPS*DATA_W-1:0] x_aligned_upd;

    // -------------------------------------------------------------------------
    // Control & Valid Alignment
    // -------------------------------------------------------------------------
    dlms_controller #(
        .PIPELINED (PIPELINED)
    ) u_ctrl (
        .clk           (clk),
        .rst           (rst),
        .in_valid      (in_valid),
        .train_en      (train_en),
        .dd_mode       (dd_mode),
        .y_valid       (y_valid),
        .use_dd_at_y   (use_dd_at_y),
        .e_valid       (e_valid),
        .err_update_en (err_update_en)
    );

    // -------------------------------------------------------------------------
    // Input Delay Line (x(n) .. x(n-8))
    // -------------------------------------------------------------------------
    input_delay_line #(
        .DATA_W   (DATA_W),
        .NUM_TAPS (NUM_TAPS)
    ) u_delay_line (
        .clk      (clk),
        .rst      (rst),
        .in_valid (in_valid),
        .x_in     (x_in),
        .taps_out (x_taps)
    );

    // -------------------------------------------------------------------------
    // Desired-signal & tap-vector alignment FIFOs matching pipeline cutset
    //   PIPELINED = 1: d delayed by m1=3 to meet y(n);
    //                  x delayed by m1+m2+1=5 to meet g_reg = mu*e(n).
    // -------------------------------------------------------------------------
    generate
        if (PIPELINED != 0) begin : gen_align_pipe
            reg signed [DATA_W-1:0]   d_fifo [0:2];
            reg [NUM_TAPS*DATA_W-1:0] x_fifo [0:4];
            integer i;
            always @(posedge clk) begin
                if (rst) begin
                    for (i = 0; i < 3; i = i + 1) d_fifo[i] <= {DATA_W{1'b0}};
                    for (i = 0; i < 5; i = i + 1) x_fifo[i] <= {(NUM_TAPS*DATA_W){1'b0}};
                end else begin
                    d_fifo[0] <= d_in;
                    d_fifo[1] <= d_fifo[0];
                    d_fifo[2] <= d_fifo[1];

                    x_fifo[0] <= x_taps;
                    x_fifo[1] <= x_fifo[0];
                    x_fifo[2] <= x_fifo[1];
                    x_fifo[3] <= x_fifo[2];
                    x_fifo[4] <= x_fifo[3];
                end
            end
            assign d_aligned     = d_fifo[2];
            assign x_aligned_upd = x_fifo[4];
        end else begin : gen_align_comb
            assign d_aligned     = d_in;
            assign x_aligned_upd = x_taps;
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 9-Tap Adaptive FIR MAC Unit
    // -------------------------------------------------------------------------
    mac_unit #(
        .DATA_W    (DATA_W),
        .FRAC_W    (FRAC_W),
        .NUM_TAPS  (NUM_TAPS),
        .GUARD_W   (GUARD_W),
        .PIPELINED (PIPELINED)
    ) u_mac (
        .clk      (clk),
        .rst      (rst),
        .x_vec    (x_taps),
        .w_vec    (w_vec),
        .y_out    (y_out),
        .overflow (mac_overflow)
    );

    // Optional decision-directed target when dd_mode=1 and train_en=0.
    assign d_effective = use_dd_at_y ? (y_out[DATA_W-1] ? NEG_ONE : POS_ONE) : d_aligned;

    // -------------------------------------------------------------------------
    // Error Calculation Unit: e = sat(d - y)
    // -------------------------------------------------------------------------
    error_calculator #(
        .DATA_W    (DATA_W),
        .PIPELINED (PIPELINED)
    ) u_err (
        .clk      (clk),
        .rst      (rst),
        .d_in     (d_effective),
        .y_in     (y_out),
        .e_out    (e_out),
        .overflow (err_overflow)
    );

    // -------------------------------------------------------------------------
    // Delayed Coefficient Update Unit
    // -------------------------------------------------------------------------
    coefficient_update #(
        .DATA_W       (DATA_W),
        .FRAC_W       (FRAC_W),
        .MU_W         (MU_W),
        .MU_FRAC      (MU_FRAC),
        .EXTRA_W_FRAC (EXTRA_W_FRAC),
        .G_W          (G_W),
        .G_FRAC       (G_FRAC),
        .NUM_TAPS     (NUM_TAPS),
        .CENTER_INIT  (CENTER_INIT),
        .INIT_VAL_INT (INIT_VAL_INT),
        .PIPELINED    (PIPELINED),
        .EXTRA_DELAY  (EXTRA_DELAY)
    ) u_upd (
        .clk       (clk),
        .rst       (rst),
        .update_en (err_update_en),
        .mu_in     (mu_in),
        .e_del     (e_out),
        .x_del_vec (x_aligned_upd),
        .w_vec     (w_vec),
        .w_acc_vec (w_acc_vec_out),
        .overflow  (upd_overflow)
    );

    assign w_vec_out = w_vec;

endmodule
