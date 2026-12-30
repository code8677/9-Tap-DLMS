`timescale 1ns/1ps

module tb_coefficient_update;
    localparam integer DATA_W       = 16;
    localparam integer FRAC_W       = 13;
    localparam integer MU_W         = 16;
    localparam integer MU_FRAC      = 15;
    localparam integer EXTRA_W_FRAC = 8;
    localparam integer G_W          = 24;
    localparam integer G_FRAC       = 21;
    localparam integer NUM_TAPS     = 9;
    localparam integer W_ACC_W      = DATA_W + EXTRA_W_FRAC;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg update_en = 1'b0;
    reg signed [MU_W-1:0] mu_in = 16'sd3277; // ~0.1 in Q1.15 (3277/32768 = 0.100006)
    reg signed [DATA_W-1:0] e_del = 16'sd0;
    reg [NUM_TAPS*DATA_W-1:0] x_del_vec = {(NUM_TAPS*DATA_W){1'b0}};
    wire [NUM_TAPS*DATA_W-1:0] w_vec;
    wire [NUM_TAPS*W_ACC_W-1:0] w_acc_vec;
    wire overflow;

    integer errors = 0;
    integer checks = 0;

    coefficient_update #(
        .DATA_W       (DATA_W),
        .FRAC_W       (FRAC_W),
        .MU_W         (MU_W),
        .MU_FRAC      (MU_FRAC),
        .EXTRA_W_FRAC (EXTRA_W_FRAC),
        .G_W          (G_W),
        .G_FRAC       (G_FRAC),
        .NUM_TAPS     (NUM_TAPS),
        .CENTER_INIT  (1),
        .PIPELINED    (0),
        .EXTRA_DELAY  (0)
    ) dut (
        .clk       (clk),
        .rst       (rst),
        .update_en (update_en),
        .mu_in     (mu_in),
        .e_del     (e_del),
        .x_del_vec (x_del_vec),
        .w_vec     (w_vec),
        .w_acc_vec (w_acc_vec),
        .overflow  (overflow)
    );

    always #5 clk = ~clk;

    // Exact hand-computed vector (Phase 1 n=4 step, Q3.13 + extW24):
    //   mu_q = 3277 (Q1.15), e_q = 819 (Q3.13, ~+0.1), x4_q = 7373 (Q3.13, ~+0.9)
    //   g_full = 3277 * 819 = 2683863 (frac = 28 -> shift 7 to G_FRAC=21)
    //   g_q = (2683863 + 64) >> 7 = 20968
    //   dw4_full = 20968 * 7373 = 154597064 (frac = 34 -> shift 13 to W_ACC_FRAC=21)
    //   dw4_q = (154597064 + 4096) >> 13 = 18872
    //   w4_acc_init = 8192 << 8 = 2097152 -> w4_acc_next = 2116024
    //   w4_vis_next = (2116024 + 128) >> 8 = 8266 (~1.00903, matching Phase 1 = 1.0090!)
    //   x0_q = -1638 (~-0.2): dw0_full = 20968 * -1638 = -34345584
    //   dw0_q = (-34345584 + 4096) >> 13 = -4193 -> w0_vis = (-4193 + 128) >> 8 = -16 (~-0.00195)
    initial begin
        repeat (2) @(posedge clk);
        #1;
        checks = checks + 1;
        if ($signed(w_vec[4*DATA_W +: DATA_W]) !== 16'sd8192 || $signed(w_vec[0 +: DATA_W]) !== 16'sd0) begin
            $display("FAIL reset init: w4=%0d w0=%0d", $signed(w_vec[4*DATA_W +: DATA_W]), $signed(w_vec[0 +: DATA_W]));
            errors = errors + 1;
        end

        @(negedge clk);
        rst       = 1'b0;
        update_en = 1'b1;
        e_del     = 16'sd819;
        x_del_vec[0*DATA_W +: DATA_W] = -16'sd1638;
        x_del_vec[4*DATA_W +: DATA_W] = 16'sd7373;
        @(posedge clk); #1;

        checks = checks + 1;
        if ($signed(w_acc_vec[4*W_ACC_W +: W_ACC_W]) !== 24'sd2116024 ||
            $signed(w_vec[4*DATA_W +: DATA_W]) !== 16'sd8266) begin
            $display("FAIL tap4 update: w_acc=%0d w_vis=%0d (exp 2116024, 8266)",
                     $signed(w_acc_vec[4*W_ACC_W +: W_ACC_W]), $signed(w_vec[4*DATA_W +: DATA_W]));
            errors = errors + 1;
        end

        checks = checks + 1;
        if ($signed(w_acc_vec[0 +: W_ACC_W]) !== -24'sd4193 ||
            $signed(w_vec[0 +: DATA_W]) !== -16'sd16) begin
            $display("FAIL tap0 update: w_acc=%0d w_vis=%0d (exp -4193, -16)",
                     $signed(w_acc_vec[0 +: W_ACC_W]), $signed(w_vec[0 +: DATA_W]));
            errors = errors + 1;
        end

        // update_en=0 must hold weights unchanged.
        @(negedge clk);
        update_en = 1'b0;
        e_del     = 16'sd20000;
        @(posedge clk); #1;
        checks = checks + 1;
        if ($signed(w_acc_vec[4*W_ACC_W +: W_ACC_W]) !== 24'sd2116024 || overflow !== 1'b0) begin
            $display("FAIL hold check: w_acc=%0d ovf=%0b", $signed(w_acc_vec[4*W_ACC_W +: W_ACC_W]), overflow);
            errors = errors + 1;
        end

        if (errors == 0)
            $display("PASS: tb_coefficient_update (%0d/%0d checks passed)", checks, checks);
        else
            $display("FAIL: tb_coefficient_update (%0d errors / %0d checks)", errors, checks);
        $finish;
    end
endmodule
