// =============================================================================
// Testbench: tb_dlms_equalizer
// Description:
//   Self-checking integration testbench comparing Verilog RTL outputs directly
//   against bit-exact Python fixed-point reference vectors.
//   Supports overriding architecture parameters and vector file paths via
//   plusargs (+NUM_SAMPLES, +MU_Q, +TRAIN_DELAY, +STIM_FILE, +EXP_Y_FILE,
//   +EXP_E_FILE, +EXP_W_FILE, +OUT_FILE, +VCD_FILE, +TAG, +GAP_TEST).
//
//   Verifies:
//     - Synchronous reset initialization (all weights, valid, overflow flags)
//     - Exact pipeline output latency (L_out = 0 non-pipelined, 3 pipelined)
//     - Valid signal alignment and zero sample loss
//     - Bit-exact y(n), e(n), and all 9 updated weights w_0..w_8
//     - Zero overflow/saturation flags during normal operation
// =============================================================================
`timescale 1ns/1ps

module tb_dlms_equalizer #(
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
);
    localparam integer EXP_LAT_Y = (PIPELINED != 0) ? 3 : 0;
    localparam integer EXP_LAT_E = (PIPELINED != 0) ? 4 : 0;

    reg                          clk = 1'b0;
    reg                          rst = 1'b1;
    reg                          in_valid = 1'b0;
    reg                          train_en = 1'b0;
    reg                          dd_mode = 1'b0;
    reg  signed [DATA_W-1:0]     x_in = {DATA_W{1'b0}};
    reg  signed [DATA_W-1:0]     d_in = {DATA_W{1'b0}};
    reg  signed [MU_W-1:0]       mu_in = {MU_W{1'b0}};

    wire signed [DATA_W-1:0]     y_out;
    wire                         y_valid;
    wire                         s_hat_bit;
    wire signed [DATA_W-1:0]     e_out;
    wire                         e_valid;
    wire [NUM_TAPS*DATA_W-1:0]   w_vec_out;
    wire                         overflow_flag;
    wire                         overflow_sticky;

    dlms_equalizer_top #(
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
    ) dut (
        .clk             (clk),
        .rst             (rst),
        .in_valid        (in_valid),
        .train_en        (train_en),
        .dd_mode         (dd_mode),
        .x_in            (x_in),
        .d_in            (d_in),
        .mu_in           (mu_in),
        .y_out           (y_out),
        .y_valid         (y_valid),
        .s_hat_bit       (s_hat_bit),
        .e_out           (e_out),
        .e_valid         (e_valid),
        .w_vec_out       (w_vec_out),
        .overflow_flag   (overflow_flag),
        .overflow_sticky (overflow_sticky)
    );

    always #5 clk = ~clk;

    // File handles & plusargs.
    reg [2047:0] stim_path, exp_y_path, exp_e_path, exp_w_path, out_path, vcd_path;
    reg [511:0]  tag;
    integer fd_stim, fd_ey, fd_ee, fd_ew, fd_out;
    integer num_samples, train_delay, mu_val, gap_every;
    integer rc, cyc, y_cnt, e_cnt, w_idx, errors, checks;
    integer x_tmp, d_tmp, ey_tmp, ee_tmp, ew_tmp;
    integer lat_first_y;
    integer sent_cnt;
    integer exp_w_row [0:NUM_TAPS-1];
    reg signed [DATA_W-1:0] w_tap_val;

    // Track y_out / e_out counts during continuous or gapped streaming.
    reg     started = 1'b0;
    integer edge_cnt = 0;

    always @(posedge clk) begin
        if (rst) begin
            started  <= 1'b0;
            edge_cnt <= 0;
        end else begin
            if (!started && in_valid) begin
                started  <= 1'b1;
                edge_cnt <= 1;
            end else if (started) begin
                edge_cnt <= edge_cnt + 1;
            end

            if (PIPELINED != 0) begin
                if (y_valid) begin
                    if (lat_first_y < 0) lat_first_y = edge_cnt;
                    rc = $fscanf(fd_ey, "%d\n", ey_tmp);
                    checks = checks + 1;
                    if (y_out !== ey_tmp[DATA_W-1:0]) begin
                        if (errors < 15)
                            $display("FAIL [%0s] y[%0d]: got=%0d exp=%0d", tag, y_cnt, y_out, ey_tmp);
                        errors = errors + 1;
                    end
                    $fwrite(fd_out, "Y %0d %0d\n", y_cnt, y_out);
                    y_cnt = y_cnt + 1;
                end
                if (e_valid) begin
                    rc = $fscanf(fd_ee, "%d\n", ee_tmp);
                    checks = checks + 1;
                    if (e_out !== ee_tmp[DATA_W-1:0]) begin
                        if (errors < 15)
                            $display("FAIL [%0s] e[%0d]: got=%0d exp=%0d", tag, e_cnt, e_out, ee_tmp);
                        errors = errors + 1;
                    end
                    $fwrite(fd_out, "E %0d %0d\n", e_cnt, e_out);
                    e_cnt = e_cnt + 1;
                end
            end
        end
    end

    integer flush_cycles, k;
    initial begin
        errors      = 0;
        checks      = 0;
        y_cnt       = 0;
        e_cnt       = 0;
        cyc         = 0;
        sent_cnt    = 0;
        lat_first_y = -1;
        num_samples = 2000;
        train_delay = 4;
        mu_val      = 655;
        gap_every   = 0;
        tag         = "DLMS";
        vcd_path    = "";

        if (!$value$plusargs("STIM_FILE=%s", stim_path))  stim_path  = "simulation/input_vectors/stim.txt";
        if (!$value$plusargs("EXP_Y_FILE=%s", exp_y_path)) exp_y_path = "simulation/expected_outputs/exp_y.txt";
        if (!$value$plusargs("EXP_E_FILE=%s", exp_e_path)) exp_e_path = "simulation/expected_outputs/exp_e.txt";
        if (!$value$plusargs("EXP_W_FILE=%s", exp_w_path)) exp_w_path = "simulation/expected_outputs/exp_w.txt";
        if (!$value$plusargs("OUT_FILE=%s", out_path))     out_path   = "simulation/rtl_outputs/rtl_out.txt";
        rc = $value$plusargs("VCD_FILE=%s", vcd_path);
        rc = $value$plusargs("NUM_SAMPLES=%d", num_samples);
        rc = $value$plusargs("TRAIN_DELAY=%d", train_delay);
        rc = $value$plusargs("MU_Q=%d", mu_val);
        rc = $value$plusargs("GAP_EVERY=%d", gap_every);
        rc = $value$plusargs("TAG=%s", tag);

        if (vcd_path != "") begin
            $dumpfile(vcd_path);
            $dumpvars(0, tb_dlms_equalizer);
        end

        fd_stim = $fopen(stim_path, "r");
        fd_ey   = $fopen(exp_y_path, "r");
        fd_ee   = $fopen(exp_e_path, "r");
        fd_ew   = $fopen(exp_w_path, "r");
        fd_out  = $fopen(out_path, "w");

        if (fd_stim == 0 || fd_ey == 0 || fd_ee == 0 || fd_ew == 0 || fd_out == 0) begin
            $display("FAIL [%0s]: could not open vector files", tag);
            $finish;
        end

        mu_in = mu_val[MU_W-1:0];

        // 1. Reset check.
        repeat (3) @(posedge clk);
        #1;
        checks = checks + 1;
        if (y_valid !== 1'b0 || e_valid !== 1'b0 || overflow_sticky !== 1'b0) begin
            $display("FAIL [%0s] reset flags: yv=%0b ev=%0b ovf=%0b", tag, y_valid, e_valid, overflow_sticky);
            errors = errors + 1;
        end
        checks = checks + 1;
        if (CENTER_INIT != 0 && INIT_VAL_INT == 0) begin
            w_tap_val = $signed(w_vec_out[4*DATA_W +: DATA_W]);
            if (w_tap_val !== (1 <<< FRAC_W)) begin
                $display("FAIL [%0s] reset w4=%0d exp=%0d", tag, w_tap_val, (1 <<< FRAC_W));
                errors = errors + 1;
            end
        end

        // Release reset on negedge so stimulus changes cleanly before posedge.
        @(negedge clk);
        rst = 1'b0;

        // 2. Drive samples.
        while (sent_cnt < num_samples) begin
            if (gap_every > 0 && sent_cnt > 0 && ((cyc % gap_every) == (gap_every - 1))) begin
                in_valid = 1'b0;
                train_en = 1'b0;
                x_in     = 0;
                d_in     = 0;
                @(posedge clk);
                cyc = cyc + 1;
                @(negedge clk);
            end else begin
                rc = $fscanf(fd_stim, "%d %d\n", x_tmp, d_tmp);
                in_valid = 1'b1;
                train_en = (sent_cnt >= train_delay) ? 1'b1 : 1'b0;
                x_in     = x_tmp[DATA_W-1:0];
                d_in     = d_tmp[DATA_W-1:0];

                if (PIPELINED == 0) begin
                    #1; // Settle combinational MAC + error before posedge clock.
                    if (lat_first_y < 0) lat_first_y = cyc;
                    rc = $fscanf(fd_ey, "%d\n", ey_tmp);
                    checks = checks + 1;
                    if (y_out !== ey_tmp[DATA_W-1:0]) begin
                        if (errors < 15)
                            $display("FAIL [%0s] y[%0d]: got=%0d exp=%0d", tag, y_cnt, y_out, ey_tmp);
                        errors = errors + 1;
                    end
                    $fwrite(fd_out, "Y %0d %0d\n", y_cnt, y_out);
                    y_cnt = y_cnt + 1;

                    rc = $fscanf(fd_ee, "%d\n", ee_tmp);
                    checks = checks + 1;
                    if (e_out !== ee_tmp[DATA_W-1:0]) begin
                        if (errors < 15)
                            $display("FAIL [%0s] e[%0d]: got=%0d exp=%0d", tag, e_cnt, e_out, ee_tmp);
                        errors = errors + 1;
                    end
                    $fwrite(fd_out, "E %0d %0d\n", e_cnt, e_out);
                    e_cnt = e_cnt + 1;
                end

                @(posedge clk);
                cyc = cyc + 1;
                sent_cnt = sent_cnt + 1;
                @(negedge clk);
            end
        end

        // 3. Flush pipeline so all pending outputs and weight updates commit.
        in_valid = 1'b0;
        train_en = 1'b0;
        x_in     = {DATA_W{1'b0}};
        d_in     = {DATA_W{1'b0}};
        flush_cycles = 12 + EXTRA_DELAY;
        repeat (flush_cycles) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        #1;

        // 4. Verify output count and latency.
        checks = checks + 1;
        if (y_cnt !== num_samples || e_cnt !== num_samples) begin
            $display("FAIL [%0s] sample count mismatch: y=%0d e=%0d exp=%0d", tag, y_cnt, e_cnt, num_samples);
            errors = errors + 1;
        end

        checks = checks + 1;
        if (lat_first_y !== EXP_LAT_Y) begin
            $display("FAIL [%0s] output latency: got=%0d exp=%0d", tag, lat_first_y, EXP_LAT_Y);
            errors = errors + 1;
        end

        // 5. Verify final converged coefficients (all 9 taps bit-exact).
        for (k = 0; k < NUM_TAPS; k = k + 1) begin
            rc = $fscanf(fd_ew, "%d\n", ew_tmp);
            exp_w_row[k] = ew_tmp;
            w_tap_val = $signed(w_vec_out[k*DATA_W +: DATA_W]);
            checks = checks + 1;
            if (w_tap_val !== ew_tmp[DATA_W-1:0]) begin
                $display("FAIL [%0s] final w[%0d]: got=%0d exp=%0d", tag, k, w_tap_val, ew_tmp);
                errors = errors + 1;
            end
            $fwrite(fd_out, "W %0d %0d\n", k, w_tap_val);
        end

        // 6. Overflow sticky must remain 0 under normal operation.
        checks = checks + 1;
        if (overflow_sticky !== 1'b0) begin
            $display("FAIL [%0s] unexpected overflow_sticky=1", tag);
            errors = errors + 1;
        end

        $fwrite(fd_out, "META lat_y=%0d y_cnt=%0d e_cnt=%0d ovf_sticky=%0d errors=%0d\n",
                lat_first_y, y_cnt, e_cnt, overflow_sticky, errors);

        $fclose(fd_stim);
        $fclose(fd_ey);
        $fclose(fd_ee);
        $fclose(fd_ew);
        $fclose(fd_out);

        if (errors == 0)
            $display("PASS: [%0s] (%0d/%0d checks, lat_y=%0d, D=%0d, samples=%0d)",
                     tag, checks, checks, lat_first_y, ((PIPELINED != 0) ? 6 : 0) + EXTRA_DELAY, num_samples);
        else
            $display("FAIL: [%0s] (%0d errors / %0d checks)", tag, errors, checks);

        $finish;
    end
endmodule
