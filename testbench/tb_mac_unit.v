`timescale 1ns/1ps

module tb_mac_unit;
    localparam integer DATA_W   = 16;
    localparam integer FRAC_W   = 13;
    localparam integer NUM_TAPS = 9;

    reg                        clk = 1'b0;
    reg                        rst = 1'b1;
    reg [NUM_TAPS*DATA_W-1:0]  x_vec = {(NUM_TAPS*DATA_W){1'b0}};
    reg [NUM_TAPS*DATA_W-1:0]  w_vec = {(NUM_TAPS*DATA_W){1'b0}};

    wire signed [DATA_W-1:0] y_comb, y_pipe;
    wire                     ovf_comb, ovf_pipe;

    integer errors = 0;
    integer checks = 0;

    mac_unit #(.DATA_W(DATA_W), .FRAC_W(FRAC_W), .NUM_TAPS(NUM_TAPS), .PIPELINED(0)) dut_comb (
        .clk(clk), .rst(rst), .x_vec(x_vec), .w_vec(w_vec), .y_out(y_comb), .overflow(ovf_comb)
    );
    mac_unit #(.DATA_W(DATA_W), .FRAC_W(FRAC_W), .NUM_TAPS(NUM_TAPS), .PIPELINED(1)) dut_pipe (
        .clk(clk), .rst(rst), .x_vec(x_vec), .w_vec(w_vec), .y_out(y_pipe), .overflow(ovf_pipe)
    );

    always #5 clk = ~clk;

    task check_val;
        input signed [DATA_W-1:0] got;
        input signed [DATA_W-1:0] exp_val;
        input                     got_ovf;
        input                     exp_ovf;
        input [127:0]             label;
        begin
            checks = checks + 1;
            if (got !== exp_val || got_ovf !== exp_ovf) begin
                $display("FAIL %0s: got=(%0d,ovf=%0b) exp=(%0d,ovf=%0b)", label, got, got_ovf, exp_val, exp_ovf);
                errors = errors + 1;
            end
        end
    endtask

    integer k;
    reg signed [DATA_W-1:0] tv_x [0:8];
    reg signed [DATA_W-1:0] tv_w [0:8];
    initial begin
        repeat (2) @(posedge clk);
        #1;
        check_val(y_pipe, 16'sd0, ovf_pipe, 1'b0, "reset_pipe");

        @(negedge clk);
        rst = 1'b0;

        // Case 1: Center tap identity 1.0 * 0.9 (Q3.13: 8192 * 7373 = 60399616 -> round>>13 = 7373)
        for (k = 0; k < 9; k = k + 1) begin
            x_vec[k*DATA_W +: DATA_W] = 16'sd0;
            w_vec[k*DATA_W +: DATA_W] = 16'sd0;
        end
        x_vec[4*DATA_W +: DATA_W] = 16'sd7373;
        w_vec[4*DATA_W +: DATA_W] = 16'sd8192;
        #1;
        check_val(y_comb, 16'sd7373, ovf_comb, 1'b0, "comb_center");
        repeat (3) @(posedge clk); #1;
        check_val(y_pipe, 16'sd7373, ovf_pipe, 1'b0, "pipe_center");

        // Case 2: All 9 taps +1.0 * +1.0 = +9.0 -> saturates to +32767 (Q3.13 max)
        @(negedge clk);
        for (k = 0; k < 9; k = k + 1) begin
            x_vec[k*DATA_W +: DATA_W] = 16'sd8192;
            w_vec[k*DATA_W +: DATA_W] = 16'sd8192;
        end
        #1;
        check_val(y_comb, 16'sd32767, ovf_comb, 1'b1, "comb_pos_sat");
        repeat (3) @(posedge clk); #1;
        check_val(y_pipe, 16'sd32767, ovf_pipe, 1'b1, "pipe_pos_sat");

        // Case 3: Negative saturation: all 9 taps +1.0 * -1.0 = -9.0 -> -32768
        @(negedge clk);
        for (k = 0; k < 9; k = k + 1) begin
            x_vec[k*DATA_W +: DATA_W] = -16'sd8192;
            w_vec[k*DATA_W +: DATA_W] = 16'sd8192;
        end
        #1;
        check_val(y_comb, -16'sd32768, ovf_comb, 1'b1, "comb_neg_sat");
        repeat (3) @(posedge clk); #1;
        check_val(y_pipe, -16'sd32768, ovf_pipe, 1'b1, "pipe_neg_sat");

        // Case 4: Mixed signed vector verified directly against integer arithmetic:
        // sum(k=0..8) tv_w[k]*tv_x[k]
        tv_x[0]=-1638; tv_x[1]=9830; tv_x[2]=5734; tv_x[3]=-3277; tv_x[4]=7373;
        tv_x[5]=-4096; tv_x[6]=2458; tv_x[7]=-819; tv_x[8]=1229;
        tv_w[0]=100;   tv_w[1]=-250; tv_w[2]=400;  tv_w[3]=-150;  tv_w[4]=9096;
        tv_w[5]=-5048; tv_w[6]=-200; tv_w[7]=780;  tv_w[8]=30;
        @(negedge clk);
        for (k = 0; k < 9; k = k + 1) begin
            x_vec[k*DATA_W +: DATA_W] = tv_x[k];
            w_vec[k*DATA_W +: DATA_W] = tv_w[k];
        end
        #1;
        // Expected computed in exact integer math:
        // acc = (-163800 - 2457500 + 2293600 + 491550 + 67064808 + 20676608 - 491600 - 638820 + 36870)
        //     = 86811716 -> (86811716 + 4096) >>> 13 = 10597
        check_val(y_comb, 16'sd10597, ovf_comb, 1'b0, "comb_mixed");
        repeat (3) @(posedge clk); #1;
        check_val(y_pipe, 16'sd10597, ovf_pipe, 1'b0, "pipe_mixed");

        if (errors == 0)
            $display("PASS: tb_mac_unit (%0d/%0d checks passed)", checks, checks);
        else
            $display("FAIL: tb_mac_unit (%0d errors / %0d checks)", errors, checks);
        $finish;
    end
endmodule
