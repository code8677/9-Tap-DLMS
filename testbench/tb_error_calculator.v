`timescale 1ns/1ps

module tb_error_calculator;
    localparam integer DATA_W = 16;

    reg                      clk = 1'b0;
    reg                      rst = 1'b1;
    reg signed [DATA_W-1:0]  d_in = 16'sd0;
    reg signed [DATA_W-1:0]  y_in = 16'sd0;
    wire signed [DATA_W-1:0] e_comb, e_pipe;
    wire                     ovf_comb, ovf_pipe;

    integer errors = 0;
    integer checks = 0;

    error_calculator #(.DATA_W(DATA_W), .PIPELINED(0)) dut_comb (
        .clk(clk), .rst(rst), .d_in(d_in), .y_in(y_in), .e_out(e_comb), .overflow(ovf_comb)
    );
    error_calculator #(.DATA_W(DATA_W), .PIPELINED(1)) dut_pipe (
        .clk(clk), .rst(rst), .d_in(d_in), .y_in(y_in), .e_out(e_pipe), .overflow(ovf_pipe)
    );

    always #5 clk = ~clk;

    task run_vec;
        input signed [DATA_W-1:0] d_v, y_v, exp_e;
        input                     exp_ovf;
        begin
            @(negedge clk);
            d_in = d_v;
            y_in = y_v;
            #1;
            checks = checks + 1;
            if (e_comb !== exp_e || ovf_comb !== exp_ovf) begin
                $display("FAIL comb d=%0d y=%0d got=(%0d,%0b) exp=(%0d,%0b)", d_v, y_v, e_comb, ovf_comb, exp_e, exp_ovf);
                errors = errors + 1;
            end
            @(posedge clk); #1;
            checks = checks + 1;
            if (e_pipe !== exp_e || ovf_pipe !== exp_ovf) begin
                $display("FAIL pipe d=%0d y=%0d got=(%0d,%0b) exp=(%0d,%0b)", d_v, y_v, e_pipe, ovf_pipe, exp_e, exp_ovf);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst = 1'b0;

        run_vec(16'sd8192,  16'sd7373,   16'sd819,    1'b0); // 1.0 - 0.9 = +0.1
        run_vec(-16'sd8192, -16'sd3277, -16'sd4915,   1'b0); // -1.0 - (-0.4) = -0.6
        run_vec(16'sd32767, -16'sd32768, 16'sd32767,  1'b1); // +max overflow
        run_vec(-16'sd32768, 16'sd32767, -16'sd32768, 1'b1); // -min overflow
        run_vec(16'sd0,      16'sd0,     16'sd0,      1'b0);

        if (errors == 0)
            $display("PASS: tb_error_calculator (%0d/%0d checks passed)", checks, checks);
        else
            $display("FAIL: tb_error_calculator (%0d errors / %0d checks)", errors, checks);
        $finish;
    end
endmodule
