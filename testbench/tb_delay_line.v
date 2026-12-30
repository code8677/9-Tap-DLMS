`timescale 1ns/1ps

module tb_delay_line;
    localparam integer DATA_W   = 16;
    localparam integer NUM_TAPS = 9;

    reg                       clk = 1'b0;
    reg                       rst = 1'b1;
    reg                       in_valid = 1'b0;
    reg signed [DATA_W-1:0]   x_in = 16'sd0;
    wire [NUM_TAPS*DATA_W-1:0] taps_out;

    integer errors = 0;
    integer checks = 0;

    input_delay_line #(
        .DATA_W   (DATA_W),
        .NUM_TAPS (NUM_TAPS)
    ) dut (
        .clk      (clk),
        .rst      (rst),
        .in_valid (in_valid),
        .x_in     (x_in),
        .taps_out (taps_out)
    );

    always #5 clk = ~clk;

    task check_tap;
        input integer idx;
        input signed [DATA_W-1:0] expected;
        reg signed [DATA_W-1:0] got;
        begin
            got = $signed(taps_out[idx*DATA_W +: DATA_W]);
            checks = checks + 1;
            if (got !== expected) begin
                $display("FAIL tap[%0d]: got=%0d expected=%0d @ %0t", idx, got, expected, $time);
                errors = errors + 1;
            end
        end
    endtask

    integer n, k;
    initial begin
        // Test 1: Reset clears all taps.
        repeat (2) @(posedge clk);
        #1;
        for (k = 0; k < NUM_TAPS; k = k + 1) check_tap(k, 16'sd0);

        // Release reset and shift samples 10, 20, ..., 100.
        @(negedge clk);
        rst = 1'b0;
        for (n = 1; n <= 10; n = n + 1) begin
            @(negedge clk);
            in_valid = 1'b1;
            x_in     = n * 10;
            #1;
            check_tap(0, n * 10);
            for (k = 1; k < NUM_TAPS; k = k + 1) begin
                if (n - k >= 1) check_tap(k, (n - k) * 10);
                else            check_tap(k, 16'sd0);
            end
            @(posedge clk);
        end

        // Gap cycle with in_valid=0 must preserve stored history (taps 1..8).
        @(negedge clk);
        in_valid = 1'b0;
        x_in     = -999;
        @(posedge clk);
        #1;
        check_tap(1, 100);
        check_tap(2, 90);
        check_tap(8, 30);

        if (errors == 0)
            $display("PASS: tb_delay_line (%0d/%0d checks passed)", checks, checks);
        else
            $display("FAIL: tb_delay_line (%0d errors / %0d checks)", errors, checks);
        $finish;
    end
endmodule
