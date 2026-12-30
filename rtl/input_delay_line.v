// =============================================================================
// Module: input_delay_line
// Description:
//   Parameterizable N-tap tapped delay line for the adaptive FIR equalizer.
//   Outputs a packed bus where tap k resides at taps_out[k*DATA_W +: DATA_W]:
//     - tap 0 = current input sample x_in (combinational pass-through)
//     - tap k = sample delayed by k valid input beats (k = 1..NUM_TAPS-1)
//   Shifts only when in_valid is asserted so gaps between samples do not corrupt
//   the signal history.
// =============================================================================
`timescale 1ns/1ps

module input_delay_line #(
    parameter integer DATA_W   = 16,
    parameter integer NUM_TAPS = 9
) (
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          in_valid,
    input  wire signed [DATA_W-1:0]      x_in,
    output wire [NUM_TAPS*DATA_W-1:0]    taps_out
);

    reg signed [DATA_W-1:0] delay_regs [0:NUM_TAPS-2];
    integer i;

    // Register update: shift on valid input only.
    always @(posedge clk) begin
        if (rst) begin
            for (i = 0; i < NUM_TAPS - 1; i = i + 1) begin
                delay_regs[i] <= {DATA_W{1'b0}};
            end
        end else if (in_valid) begin
            delay_regs[0] <= x_in;
            for (i = 1; i < NUM_TAPS - 1; i = i + 1) begin
                delay_regs[i] <= delay_regs[i - 1];
            end
        end
    end

    // Packed output bus: tap 0 = x(n), tap k = x(n - k).
    assign taps_out[0 +: DATA_W] = x_in;

    genvar k;
    generate
        for (k = 1; k < NUM_TAPS; k = k + 1) begin : gen_taps
            assign taps_out[k*DATA_W +: DATA_W] = delay_regs[k - 1];
        end
    endgenerate

endmodule
