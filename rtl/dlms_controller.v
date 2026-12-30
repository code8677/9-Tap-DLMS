// =============================================================================
// Module: dlms_controller
// Description:
//   Synchronizes valid, training-enable, and optional decision-directed flags
//   across the MAC, error calculation, and coefficient-update pipeline stages.
//
//   Pipeline timing contract:
//     PIPELINED = 0: m1 = 0, m2 = 0 (y_valid = in_valid, e_valid = in_valid)
//     PIPELINED = 1: m1 = 3, m2 = 1 (y_valid = z^-3,     e_valid = z^-4)
//   The coefficient_update module internally handles m3 and EXTRA_DELAY.
// =============================================================================
`timescale 1ns/1ps

module dlms_controller #(
    parameter integer PIPELINED = 1
) (
    input  wire clk,
    input  wire rst,
    input  wire in_valid,
    input  wire train_en,
    input  wire dd_mode,
    output wire y_valid,
    output wire use_dd_at_y,
    output wire e_valid,
    output wire err_update_en
);

    wire dd_req = in_valid & (~train_en) & dd_mode;
    wire tr_req = in_valid & train_en;
    wire upd_req = tr_req | dd_req;

    generate
        if (PIPELINED != 0) begin : gen_pipe_ctrl
            // Stage 1..3: MAC pipeline (m1 = 3)
            reg [2:0] v_mac;
            reg [2:0] tr_mac;
            reg [2:0] dd_mac;
            // Stage 4: Error pipeline (m2 = 1)
            reg       v_err;
            reg       upd_err;

            always @(posedge clk) begin
                if (rst) begin
                    v_mac   <= 3'b000;
                    tr_mac  <= 3'b000;
                    dd_mac  <= 3'b000;
                    v_err   <= 1'b0;
                    upd_err <= 1'b0;
                end else begin
                    v_mac   <= {v_mac[1:0], in_valid};
                    tr_mac  <= {tr_mac[1:0], tr_req};
                    dd_mac  <= {dd_mac[1:0], dd_req};
                    v_err   <= v_mac[2];
                    upd_err <= tr_mac[2] | dd_mac[2];
                end
            end

            assign y_valid       = v_mac[2];
            assign use_dd_at_y   = dd_mac[2];
            assign e_valid       = v_err;
            assign err_update_en = upd_err;
        end else begin : gen_comb_ctrl
            assign y_valid       = in_valid;
            assign use_dd_at_y   = dd_req;
            assign e_valid       = in_valid;
            assign err_update_en = upd_req;
        end
    endgenerate

endmodule
